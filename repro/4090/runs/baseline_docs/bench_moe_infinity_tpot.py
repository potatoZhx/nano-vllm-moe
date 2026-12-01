#!/usr/bin/env python3
from __future__ import annotations

import argparse
import contextlib
import io
import sys
import time
import uuid
from pathlib import Path
from typing import Any

from bench_tpot_common import (
    Sample,
    TokenTimingStreamer,
    add_common_args,
    build_timing_record,
    encode_prompt,
    record_from_streamed_generate,
    run_benchmark,
    sample_seed,
    write_sample_log,
)


BASELINE = "moe_infinity"
PROJECT_DIR = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark MoE-Infinity TPOT on /data1/datasets. The model is loaded once; prompts run with batch_size=1."
    )
    add_common_args(parser, default_cpu_affinity="96-127", default_cuda_visible_devices="3")
    parser.add_argument("--model-path", type=Path, default=Path("/data1/models/Qwen3-30B-A3B"))
    parser.add_argument("--repo-dir", type=Path, default=PROJECT_DIR / "MoE-Infinity")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--offload-path", default="/tmp/moe-infinity-offload")
    parser.add_argument("--device-memory-ratio", type=float, default=0.75)
    parser.add_argument("--kv-cache-memory-ratio", type=float, default=0.15)
    parser.add_argument("--use-native-engine", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def build_model(args: argparse.Namespace) -> dict[str, Any]:
    sys.path.insert(0, str(args.repo_dir))

    import torch
    from moe_infinity import MoE
    from transformers import AutoTokenizer

    torch.set_grad_enabled(False)
    torch.set_num_threads(args.cpu_infer_threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    print(f"Loading tokenizer from {args.model_path}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    config = {
        "offload_path": args.offload_path,
        "device_memory_ratio": args.device_memory_ratio,
        "kv_cache_memory_ratio": args.kv_cache_memory_ratio,
        "use_native_engine": args.use_native_engine,
    }

    t0 = time.time()
    model = MoE(str(args.model_path), config)
    t1 = time.time()
    print(f"Model loaded in {t1 - t0:.1f}s")
    return {"model": model, "tokenizer": tokenizer, "torch": torch}


def generation_kwargs(args: argparse.Namespace, streamer: TokenTimingStreamer | None) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "max_new_tokens": args.max_new_tokens,
        "do_sample": args.sample,
    }
    if args.sample:
        kwargs.update({"temperature": args.temperature, "top_p": args.top_p, "top_k": args.top_k})
    if streamer is not None:
        kwargs["streamer"] = streamer
    return kwargs


def sampling_params_from_args(args: argparse.Namespace) -> Any:
    from moe_infinity.engine.types import SamplingParams

    return SamplingParams(
        temperature=0.0 if not args.sample else args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        max_tokens=args.max_new_tokens,
    )


def run_native_engine_timed(model: Any, input_ids: Any, args: argparse.Namespace, torch: Any) -> dict[str, Any]:
    from moe_infinity.engine.types import SequenceStatus
    from moe_infinity.runtime.attention_types import AttentionMetadata

    engine = model._native_generation_engine
    prompt_token_ids = [int(token) for token in input_ids[0].tolist()]
    if not prompt_token_ids:
        raise ValueError("prompt_token_ids must not be empty")
    if model.max_seq_length is not None and len(prompt_token_ids) > model.max_seq_length:
        raise ValueError(f"prompt length {len(prompt_token_ids)} exceeds max_seq_length {model.max_seq_length}")

    rid = f"bench-{uuid.uuid4()}"
    sampling_params = sampling_params_from_args(args)
    if not engine.kv_mgr.allocate_blocks_for_sequence(rid, len(prompt_token_ids)):
        raise RuntimeError(f"Failed to allocate KV blocks for {len(prompt_token_ids)} tokens")

    output_ids: list[int] = []
    finish_reason = SequenceStatus.FINISHED_LENGTH
    first_token_seconds: float | None = None
    decode_seconds_after_first: float | None = None
    decode_times: list[float] = []

    try:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        generation_start = time.perf_counter()
        prefill_logits = engine.prefill(rid, prompt_token_ids)
        next_token = engine._sample(prefill_logits[-1:], sampling_params)
        output_ids.append(int(next_token))
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        first_token_end = time.perf_counter()
        first_token_seconds = first_token_end - generation_start

        decode_start = first_token_end
        block_table = engine.kv_mgr.get_block_table(rid)
        for _ in range(sampling_params.max_tokens - 1):
            if output_ids[-1] == engine.eos_token_id:
                finish_reason = SequenceStatus.FINISHED_STOPPED
                break

            current_seq_len = len(prompt_token_ids) + len(output_ids)
            if current_seq_len > len(block_table) * engine.kv_spec.block_size:
                if not engine.kv_mgr.append_token_block(rid):
                    finish_reason = SequenceStatus.FINISHED_LENGTH
                    break
                block_table = engine.kv_mgr.get_block_table(rid)

            decode_slot = engine._compute_slot_mapping(block_table, current_seq_len)[-1:]
            decode_meta = AttentionMetadata(
                block_tables=torch.tensor([block_table], dtype=torch.int32),
                seq_lens=torch.tensor([current_seq_len], dtype=torch.int32),
                max_seq_len=current_seq_len,
                num_prefill_tokens=0,
                num_decode_tokens=1,
                slot_mapping=torch.tensor(decode_slot, dtype=torch.int64),
                is_prefill=False,
            )

            step_start = time.perf_counter()
            decode_logits = engine._run_forward([output_ids[-1]], decode_meta)
            output_ids.append(int(engine._sample(decode_logits, sampling_params)))
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            decode_times.append(time.perf_counter() - step_start)

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        generation_end = time.perf_counter()
        if len(output_ids) > 1:
            decode_seconds_after_first = generation_end - decode_start
        if output_ids and output_ids[-1] == engine.eos_token_id:
            finish_reason = SequenceStatus.FINISHED_STOPPED
    finally:
        engine.kv_mgr.free_sequence(rid)
        model._cached_past_key_values = None

    return {
        "output_ids": prompt_token_ids + output_ids,
        "generated_tokens": len(output_ids),
        "generation_seconds": (first_token_seconds or 0.0) + (decode_seconds_after_first or 0.0),
        "first_token_seconds": first_token_seconds,
        "decode_seconds_after_first": decode_seconds_after_first,
        "decode_times_s": decode_times,
        "finish_reason": getattr(finish_reason, "value", str(finish_reason)),
    }


def run_sample(args: argparse.Namespace, bundle: dict[str, Any], sample: Sample, out_dir: Path, ordinal: int) -> dict[str, Any]:
    torch = bundle["torch"]
    model = bundle["model"]
    tokenizer = bundle["tokenizer"]
    device = torch.device(args.device)

    seed = sample_seed(args, ordinal)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    input_ids = encode_prompt(tokenizer, sample.prompt, args).to(device)
    prompt_tokens = int(input_ids.shape[1])
    captured = io.StringIO()

    if args.use_native_engine:
        if model._native_generation_engine is None:
            raise RuntimeError("MoE-Infinity native engine is enabled but _native_generation_engine is None")
        model._configure_hook(input_ids)
        model._cached_past_key_values = None
        model.model.eval()
        with torch.no_grad(), contextlib.redirect_stdout(captured):
            timed = run_native_engine_timed(model, input_ids, args, torch)
        output_ids = timed["output_ids"]
        output_text = tokenizer.decode(output_ids[input_ids.shape[1] :], skip_special_tokens=True)
        raw_log = write_sample_log(out_dir, sample, ordinal, captured.getvalue())
        return build_timing_record(
            baseline=BASELINE,
            sample=sample,
            args=args,
            prompt_tokens=prompt_tokens,
            generated_tokens=int(timed["generated_tokens"]),
            generation_seconds=float(timed["generation_seconds"]),
            first_token_seconds=timed["first_token_seconds"],
            decode_seconds_after_first=timed["decode_seconds_after_first"],
            output_text=output_text,
            raw_log=raw_log,
            tpot_basis="decode_after_first_native_engine",
            extra={
                "use_native_engine": args.use_native_engine,
                "finish_reason": timed["finish_reason"],
                "decode_times_s": timed["decode_times_s"],
            },
        )

    streamer = TokenTimingStreamer(prompt_tokens)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    with torch.no_grad(), contextlib.redirect_stdout(captured):
        output = model.generate(input_ids, **generation_kwargs(args, streamer))
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started

    generated_tokens = int(output.shape[1] - input_ids.shape[1])
    output_text = tokenizer.decode(output[0][input_ids.shape[1] :], skip_special_tokens=True)
    raw_log = write_sample_log(out_dir, sample, ordinal, captured.getvalue())

    return record_from_streamed_generate(
        baseline=BASELINE,
        sample=sample,
        args=args,
        prompt_tokens=prompt_tokens,
        generated_tokens=generated_tokens,
        generation_seconds=elapsed,
        streamer=streamer,
        output_text=output_text,
        raw_log=raw_log,
        started_at=started,
        extra={"use_native_engine": args.use_native_engine},
    )


def main() -> int:
    args = parse_args()
    return run_benchmark(baseline=BASELINE, args=args, build_model=build_model, run_sample=run_sample)


if __name__ == "__main__":
    raise SystemExit(main())
