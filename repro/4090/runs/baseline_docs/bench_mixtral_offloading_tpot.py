#!/usr/bin/env python3
from __future__ import annotations

import argparse
import contextlib
import io
import sys
import time
from pathlib import Path
from typing import Any

from bench_tpot_common import (
    Sample,
    TokenTimingStreamer,
    add_common_args,
    encode_prompt,
    record_from_streamed_generate,
    run_benchmark,
    sample_seed,
    write_sample_log,
)


BASELINE = "mixtral_offloading"
PROJECT_DIR = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark Mixtral-Offloading TPOT on /data1/datasets. The model is loaded once; prompts run with batch_size=1."
    )
    add_common_args(parser, default_cpu_affinity="32-63", default_cuda_visible_devices="1")
    parser.add_argument("--model-path", type=Path, default=Path("/data1/models/Qwen3-30B-A3B"))
    parser.add_argument("--repo-dir", type=Path, default=PROJECT_DIR / "mixtral-offloading")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--main-size", type=int, default=400)
    parser.add_argument("--offload-size", type=int, default=5760)
    parser.add_argument("--buffer-size", type=int, default=4)
    parser.add_argument("--offload-per-layer", type=int, default=120)
    return parser.parse_args()


def build_model(args: argparse.Namespace) -> dict[str, Any]:
    sys.path.insert(0, str(args.repo_dir))

    import torch
    from transformers import AutoConfig, AutoTokenizer

    from src.build_model_qwen3 import OffloadConfig, build_model_qwen3

    torch.set_grad_enabled(False)
    torch.set_num_threads(args.cpu_infer_threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device(args.device)
    print(f"Loading tokenizer from {args.model_path}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    is_deepseek = AutoConfig.from_pretrained(args.model_path, trust_remote_code=True).model_type == "deepseek_v2"
    if is_deepseek:
        from src.build_model_deepseek_v2 import build_model_deepseek_v2
        builder = build_model_deepseek_v2
    else:
        builder = build_model_qwen3
    offload_config = OffloadConfig(
        main_size=args.main_size,
        offload_size=args.offload_size,
        buffer_size=args.buffer_size,
        offload_per_layer=args.offload_per_layer,
    )

    t0 = time.time()
    model = builder(device=device, offload_config=offload_config, model_path=str(args.model_path))
    t1 = time.time()
    model.eval()
    print(f"Model loaded in {t1 - t0:.1f}s")
    return {"model": model, "tokenizer": tokenizer, "torch": torch, "device": device}


def generation_kwargs(args: argparse.Namespace) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "max_new_tokens": args.max_new_tokens,
        "do_sample": args.sample,
    }
    if args.sample:
        kwargs.update({"temperature": args.temperature, "top_p": args.top_p, "top_k": args.top_k})
    return kwargs


def run_sample(args: argparse.Namespace, bundle: dict[str, Any], sample: Sample, out_dir: Path, ordinal: int) -> dict[str, Any]:
    torch = bundle["torch"]
    model = bundle["model"]
    tokenizer = bundle["tokenizer"]
    device = bundle["device"]

    seed = sample_seed(args, ordinal)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    input_ids = encode_prompt(tokenizer, sample.prompt, args).to(device)
    prompt_tokens = int(input_ids.shape[1])
    attention_mask = torch.ones_like(input_ids)
    streamer = TokenTimingStreamer(prompt_tokens)
    captured = io.StringIO()

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    with torch.inference_mode(), contextlib.redirect_stdout(captured):
        output = model.generate(
            input_ids,
            attention_mask=attention_mask,
            streamer=streamer,
            **generation_kwargs(args),
        )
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
    )


def main() -> int:
    args = parse_args()
    return run_benchmark(baseline=BASELINE, args=args, build_model=build_model, run_sample=run_sample)


if __name__ == "__main__":
    raise SystemExit(main())
