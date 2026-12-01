#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
import contextlib
import io
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, "/home/linke/baseline_docs")

from bench_tpot_common import (
    Sample,
    add_common_args,
    build_timing_record,
    encode_prompt,
    run_benchmark,
    sample_seed,
    time_summary_seconds,
    write_sample_log,
)


BASELINE = "hybrimoe_paper"
PROJECT_DIR = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark HybriMoE TPOT on /data1/datasets. The model is loaded once; prompts run with batch_size=1."
    )
    add_common_args(parser, default_cpu_affinity="64-95", default_cuda_visible_devices="2")
    parser.add_argument("--model-path", type=Path, default=Path("/data1/models/Qwen3-30B-A3B"))
    parser.add_argument("--gguf-path", type=Path, default=None)
    parser.add_argument("--hybrimoe-dir", type=Path, default=Path("/home/linke/HybriMoE-paper"))
    parser.add_argument(
        "--rule-file",
        type=Path,
        default=None,
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--cache-size", type=int, default=48)
    parser.add_argument("--prefetch-size", type=int, default=0)
    parser.add_argument("--no-cuda-graph", action="store_true", default=True)
    parser.add_argument("--chunk-prefill-size", type=int, default=16384)
    args = parser.parse_args()
    if not 1 <= args.cache_size <= 128:
        parser.error("cache-size must be between 1 and 128")
    config_path = args.model_path / "config.json"
    is_deepseek = config_path.is_file() and json.loads(config_path.read_text()).get("model_type") == "deepseek_v2"
    if args.gguf_path is None:
        args.gguf_path = Path("/home/linke/benchmark_outputs/hybrimoe_paper_worktree_20260910/weights" if is_deepseek else "/data1/models/Qwen3-30B-A3B-gguf/")
    if args.rule_file is None:
        args.rule_file = args.hybrimoe_dir / "ktransformers/optimize/optimize_rules" / ("DeepSeek-V2-Chat-gpu.yaml" if is_deepseek else "Qwen3-30B-A3B-Paper.yaml")
    return args


def build_model(args: argparse.Namespace) -> dict[str, Any]:
    sys.path.insert(0, str(args.hybrimoe_dir))

    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, GenerationConfig

    from ktransformers.optimize.optimize import optimize_and_load_gguf
    from ktransformers.server.config.config import Config

    # Keep this import order; the adapted HybriMoE tree relies on these modules being registered.
    import ktransformers.operators.experts  # noqa: F401
    import ktransformers.models.modeling_deepseek  # noqa: F401
    import ktransformers.models.modeling_qwen2_moe  # noqa: F401

    torch.set_grad_enabled(False)
    torch.set_num_threads(args.cpu_infer_threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    Config().cpu_infer = args.cpu_infer_threads

    print(f"Loading tokenizer/config from {args.model_path}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    config = AutoConfig.from_pretrained(args.model_path, trust_remote_code=True)
    is_deepseek = config.model_type == "deepseek_v2"
    torch.set_default_dtype(config.torch_dtype)

    t0 = time.time()
    with torch.device("meta"):
        if is_deepseek:
            from ktransformers.models.modeling_deepseek import DeepseekV2ForCausalLM
            import ktransformers.operators.attention as attention_ops
            attention_ops.flashinfer_enabled = False
            model = DeepseekV2ForCausalLM(config)
        else:
            model = AutoModelForCausalLM.from_config(
                config, trust_remote_code=True, attn_implementation="flash_attention_2",
            )
    t1 = time.time()
    print(f"Meta model created in {t1 - t0:.1f}s")

    from path_probe import install
    install(args.output_dir)
    if config.model_type != "qwen3_moe":
        raise ValueError("This entry is for Qwen3 MoE")
    # Map Qwen3 expert dimensions to the existing cache constructor.
    config.n_routed_experts = config.num_experts
    from ktransformers.operators.experts import KScoreAwareCache
    KScoreAwareCache(config.num_hidden_layers, config.num_experts, p=2*config.num_experts_per_tok)
    config.load_size = [args.cache_size] * config.num_hidden_layers
    config.prefetch_size = args.prefetch_size
    optimize_and_load_gguf(model, str(args.rule_file), str(args.gguf_path), config)

    if hasattr(model.model, "rotary_emb"):
        from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeRotaryEmbedding

        model.model.rotary_emb = Qwen3MoeRotaryEmbedding(config, device=args.device)

    try:
        model.generation_config = GenerationConfig.from_pretrained(args.model_path)
    except Exception as exc:
        print(f"Using default generation config: {exc}")
        model.generation_config = GenerationConfig(temperature=0.6, top_p=0.95, do_sample=True)

    if is_deepseek:
        # The local constructor defaults to training mode; disable auxiliary
        # router losses and any training-only attention behavior for inference.
        model.eval()
    if not hasattr(model, "_get_logits_warper"):
        # Transformers 4.51 removed this helper. Greedy testing needs no warpers.
        if args.sample:
            raise ValueError("This compatibility adapter only supports greedy testing")
        from transformers.generation.logits_process import LogitsProcessorList
        model._get_logits_warper = lambda *a, **kw: LogitsProcessorList()
    # Release unused loading/quantization staging blocks, not live expert weights.
    torch.cuda.empty_cache()
    free, total = torch.cuda.mem_get_info()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "hbm_after_load.json").write_text(json.dumps(dict(allocated_bytes=torch.cuda.memory_allocated(), reserved_bytes=torch.cuda.memory_reserved(), device_used_bytes=total-free, total_bytes=total, cache_size=args.cache_size, prefetch_size=args.prefetch_size), indent=2)+"\n")
    torch.cuda.reset_peak_memory_stats()
    model.eval()
    t2 = time.time()
    print(f"Model optimized and loaded in {t2 - t1:.1f}s")
    return {"model": model, "tokenizer": tokenizer, "torch": torch}


def run_sample(args: argparse.Namespace, bundle: dict[str, Any], sample: Sample, out_dir: Path, ordinal: int) -> dict[str, Any]:
    torch = bundle["torch"]
    model = bundle["model"]
    tokenizer = bundle["tokenizer"]

    seed = sample_seed(args, ordinal)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    from ktransformers.util import utils as kt_utils

    input_ids = encode_prompt(tokenizer, sample.prompt, args)
    prompt_tokens = int(input_ids.shape[1])

    timing_holder: dict[str, Any] = {}
    original_streamer = kt_utils.TextStreamer
    original_prepare_generation_config = model._prepare_generation_config
    capture_step = 1 if kt_utils.warm_uped else 2

    class TimingTextStreamer(original_streamer):
        def __init__(self, *streamer_args: Any, **streamer_kwargs: Any) -> None:
            super().__init__(*streamer_args, **streamer_kwargs)
            self.token_timestamps: list[float] = []
            timing_holder["streamer"] = self

        def put(self, value: Any) -> Any:
            self.token_timestamps.append(time.perf_counter())
            return super().put(value)

    def prepare_generation_config(generation_config: Any = None, **kwargs: Any) -> Any:
        kwargs["do_sample"] = args.sample
        kwargs["temperature"] = args.temperature if args.sample else 1.0
        kwargs["top_k"] = args.top_k if args.sample else 0
        kwargs["top_p"] = args.top_p if args.sample else 1.0
        return original_prepare_generation_config(generation_config, **kwargs)

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    started = time.perf_counter()
    captured = io.StringIO()
    try:
        kt_utils.TextStreamer = TimingTextStreamer
        model._prepare_generation_config = prepare_generation_config
        with contextlib.redirect_stdout(captured):
            token_ids, utility_first_token_time, generated_tokens, utility_decode_time = kt_utils.prefill_and_generate(
                model,
                tokenizer,
                input_ids.to(args.device),
                max_new_tokens=args.max_new_tokens,
                use_cuda_graph=not args.no_cuda_graph,
                chunk_prefill_size=args.chunk_prefill_size,
            )
    finally:
        kt_utils.TextStreamer = original_streamer
        model._prepare_generation_config = original_prepare_generation_config
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - started

    output_text = tokenizer.decode(token_ids, skip_special_tokens=True)
    raw_log = write_sample_log(out_dir, sample, ordinal, captured.getvalue())
    timing_streamer = timing_holder.get("streamer")
    token_timestamps = timing_streamer.token_timestamps if timing_streamer is not None else []
    decode_times = [end - start for start, end in zip(token_timestamps, token_timestamps[1:])]
    first_token_time = token_timestamps[0] - started if token_timestamps else float(utility_first_token_time)
    decode_seconds_after_first = sum(decode_times) if decode_times else (
        float(utility_decode_time) if generated_tokens > 1 else None
    )

    record = build_timing_record(
        baseline=BASELINE,
        sample=sample,
        args=args,
        prompt_tokens=prompt_tokens,
        generated_tokens=int(generated_tokens),
        generation_seconds=elapsed,
        first_token_seconds=float(first_token_time),
        decode_seconds_after_first=decode_seconds_after_first,
        output_text=output_text,
        raw_log=raw_log,
        tpot_basis="decode_including_cuda_graph_capture" if not args.no_cuda_graph else "decode_no_cuda_graph",
        extra={
            "decode_times_s": decode_times,
            "decode_time_summary": time_summary_seconds(decode_times),
            "utility_first_token_seconds": float(utility_first_token_time),
            "utility_decode_seconds": float(utility_decode_time),
            "cuda_graph_capture_step": capture_step if not args.no_cuda_graph else None,
        },
    )

    # Match the reference benchmark: when CUDA Graph is active, report only
    # steady-state graph replays and exclude pre-capture/capture iterations.
    graph_replay_times = decode_times[capture_step:] if not args.no_cuda_graph else []
    if graph_replay_times:
        graph_tpot_s = statistics.mean(graph_replay_times)
        record.update(
            {
                "ok": True,
                "tpot_ms": graph_tpot_s * 1000.0,
                "decode_tpot_ms": graph_tpot_s * 1000.0,
                "decode_tokens_per_second": 1.0 / graph_tpot_s if graph_tpot_s > 0 else None,
                "tpot_basis": "cuda_graph_replay_only",
                "graph_replay_times_s": graph_replay_times,
                "graph_replay_time_summary": time_summary_seconds(graph_replay_times),
                "decode_tpot_including_capture_ms": statistics.mean(decode_times) * 1000.0,
                "decode_tpot_graph_replay_only_ms": graph_tpot_s * 1000.0,
            }
        )
        record.pop("error", None)
    free, total = torch.cuda.mem_get_info()
    record.update(hbm_peak_allocated_bytes=torch.cuda.max_memory_allocated(), hbm_peak_reserved_bytes=torch.cuda.max_memory_reserved(), hbm_device_used_bytes=total-free, output_quality_required=False)
    return record


def main() -> int:
    args = parse_args()
    return run_benchmark(baseline=BASELINE, args=args, build_model=build_model, run_sample=run_sample)


if __name__ == "__main__":
    raise SystemExit(main())
