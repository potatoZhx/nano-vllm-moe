#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import shlex
import statistics
import sys
import time
import traceback
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_ROOT = Path("/data1/datasets")
DATASET_NAMES = ("mmlu_pro", "mt_bench", "humaneval")
THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)


class DatasetLoadError(RuntimeError):
    pass


@dataclass(frozen=True)
class Sample:
    dataset: str
    sample_id: str
    source_index: int
    prompt: str


class TokenTimingStreamer:
    """Small HF-compatible streamer that records generated-token timestamps."""

    def __init__(self, prompt_token_count: int | None = None) -> None:
        self._prompt_token_count = prompt_token_count
        self._checked_prompt = False
        self.token_timestamps: list[float] = []
        self.end_time: float | None = None

    def put(self, value: Any) -> None:
        count, ndim = self._count_and_ndim(value)
        if not self._checked_prompt:
            self._checked_prompt = True
            if self._looks_like_prompt_put(count, ndim):
                return

        now = time.perf_counter()
        self.token_timestamps.extend([now] * max(1, count))

    def end(self) -> None:
        self.end_time = time.perf_counter()

    def _count_and_ndim(self, value: Any) -> tuple[int, int | None]:
        ndim = None
        try:
            ndim = int(value.ndim)
            count = int(value.numel())
        except Exception:
            try:
                count = len(value)
            except Exception:
                count = 1
        return count, ndim

    def _looks_like_prompt_put(self, count: int, ndim: int | None) -> bool:
        if ndim is not None and ndim >= 2:
            return True
        if self._prompt_token_count is not None and count == self._prompt_token_count and count > 1:
            return True
        return False


def clean_prompt(value: Any) -> str:
    return str(value).replace("\r\n", "\n").replace("\r", "\n").strip()


def non_empty_prompt(value: Any) -> str | None:
    text = clean_prompt(value)
    return text if text else None


def load_mt_bench(path: Path) -> list[Sample]:
    data_path = path / "mt_bench" / "question.jsonl"
    samples: list[Sample] = []
    with data_path.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if not line.strip():
                continue
            row = json.loads(line)
            turns = row.get("turns") or []
            prompt = non_empty_prompt(turns[0] if turns else "")
            if prompt is None:
                continue
            samples.append(Sample("mt_bench", str(row.get("question_id", i)), i, prompt))
    return samples


def load_humaneval(path: Path) -> list[Sample]:
    data_path = path / "humaneval" / "HumanEval.jsonl.gz"
    samples: list[Sample] = []
    with gzip.open(data_path, "rt", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if not line.strip():
                continue
            row = json.loads(line)
            prompt = non_empty_prompt(row.get("prompt", ""))
            if prompt is None:
                continue
            samples.append(Sample("humaneval", str(row.get("task_id", i)).replace("/", "_"), i, prompt))
    return samples


def format_mmlu_pro_prompt(row: dict[str, Any]) -> str | None:
    question = non_empty_prompt(row.get("question", ""))
    if question is None:
        return None

    options = row.get("options")
    if isinstance(options, str):
        try:
            parsed_options = json.loads(options)
        except json.JSONDecodeError:
            parsed_options = [options]
    else:
        parsed_options = options

    if isinstance(parsed_options, (list, tuple)) and parsed_options:
        letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        lines = [question, "", "Options:"]
        for i, option in enumerate(parsed_options):
            label = letters[i] if i < len(letters) else str(i + 1)
            lines.append(f"{label}. {clean_prompt(option)}")
        return "\n".join(lines)

    return question


def load_mmlu_pro(path: Path, split: str, jsonl_path: Path | None = None) -> list[Sample]:
    if jsonl_path is not None:
        data_path = jsonl_path
        if not data_path.exists():
            raise FileNotFoundError(data_path)
        rows = []
        with data_path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise DatasetLoadError(
                        f"invalid MMLU-Pro JSONL at {data_path}:{line_number}: {exc}"
                    ) from exc
    else:
        data_path = path / "mmlu_pro" / f"{split}-00000-of-00001.parquet"
        if not data_path.exists():
            raise FileNotFoundError(data_path)
        try:
            import pyarrow.parquet as pq

            rows = pq.read_table(data_path).to_pylist()
        except Exception as pyarrow_exc:
            try:
                import pandas as pd

                rows = pd.read_parquet(data_path).to_dict("records")
            except Exception as pandas_exc:
                raise DatasetLoadError(
                    "mmlu_pro is stored as parquet. Install pyarrow in the active environment "
                    "or pass --mmlu-jsonl with a converted cache. "
                    f"Failed to read {data_path}; pyarrow: {pyarrow_exc}; pandas: {pandas_exc}"
                ) from pandas_exc

    samples: list[Sample] = []
    for i, row in enumerate(rows):
        prompt = format_mmlu_pro_prompt(row)
        if prompt is None:
            continue
        sample_id = str(row.get("question_id", row.get("id", i)))
        samples.append(Sample("mmlu_pro", sample_id, i, prompt))
    return samples


def load_dataset(
    name: str,
    path: Path,
    mmlu_split: str,
    mmlu_jsonl: Path | None = None,
) -> list[Sample]:
    if name == "mmlu_pro":
        return load_mmlu_pro(path, mmlu_split, mmlu_jsonl)
    if name == "mt_bench":
        return load_mt_bench(path)
    if name == "humaneval":
        return load_humaneval(path)
    raise ValueError(f"unknown dataset: {name}")


def add_common_args(
    parser: argparse.ArgumentParser,
    *,
    default_cpu_affinity: str = "",
    default_cuda_visible_devices: str,
) -> None:
    parser.add_argument(
        "--dataset",
        action="append",
        help="Dataset to run: all, mmlu_pro, mt_bench, humaneval. Can repeat or use comma lists.",
    )
    parser.add_argument("--list-datasets", action="store_true", help="Print available dataset names and exit.")
    parser.add_argument("--dataset-root", type=Path, default=DATASET_ROOT)
    parser.add_argument("--mmlu-split", choices=("validation", "test"), default="validation")
    parser.add_argument(
        "--mmlu-jsonl",
        type=Path,
        default=None,
        help="Optional converted MMLU-Pro JSONL; avoids requiring pyarrow in the baseline environment.",
    )
    parser.add_argument("--limit", type=int, default=16, help="Prompts per dataset. Use -1 for all prompts.")
    parser.add_argument("--offset", type=int, default=0, help="Skip prompts per dataset before applying --limit.")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true", help="Load prompts and print the run plan without loading the model.")
    parser.add_argument("--batch-size", type=int, default=1, help="Must be 1; prompts are run serially.")
    parser.add_argument(
        "--cpu-infer-threads",
        "--cpu-threads",
        dest="cpu_infer_threads",
        type=int,
        default=16,
        help="CPU inference and OMP/MKL/OPENBLAS/NUMEXPR thread count.",
    )
    parser.add_argument("--cpu-affinity", default=default_cpu_affinity, help="Optional CPU list/range for os.sched_setaffinity, e.g. 64-79.")
    parser.add_argument(
        "--cuda-visible-devices",
        default=default_cuda_visible_devices,
        help="CUDA_VISIBLE_DEVICES used when it is not already set in the process environment.",
    )
    parser.add_argument(
        "--max-context-length",
        "--ctx-size",
        dest="max_context_length",
        type=int,
        default=4096,
        help="Total context budget used for prompt truncation.",
    )
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--truncate-side", choices=("left", "right"), default="left")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--vary-seed", action="store_true", help="Use seed + global sample ordinal for each prompt.")
    parser.add_argument("--chat-template", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--enable-thinking", action="store_true", help="Enable Qwen3 thinking in the chat template.")
    parser.add_argument("--sample", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--prompt-preview-chars", type=int, default=160)


def expand_datasets(selected: list[str] | None) -> list[str]:
    if not selected or "all" in selected:
        return list(DATASET_NAMES)
    seen: set[str] = set()
    result: list[str] = []
    for item in selected:
        for name in item.split(","):
            name = name.strip()
            if not name:
                continue
            if name not in DATASET_NAMES:
                raise SystemExit(f"unknown dataset: {name}; choices: all, {', '.join(DATASET_NAMES)}")
            if name not in seen:
                seen.add(name)
                result.append(name)
    return result


def choose_samples(samples: list[Sample], limit: int, offset: int) -> list[Sample]:
    if offset < 0:
        raise SystemExit("--offset must be >= 0")
    samples = samples[offset:]
    if limit >= 0:
        samples = samples[:limit]
    return samples


def configure_runtime(args: argparse.Namespace) -> dict[str, Any]:
    if args.batch_size != 1:
        raise SystemExit("This benchmark only supports --batch-size 1.")
    if args.cpu_infer_threads <= 0:
        raise SystemExit("--cpu-infer-threads must be > 0.")
    if args.max_new_tokens < 2:
        raise SystemExit("--max-new-tokens must be >= 2 to measure TPOT.")
    if args.max_context_length <= args.max_new_tokens + 8:
        raise SystemExit("--max-context-length must be larger than --max-new-tokens + 8.")
    if args.sample and args.temperature <= 0:
        raise SystemExit("--temperature must be > 0 when sampling is enabled.")
    if args.top_k < 0:
        raise SystemExit("--top-k must be >= 0.")
    if not 0.0 <= args.top_p <= 1.0:
        raise SystemExit("--top-p must be in [0, 1].")

    for var in THREAD_ENV_VARS:
        os.environ[var] = str(args.cpu_infer_threads)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", args.cuda_visible_devices)

    runtime: dict[str, Any] = {
        "cpu_infer_threads": args.cpu_infer_threads,
        "cpu_affinity": None,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    if args.cpu_affinity:
        try:
            cpus = parse_cpu_affinity(args.cpu_affinity)
            os.sched_setaffinity(0, cpus)
            runtime["cpu_affinity"] = sorted(cpus)
        except Exception as exc:
            runtime["cpu_affinity_error"] = str(exc)
            print(f"Warning: failed to set CPU affinity {args.cpu_affinity!r}: {exc}")
    return runtime


def parse_cpu_affinity(value: str) -> set[int]:
    cpus: set[int] = set()
    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start_s, end_s = part.split("-", 1)
            start, end = int(start_s), int(end_s)
            if end < start:
                raise ValueError(f"invalid CPU range: {part}")
            cpus.update(range(start, end + 1))
        else:
            cpus.add(int(part))
    if not cpus:
        raise ValueError("empty CPU affinity")
    return cpus


def prompt_to_text(tokenizer: Any, prompt: str, args: argparse.Namespace) -> str:
    if not args.chat_template:
        return prompt
    messages = [{"role": "user", "content": prompt}]
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=bool(args.enable_thinking),
        )
    except TypeError:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def encode_prompt(tokenizer: Any, prompt: str, args: argparse.Namespace) -> Any:
    text = prompt_to_text(tokenizer, prompt, args)
    encoded = tokenizer(text, return_tensors="pt", add_special_tokens=not args.chat_template)
    input_ids = encoded.input_ids
    max_prompt_tokens = args.max_context_length - args.max_new_tokens - 8
    if input_ids.shape[1] > max_prompt_tokens:
        if args.truncate_side == "left":
            input_ids = input_ids[:, -max_prompt_tokens:]
        else:
            input_ids = input_ids[:, :max_prompt_tokens]
    return input_ids


def sample_seed(args: argparse.Namespace, ordinal: int) -> int:
    return args.seed + ordinal if args.vary_seed else args.seed


def command_preview() -> str:
    return shlex.join([sys.executable, *sys.argv])


def sanitize_file_part(value: str) -> str:
    safe = []
    for ch in value:
        safe.append(ch if ch.isalnum() or ch in {"-", "_", "."} else "_")
    return "".join(safe)[:96] or "sample"


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * pct
    lo = int(rank)
    hi = min(lo + 1, len(ordered) - 1)
    frac = rank - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def mean_or_none(values: list[float]) -> float | None:
    return statistics.mean(values) if values else None


def time_summary_seconds(values: list[float]) -> dict[str, float] | None:
    if not values:
        return None
    return {
        "count": float(len(values)),
        "avg_s": statistics.mean(values),
        "min_s": min(values),
        "max_s": max(values),
        "p50_s": statistics.median(values),
        "p90_s": percentile(values, 0.90) or 0.0,
        "p95_s": percentile(values, 0.95) or 0.0,
        "p99_s": percentile(values, 0.99) or 0.0,
    }


def summarize_dataset(dataset: str, records: list[dict[str, Any]]) -> dict[str, Any]:
    ok_records = [r for r in records if r.get("ok")]

    def collect(name: str) -> list[float]:
        return [float(r[name]) for r in ok_records if r.get(name) is not None]

    tpot = collect("tpot_ms")
    wall_tpot = collect("wall_tpot_ms")
    first_token = collect("first_token_ms")
    generated_tokens = [int(r["generated_tokens"]) for r in ok_records if r.get("generated_tokens") is not None]

    return {
        "dataset": dataset,
        "status": "ok" if len(ok_records) == len(records) else "partial" if ok_records else "failed",
        "n_total": len(records),
        "n_ok": len(ok_records),
        "n_failed": len(records) - len(ok_records),
        "generated_tokens_total": sum(generated_tokens),
        "tpot_ms_mean": mean_or_none(tpot),
        "tpot_ms_median": statistics.median(tpot) if tpot else None,
        "tpot_ms_p90": percentile(tpot, 0.90),
        "tpot_ms_p95": percentile(tpot, 0.95),
        "tpot_ms_p99": percentile(tpot, 0.99),
        "decode_tpot_ms_mean": mean_or_none(tpot),
        "decode_tpot_ms_median": statistics.median(tpot) if tpot else None,
        "decode_tpot_ms_p90": percentile(tpot, 0.90),
        "decode_tpot_ms_p95": percentile(tpot, 0.95),
        "decode_tpot_ms_p99": percentile(tpot, 0.99),
        "decode_tokens_per_second_mean": mean_or_none(collect("decode_tokens_per_second")),
        "wall_tpot_ms_mean": mean_or_none(wall_tpot),
        "first_token_ms_mean": mean_or_none(first_token),
        "ttft_ms_mean": mean_or_none(first_token),
        "tokens_per_second_mean": mean_or_none(collect("tokens_per_second")),
    }


def print_summary(rows: list[dict[str, Any]]) -> None:
    print("\nSummary:")
    for row in rows:
        dataset = row["dataset"]
        status = row.get("status")
        if status == "load_error":
            print(f"  {dataset}: load_error - {row.get('error')}")
            continue
        if status == "dry_run":
            print(f"  {dataset}: dry_run, selected prompts={row.get('n_total', 0)}")
            continue
        if status == "empty":
            print(f"  {dataset}: empty")
            continue
        n_ok = row.get("n_ok", 0)
        n_total = row.get("n_total", 0)
        tpot = row.get("tpot_ms_mean")
        wall = row.get("wall_tpot_ms_mean")
        first = row.get("first_token_ms_mean")
        tpot_s = f"{tpot:.3f} ms/token" if isinstance(tpot, (int, float)) else "n/a"
        wall_s = f", wall={wall:.3f} ms/token" if isinstance(wall, (int, float)) else ""
        first_s = f", first={first:.1f} ms" if isinstance(first, (int, float)) else ""
        print(f"  {dataset}: {n_ok}/{n_total} ok, tpot={tpot_s}{wall_s}{first_s}")


def build_timing_record(
    *,
    baseline: str,
    sample: Sample,
    args: argparse.Namespace,
    prompt_tokens: int,
    generated_tokens: int,
    generation_seconds: float,
    first_token_seconds: float | None,
    decode_seconds_after_first: float | None,
    output_text: str,
    raw_log: str,
    tpot_basis: str,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    wall_tpot_ms = generation_seconds * 1000.0 / generated_tokens if generated_tokens > 0 else None
    decode_tpot_ms = (
        decode_seconds_after_first * 1000.0 / (generated_tokens - 1)
        if decode_seconds_after_first is not None and generated_tokens > 1
        else None
    )
    decode_tokens_per_second = (
        (generated_tokens - 1) / decode_seconds_after_first
        if decode_seconds_after_first is not None and decode_seconds_after_first > 0 and generated_tokens > 1
        else None
    )
    tpot_ms = decode_tpot_ms

    record: dict[str, Any] = {
        "baseline": baseline,
        "dataset": sample.dataset,
        "sample_id": sample.sample_id,
        "source_index": sample.source_index,
        "batch_size": 1,
        "prompt_chars": len(sample.prompt),
        "prompt_preview": sample.prompt[: args.prompt_preview_chars],
        "prompt_tokens": prompt_tokens,
        "generated_tokens": generated_tokens,
        "max_new_tokens": args.max_new_tokens,
        "ok": generated_tokens > 1 and tpot_ms is not None,
        "generation_seconds": generation_seconds,
        "first_token_ms": first_token_seconds * 1000.0 if first_token_seconds is not None else None,
        "decode_seconds_after_first": decode_seconds_after_first,
        "decode_tpot_ms": decode_tpot_ms,
        "decode_tokens_per_second": decode_tokens_per_second,
        "wall_tpot_ms": wall_tpot_ms,
        "tpot_ms": tpot_ms,
        "tpot_basis": tpot_basis,
        "tokens_per_second": generated_tokens / generation_seconds if generation_seconds > 0 and generated_tokens > 0 else None,
        "output_preview": output_text[: args.prompt_preview_chars],
        "output_text": output_text,
        "raw_log": raw_log,
    }
    if not record["ok"]:
        record["error"] = "fewer than 2 generated tokens or missing decode timing"
    if extra:
        record.update(extra)
    return record


def record_from_streamed_generate(
    *,
    baseline: str,
    sample: Sample,
    args: argparse.Namespace,
    prompt_tokens: int,
    generated_tokens: int,
    generation_seconds: float,
    streamer: TokenTimingStreamer,
    output_text: str,
    raw_log: str,
    started_at: float,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    first_token_seconds = None
    decode_seconds_after_first = None
    basis = "missing_decode_timing"
    timed_generated_tokens = len(streamer.token_timestamps)
    if timed_generated_tokens >= generated_tokens and generated_tokens > 0:
        first_token_seconds = streamer.token_timestamps[0] - started_at
        if generated_tokens > 1:
            decode_seconds_after_first = streamer.token_timestamps[generated_tokens - 1] - streamer.token_timestamps[0]
            basis = "decode_after_first"
        else:
            basis = "single_token_wall_generate"

    return build_timing_record(
        baseline=baseline,
        sample=sample,
        args=args,
        prompt_tokens=prompt_tokens,
        generated_tokens=generated_tokens,
        generation_seconds=generation_seconds,
        first_token_seconds=first_token_seconds,
        decode_seconds_after_first=decode_seconds_after_first,
        output_text=output_text,
        raw_log=raw_log,
        tpot_basis=basis,
        extra={
            **(extra or {}),
            "timed_generated_tokens": timed_generated_tokens,
            "decode_times_s": [
                end - start
                for start, end in zip(
                    streamer.token_timestamps[: max(0, generated_tokens - 1)],
                    streamer.token_timestamps[1:generated_tokens],
                )
            ],
        },
    )


def write_sample_log(out_dir: Path, sample: Sample, ordinal: int, text: str) -> str:
    log_name = f"{sample.dataset}_{ordinal:05d}_{sanitize_file_part(sample.sample_id)}.log"
    log_path = out_dir / "logs" / log_name
    log_path.write_text(text, encoding="utf-8", errors="replace")
    return str(log_path)


def load_selected_samples(args: argparse.Namespace, datasets: list[str]) -> tuple[dict[str, list[Sample]], list[dict[str, Any]]]:
    selected: dict[str, list[Sample]] = {}
    summary_rows: list[dict[str, Any]] = []
    for dataset in datasets:
        print(f"\nLoading {dataset}...")
        try:
            samples = load_dataset(dataset, args.dataset_root, args.mmlu_split, args.mmlu_jsonl)
            samples = choose_samples(samples, args.limit, args.offset)
        except Exception as exc:
            row = {"dataset": dataset, "status": "load_error", "error": str(exc)}
            summary_rows.append(row)
            print(f"  load error: {exc}")
            continue

        if not samples:
            row = {"dataset": dataset, "status": "empty", "n_total": 0, "n_ok": 0, "n_failed": 0}
            summary_rows.append(row)
            print("  no prompts selected")
            continue

        selected[dataset] = samples
        print(f"  selected prompts: {len(samples)}")
    return selected, summary_rows


def run_benchmark(
    *,
    baseline: str,
    args: argparse.Namespace,
    build_model: Callable[[argparse.Namespace], Any],
    run_sample: Callable[[argparse.Namespace, Any, Sample, Path, int], dict[str, Any]],
) -> int:
    if args.list_datasets:
        print("\n".join(DATASET_NAMES))
        return 0

    datasets = expand_datasets(args.dataset)
    runtime = configure_runtime(args)
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = args.output_dir or PROJECT_ROOT / "benchmark_outputs" / f"{baseline}_tpot_{timestamp}"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "logs").mkdir(parents=True, exist_ok=True)

    selected, summary_rows = load_selected_samples(args, datasets)

    config = vars(args).copy()
    config["baseline"] = baseline
    config["dataset"] = datasets
    config["runtime"] = runtime
    config["command_preview"] = command_preview()
    for key, value in list(config.items()):
        if isinstance(value, Path):
            config[key] = str(value)
    (out_dir / "run_config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if args.dry_run or not selected:
        for dataset, samples in selected.items():
            summary_rows.append({"dataset": dataset, "status": "dry_run", "n_total": len(samples), "n_ok": 0, "n_failed": 0})
        write_csv(out_dir / "summary.csv", summary_rows)
        write_jsonl(out_dir / "results.jsonl", [])
        print_summary(summary_rows)
        print(f"\nWrote results to {out_dir}")
        has_load_error = any(row.get("status") == "load_error" for row in summary_rows)
        return 1 if has_load_error else 0 if args.dry_run else 1

    print(f"\nLoading {baseline} model once, then running prompts serially with batch_size=1...")
    bundle = build_model(args)

    all_records: list[dict[str, Any]] = []
    for dataset in datasets:
        samples = selected.get(dataset)
        if not samples:
            continue
        records: list[dict[str, Any]] = []
        for local_idx, sample in enumerate(samples):
            ordinal = len(all_records)
            print(f"  [{dataset}] {local_idx + 1}/{len(samples)} sample_id={sample.sample_id}", flush=True)
            try:
                record = run_sample(args, bundle, sample, out_dir, ordinal)
            except Exception as exc:
                raw_log = write_sample_log(out_dir, sample, ordinal, traceback.format_exc())
                record = {
                    "baseline": baseline,
                    "dataset": sample.dataset,
                    "sample_id": sample.sample_id,
                    "source_index": sample.source_index,
                    "batch_size": 1,
                    "prompt_chars": len(sample.prompt),
                    "prompt_preview": sample.prompt[: args.prompt_preview_chars],
                    "ok": False,
                    "error": str(exc),
                    "raw_log": raw_log,
                }

            records.append(record)
            all_records.append(record)
            write_jsonl(out_dir / "results.jsonl", all_records)
            if record.get("ok"):
                print(f"    tpot={record['tpot_ms']:.3f} ms/token ({record.get('tpot_basis')})")
            else:
                print(f"    failed: {record.get('error')} (log: {record.get('raw_log')})")

        summary_rows.append(summarize_dataset(dataset, records))

    write_csv(out_dir / "summary.csv", summary_rows)
    write_jsonl(out_dir / "results.jsonl", all_records)
    print_summary(summary_rows)
    print(f"\nWrote results to {out_dir}")
    return 0
