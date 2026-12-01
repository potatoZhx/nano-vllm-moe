#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import re
import shlex
import statistics
import subprocess
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

"""
source .venv/bin/activate

  python scripts/bench_speculative_tpot.py --dataset sharegpt --limit 8
  CUDA_VISIBLE_DEVICES=1 python scripts/bench_speculative_tpot.py --dataset humaneval --taskset 32-63 --draft 8 --limit -1
  CUDA_VISIBLE_DEVICES=0 python scripts/bench_speculative_tpot.py --dataset humaneval --limit 8
  CUDA_VISIBLE_DEVICES=0 python scripts/bench_speculative_tpot.py --dataset all --limit 8

   脚本默认复用你的运行参数：taskset -c 32-64、线程环境变量 16、目标模型 /data1/models/Qwen3-30B-A3B-gguf.gguf、draft
  模型 /data1/models/Qwen3-4B-Q8_0.gguf、-ot '\.ffn_(up|down|gate)_exps=CPU'、-n 512 -c 4096 -s 8 --draft 8。它按
  prompt 串行调用 llama-speculative，也就是请求层面的 batch_size=1。
"""

DATASET_ROOT = Path("/data1/datasets")
DATASET_NAMES = ("sharegpt", "mmlu_pro", "mt_bench", "humaneval")

DECODE_RE = re.compile(
    r"decoded\s+(?P<tokens>\d+)\s+tokens\s+in\s+(?P<seconds>[0-9.]+)\s+seconds,\s+speed:\s+(?P<speed>[0-9.]+)\s+t/s"
)
COUNT_RE = re.compile(r"^(?P<name>n_predict|n_draft|n_drafted|n_accept)\s*=\s*(?P<value>\d+)\s*$", re.MULTILINE)
ACCEPT_RE = re.compile(r"^accept\s*=\s*(?P<value>[0-9.]+)%\s*$", re.MULTILINE)
EVAL_RE = re.compile(
    r"llama_perf_context_print:\s+eval time =\s+"
    r"(?P<ms>[0-9.]+)\s+ms\s*/\s*(?P<runs>\d+)\s+runs\s+"
    r"\(\s*(?P<tpot>[0-9.]+)\s+ms per token,"
)
PROMPT_EVAL_RE = re.compile(
    r"llama_perf_context_print:\s+prompt eval time =\s+"
    r"(?P<ms>[0-9.]+)\s+ms\s*/\s*(?P<tokens>\d+)\s+tokens\s+"
    r"\(\s*(?P<tpot>[0-9.]+)\s+ms per token,"
)


class DatasetLoadError(RuntimeError):
    pass


@dataclass(frozen=True)
class Sample:
    dataset: str
    sample_id: str
    source_index: int
    prompt: str


def clean_prompt(value: Any) -> str:
    text = str(value).replace("\r\n", "\n").replace("\r", "\n").strip()
    return text


def non_empty_prompt(value: Any) -> str | None:
    text = clean_prompt(value)
    return text if text else None


def load_sharegpt(path: Path) -> list[Sample]:
    data_path = path / "sharegpt" / "ShareGPT_V3_unfiltered_cleaned_split.json"
    with data_path.open("r", encoding="utf-8") as f:
        rows = json.load(f)

    samples: list[Sample] = []
    for i, row in enumerate(rows):
        conversations = row.get("conversations") or []
        prompt = None
        for turn in conversations:
            if turn.get("from") in {"human", "user"}:
                prompt = non_empty_prompt(turn.get("value", ""))
                if prompt is not None:
                    break
        if prompt is None:
            continue
        samples.append(Sample("sharegpt", str(row.get("id", i)), i, prompt))
    return samples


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
            sample_id = str(row.get("question_id", i))
            samples.append(Sample("mt_bench", sample_id, i, prompt))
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
            sample_id = str(row.get("task_id", i)).replace("/", "_")
            samples.append(Sample("humaneval", sample_id, i, prompt))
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


def load_mmlu_pro(path: Path, split: str) -> list[Sample]:
    data_path = path / "mmlu_pro" / f"{split}-00000-of-00001.parquet"
    try:
        import pandas as pd

        df = pd.read_parquet(data_path)
    except Exception as exc:  # pandas raises ImportError when no parquet engine exists.
        raise DatasetLoadError(
            "mmlu_pro is stored as parquet. Install pyarrow or fastparquet in the active environment, "
            f"then rerun this script. Failed to read {data_path}: {exc}"
        ) from exc

    samples: list[Sample] = []
    for i, row in enumerate(df.to_dict("records")):
        prompt = format_mmlu_pro_prompt(row)
        if prompt is None:
            continue
        sample_id = str(row.get("question_id", row.get("id", i)))
        samples.append(Sample("mmlu_pro", sample_id, i, prompt))
    return samples


def load_dataset(name: str, path: Path, mmlu_split: str) -> list[Sample]:
    if name == "sharegpt":
        return load_sharegpt(path)
    if name == "mmlu_pro":
        return load_mmlu_pro(path, mmlu_split)
    if name == "mt_bench":
        return load_mt_bench(path)
    if name == "humaneval":
        return load_humaneval(path)
    raise ValueError(f"unknown dataset: {name}")


def parse_metrics(output: str) -> dict[str, Any]:
    metrics: dict[str, Any] = {}

    decode_match = DECODE_RE.search(output)
    if decode_match:
        tokens = int(decode_match.group("tokens"))
        seconds = float(decode_match.group("seconds"))
        speed = float(decode_match.group("speed"))
        metrics.update(
            {
                "decoded_tokens": tokens,
                "decode_seconds": seconds,
                "decode_tokens_per_second": speed,
                "decode_tpot_ms": seconds * 1000.0 / tokens if tokens > 0 else None,
            }
        )

    for match in COUNT_RE.finditer(output):
        metrics[match.group("name")] = int(match.group("value"))

    accept_match = ACCEPT_RE.search(output)
    if accept_match:
        metrics["accept_percent"] = float(accept_match.group("value"))

    eval_matches = list(EVAL_RE.finditer(output))
    if eval_matches:
        first = eval_matches[0]
        metrics.update(
            {
                "draft_eval_ms": float(first.group("ms")),
                "draft_eval_runs": int(first.group("runs")),
                "draft_eval_tpot_ms": float(first.group("tpot")),
            }
        )
    if len(eval_matches) >= 2:
        second = eval_matches[1]
        metrics.update(
            {
                "target_eval_ms": float(second.group("ms")),
                "target_eval_runs": int(second.group("runs")),
                "target_eval_tpot_ms": float(second.group("tpot")),
            }
        )

    prompt_eval_matches = list(PROMPT_EVAL_RE.finditer(output))
    if prompt_eval_matches:
        first = prompt_eval_matches[0]
        metrics.update(
            {
                "draft_prompt_eval_ms": float(first.group("ms")),
                "draft_prompt_eval_tokens": int(first.group("tokens")),
                "draft_prompt_eval_tpot_ms": float(first.group("tpot")),
            }
        )
    if len(prompt_eval_matches) >= 2:
        second = prompt_eval_matches[1]
        metrics.update(
            {
                "target_prompt_eval_ms": float(second.group("ms")),
                "target_prompt_eval_tokens": int(second.group("tokens")),
                "target_prompt_eval_tpot_ms": float(second.group("tpot")),
            }
        )

    return metrics


def sanitize_file_part(value: str) -> str:
    safe = []
    for ch in value:
        safe.append(ch if ch.isalnum() or ch in {"-", "_", "."} else "_")
    return "".join(safe)[:96] or "sample"


def build_command(args: argparse.Namespace, prompt: str, seed: int) -> list[str]:
    command: list[str] = []
    if args.taskset:
        command.extend(["taskset", "-c", args.taskset])

    command.extend(
        [
            str(args.binary),
            "-m",
            str(args.model),
            "-md",
            str(args.draft_model),
            "-p",
            prompt,
        ]
    )

    command.append("-e" if args.escape else "--no-escape")

    for override in args.override_tensor:
        command.extend(["-ot", override])

    command.extend(
        [
            "-n",
            str(args.n_predict),
            "-c",
            str(args.ctx_size),
            "-s",
            str(seed),
            "--draft",
            str(args.draft),
        ]
    )

    command.extend(args.extra_arg)
    return command


def command_preview(command: list[str]) -> str:
    preview = list(command)
    try:
        prompt_idx = preview.index("-p") + 1
        preview[prompt_idx] = "<PROMPT>"
    except (ValueError, IndexError):
        pass
    return shlex.join(preview)


def run_sample(args: argparse.Namespace, sample: Sample, out_dir: Path, ordinal: int) -> dict[str, Any]:
    seed = args.seed + ordinal if args.vary_seed else args.seed
    command = build_command(args, sample.prompt, seed)
    env = os.environ.copy()
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[var] = str(args.threads_env)

    started = time.perf_counter()
    timeout = None if args.timeout <= 0 else args.timeout
    try:
        proc = subprocess.run(
            command,
            env=env,
            cwd=args.repo_root,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            errors="replace",
            timeout=timeout,
            check=False,
        )
        output = proc.stdout
        returncode = proc.returncode
        timed_out = False
    except subprocess.TimeoutExpired as exc:
        output = exc.stdout or ""
        if isinstance(output, bytes):
            output = output.decode("utf-8", errors="replace")
        returncode = 124
        timed_out = True

    elapsed_seconds = time.perf_counter() - started
    metrics = parse_metrics(output)

    log_name = f"{sample.dataset}_{ordinal:05d}_{sanitize_file_part(sample.sample_id)}.log"
    log_path = out_dir / "logs" / log_name
    log_path.write_text(output, encoding="utf-8", errors="replace")

    ok = returncode == 0 and metrics.get("decode_tpot_ms") is not None
    record: dict[str, Any] = {
        "dataset": sample.dataset,
        "sample_id": sample.sample_id,
        "source_index": sample.source_index,
        "prompt_chars": len(sample.prompt),
        "prompt_preview": sample.prompt[: args.prompt_preview_chars],
        "seed": seed,
        "returncode": returncode,
        "timed_out": timed_out,
        "ok": ok,
        "elapsed_seconds": elapsed_seconds,
        "process_ms_per_decoded_token": (
            elapsed_seconds * 1000.0 / metrics["decoded_tokens"]
            if metrics.get("decoded_tokens")
            else None
        ),
        "raw_log": str(log_path),
        "command": command_preview(command),
    }
    record.update(metrics)

    if not ok:
        record["error"] = "timeout" if timed_out else "non-zero exit or missing decoded TPOT"

    return record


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


def summarize_dataset(dataset: str, records: list[dict[str, Any]]) -> dict[str, Any]:
    ok_records = [r for r in records if r.get("ok")]

    def collect(name: str) -> list[float]:
        return [float(r[name]) for r in ok_records if r.get(name) is not None]

    decode_tpot = collect("decode_tpot_ms")
    target_tpot = collect("target_eval_tpot_ms")
    draft_tpot = collect("draft_eval_tpot_ms")
    accept = collect("accept_percent")
    decoded_tokens = [int(r["decoded_tokens"]) for r in ok_records if r.get("decoded_tokens") is not None]

    return {
        "dataset": dataset,
        "status": "ok" if len(ok_records) == len(records) else "partial" if ok_records else "failed",
        "n_total": len(records),
        "n_ok": len(ok_records),
        "n_failed": len(records) - len(ok_records),
        "decoded_tokens_total": sum(decoded_tokens),
        "decode_tpot_ms_mean": mean_or_none(decode_tpot),
        "decode_tpot_ms_median": statistics.median(decode_tpot) if decode_tpot else None,
        "decode_tpot_ms_p90": percentile(decode_tpot, 0.90),
        "decode_tokens_per_second_mean": mean_or_none(collect("decode_tokens_per_second")),
        "target_eval_tpot_ms_mean": mean_or_none(target_tpot),
        "draft_eval_tpot_ms_mean": mean_or_none(draft_tpot),
        "accept_percent_mean": mean_or_none(accept),
    }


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
        tpot = row.get("decode_tpot_ms_mean")
        target = row.get("target_eval_tpot_ms_mean")
        accept = row.get("accept_percent_mean")
        tpot_s = f"{tpot:.3f} ms/token" if isinstance(tpot, (int, float)) else "n/a"
        target_s = f", target_eval={target:.3f} ms/token" if isinstance(target, (int, float)) else ""
        accept_s = f", accept={accept:.2f}%" if isinstance(accept, (int, float)) else ""
        print(f"  {dataset}: {n_ok}/{n_total} ok, decode_tpot={tpot_s}{target_s}{accept_s}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Benchmark llama-speculative TPOT on local datasets. Prompts are run one at a time "
            "(request batch_size=1); the llama-speculative process is invoked once per prompt."
        )
    )
    parser.add_argument("--dataset", action="append", help="Dataset to run: all, sharegpt, mmlu_pro, mt_bench, humaneval. Can repeat or use comma lists.")
    parser.add_argument("--list-datasets", action="store_true", help="Print available dataset names and exit.")
    parser.add_argument("--dataset-root", type=Path, default=DATASET_ROOT)
    parser.add_argument("--mmlu-split", choices=("validation", "test"), default="validation")
    parser.add_argument("--limit", type=int, default=16, help="Prompts per dataset. Use -1 for all prompts.")
    parser.add_argument("--offset", type=int, default=0, help="Skip this many prompts per selected dataset before applying --limit.")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true", help="Load prompts and print the command shape without running llama-speculative.")

    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--binary", type=Path, default=Path("./build/bin/llama-speculative"))
    parser.add_argument("--model", type=Path, default=Path("/data1/models/Qwen3-30B-A3B-gguf.gguf"))
    parser.add_argument("--draft-model", type=Path, default=Path("/data1/models/Qwen3-4B-Q8_0.gguf"))
    parser.add_argument("--override-tensor", action="append", default=[r"\.ffn_(up|down|gate)_exps=CPU"])
    parser.add_argument("--n-predict", type=int, default=512)
    parser.add_argument("--ctx-size", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=8)
    parser.add_argument("--vary-seed", action="store_true", help="Use seed + sample ordinal instead of the same seed for every prompt.")
    parser.add_argument("--draft", type=int, default=8)
    parser.add_argument("--taskset", default="32-63", help="CPU range passed to taskset -c. Empty string disables taskset.")
    parser.add_argument("--threads-env", type=int, default=16, help="Value for OMP/MKL/OPENBLAS/NUMEXPR thread environment variables.")
    parser.add_argument("--timeout", type=float, default=0.0, help="Per-prompt timeout in seconds. 0 disables timeout.")
    parser.add_argument("--escape", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--extra-arg", action="append", default=[], help="Append one extra llama-speculative argument. Repeat for multiple args.")
    parser.add_argument("--prompt-preview-chars", type=int, default=160)
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if args.list_datasets:
        print("\n".join(DATASET_NAMES))
        return 0

    datasets = expand_datasets(args.dataset)
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = args.output_dir or Path("bench-results") / f"speculative-tpot-{timestamp}"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "logs").mkdir(parents=True, exist_ok=True)

    config = vars(args).copy()
    config["dataset"] = datasets
    for key, value in list(config.items()):
        if isinstance(value, Path):
            config[key] = str(value)
    (out_dir / "run_config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    all_records: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []

    for dataset in datasets:
        print(f"\nLoading {dataset}...")
        try:
            samples = load_dataset(dataset, args.dataset_root, args.mmlu_split)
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

        first_command = command_preview(build_command(args, samples[0].prompt, args.seed))
        print(f"  selected prompts: {len(samples)}")
        print(f"  command: {first_command}")

        if args.dry_run:
            row = {"dataset": dataset, "status": "dry_run", "n_total": len(samples), "n_ok": 0, "n_failed": 0}
            summary_rows.append(row)
            continue

        records: list[dict[str, Any]] = []
        for local_idx, sample in enumerate(samples):
            ordinal = len(all_records)
            print(f"  [{dataset}] {local_idx + 1}/{len(samples)} sample_id={sample.sample_id}", flush=True)
            record = run_sample(args, sample, out_dir, ordinal)
            records.append(record)
            all_records.append(record)
            write_jsonl(out_dir / "results.jsonl", all_records)
            if record.get("ok"):
                print(f"    decode_tpot={record['decode_tpot_ms']:.3f} ms/token")
            else:
                print(f"    failed: {record.get('error')} (log: {record.get('raw_log')})")

        summary_rows.append(summarize_dataset(dataset, records))

    write_csv(out_dir / "summary.csv", summary_rows)
    write_jsonl(out_dir / "results.jsonl", all_records)
    print_summary(summary_rows)
    print(f"\nWrote results to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
