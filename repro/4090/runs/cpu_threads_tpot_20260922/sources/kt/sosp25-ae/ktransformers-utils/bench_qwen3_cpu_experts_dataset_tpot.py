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
import types
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

"""
Benchmark ktransformers Qwen3-30B-A3B CPU-experts TPOT on local datasets.

Example:
  source /home/linke/miniconda3/etc/profile.d/conda.sh
  conda activate ktransformers
  cd /home/linke/ktransformers

  PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  CUDA_VISIBLE_DEVICES=0 python sosp25-ae/ktransformers-utils/bench_qwen3_cpu_experts_dataset_tpot.py \
    --dataset mmlu_pro \
    --limit -1 \
    --cpu-infer-threads 16 \
    --threads-env 16 \
    --cpu-affinity 0-31

The script loads the model once, then runs prompts serially with request
batch_size=1. It measures TTFT and decode TPOT for each prompt.
"""

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = Path(__file__).resolve().parent
DATASET_ROOT = Path("/data1/datasets")
DATASET_NAMES = ("sharegpt", "mmlu_pro", "mt_bench", "humaneval")
BENCHMARK_MODEL_NAME = "Qwen3"
DEFAULT_MODEL_PATH = Path("/data1/models/Qwen3-30B-A3B")
DEFAULT_RULE_PATH = SCRIPT_DIR / "Qwen3Moe-serve-bf16-cpu-experts.yaml"
DEFAULT_OUTPUT_PREFIX = "ktransformers_qwen3_cpu_experts_tpot"
DEFAULT_PROMPT_FORMAT = "chat"


class DatasetLoadError(RuntimeError):
    pass


@dataclass(frozen=True)
class Sample:
    dataset: str
    sample_id: str
    source_index: int
    prompt: str


def clean_prompt(value: Any) -> str:
    return str(value).replace("\r\n", "\n").replace("\r", "\n").strip()


def non_empty_prompt(value: Any) -> str | None:
    text = clean_prompt(value)
    return text if text else None


def load_sharegpt(root: Path) -> list[Sample]:
    data_path = root / "sharegpt" / "ShareGPT_V3_unfiltered_cleaned_split.json"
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
        if prompt is not None:
            samples.append(Sample("sharegpt", str(row.get("id", i)), i, prompt))
    return samples


def load_mt_bench(root: Path) -> list[Sample]:
    data_path = root / "mt_bench" / "question.jsonl"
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


def load_humaneval(root: Path) -> list[Sample]:
    data_path = root / "humaneval" / "HumanEval.jsonl.gz"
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


def read_parquet_rows(path: Path) -> list[dict[str, Any]]:
    try:
        import pyarrow.parquet as pq

        return pq.read_table(path).to_pylist()
    except Exception as pyarrow_exc:
        try:
            import pandas as pd

            return pd.read_parquet(path).to_dict("records")
        except Exception as pandas_exc:
            raise DatasetLoadError(
                f"Could not read parquet file {path}. Tried pyarrow ({pyarrow_exc}) "
                f"and pandas ({pandas_exc})."
            ) from pandas_exc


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


def load_mmlu_pro(root: Path, split: str) -> list[Sample]:
    data_path = root / "mmlu_pro" / f"{split}-00000-of-00001.parquet"
    rows = read_parquet_rows(data_path)
    samples: list[Sample] = []
    for i, row in enumerate(rows):
        prompt = format_mmlu_pro_prompt(row)
        if prompt is None:
            continue
        sample_id = str(row.get("question_id", row.get("id", i)))
        samples.append(Sample("mmlu_pro", sample_id, i, prompt))
    return samples


def load_dataset(name: str, root: Path, mmlu_split: str) -> list[Sample]:
    if name == "sharegpt":
        return load_sharegpt(root)
    if name == "mmlu_pro":
        return load_mmlu_pro(root, mmlu_split)
    if name == "mt_bench":
        return load_mt_bench(root)
    if name == "humaneval":
        return load_humaneval(root)
    raise ValueError(f"unknown dataset: {name}")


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


def parse_cpu_set(value: str) -> set[int]:
    cpus: set[int] = set()
    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start_s, end_s = part.split("-", 1)
            start = int(start_s)
            end = int(end_s)
            if end < start:
                raise ValueError(f"invalid CPU range: {part}")
            cpus.update(range(start, end + 1))
        else:
            cpus.add(int(part))
    if not cpus:
        raise ValueError("empty CPU affinity")
    return cpus


def apply_cpu_affinity(cpu_affinity: str) -> list[int] | None:
    if not cpu_affinity:
        return None
    cpus = parse_cpu_set(cpu_affinity)
    if not hasattr(os, "sched_setaffinity"):
        raise RuntimeError("CPU affinity is not supported on this platform")
    os.sched_setaffinity(0, cpus)
    return sorted(cpus)


def configure_thread_env(threads: int) -> None:
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = str(threads)


def patch_qwen3_attention_compat(model: Any) -> None:
    for layer in model.model.layers:
        attn = layer.self_attn
        raw_forward = attn.forward

        def make_compatible(raw_forward: Any) -> Any:
            def compatible_forward(
                self: Any,
                hidden_states: Any,
                attention_mask: Any = None,
                position_ids: Any = None,
                past_key_value: Any = None,
                output_attentions: bool = False,
                use_cache: bool = False,
                cache_position: Any = None,
                position_embeddings: Any = None,
                **kwargs: Any,
            ) -> Any:
                return raw_forward(
                    hidden_states=hidden_states,
                    position_embeddings=position_embeddings,
                    attention_mask=attention_mask,
                    past_key_value=past_key_value,
                    cache_position=cache_position,
                )

            return compatible_forward

        attn.forward = types.MethodType(make_compatible(raw_forward), attn)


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
    ordered = sorted(values)
    return {
        "count": float(len(values)),
        "avg_s": sum(values) / len(values),
        "min_s": min(values),
        "max_s": max(values),
        "p50_s": statistics.median(ordered),
        "p90_s": percentile(values, 0.90) or 0.0,
        "p95_s": percentile(values, 0.95) or 0.0,
    }


class Qwen3CpuExpertsRunner:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.torch = None
        self.tokenizer = None
        self.model = None
        self.config = None
        self.dtype = None
        self.device_map = None
        self.input_device = None
        self.cuda_devices = None
        self.StaticCache = None
        self.CUDAGraphRunner = None
        self.Config = None
        self.load_s = None

    def sync_cuda(self) -> None:
        for device in self.cuda_devices or []:
            if str(device).startswith("cuda"):
                self.torch.cuda.synchronize(device)

    def pick_cuda_devices(self, get_all_used_cuda_device: Any) -> list[Any]:
        devices = get_all_used_cuda_device(self.device_map)
        if not devices and str(self.input_device).startswith("cuda"):
            devices = [self.input_device]
        return devices

    def materialize_qwen3_rope(self, Qwen3MoeRotaryEmbedding: Any) -> None:
        rotary = self.model.model.rotary_emb
        inv_freq = getattr(rotary, "inv_freq", None)
        if inv_freq is not None and getattr(inv_freq, "is_meta", False):
            self.model.model.rotary_emb = Qwen3MoeRotaryEmbedding(self.config, device=self.input_device)
            self.model.model.rotary_emb.to(self.input_device)

    def load(self) -> None:
        import torch
        from transformers import AutoConfig, AutoTokenizer

        from ktransformers.models.custom_cache import StaticCache
        from ktransformers.models.modeling_qwen3_moe import Qwen3MoeForCausalLM, Qwen3MoeRotaryEmbedding
        from ktransformers.optimize.optimize import optimize_and_load_gguf
        from ktransformers.server.config.config import Config
        from ktransformers.util.cuda_graph_runner import CUDAGraphRunner
        from ktransformers.util.utils import get_all_used_cuda_device, get_device

        self.torch = torch
        self.StaticCache = StaticCache
        self.CUDAGraphRunner = CUDAGraphRunner
        self.Config = Config

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for this benchmark")

        torch.set_grad_enabled(False)
        torch.backends.cuda.matmul.allow_tf32 = True
        try:
            torch.set_num_threads(self.args.threads_env)
        except RuntimeError:
            pass
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass

        Config().force_think = bool(self.args.enable_thinking)
        Config().cpu_infer = self.args.cpu_infer_threads
        torch.manual_seed(self.args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.args.seed)

        load_start = time.perf_counter()
        model_path = str(self.args.model_path)
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        self.config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
        self.dtype = getattr(self.config, "torch_dtype", torch.bfloat16) or torch.bfloat16
        torch.set_default_dtype(self.dtype)

        arch = getattr(self.config, "architectures", [""])[0]
        if "Qwen3Moe" not in arch:
            raise RuntimeError(f"expected Qwen3Moe architecture, got {arch!r}")

        with torch.device("meta"):
            self.model = Qwen3MoeForCausalLM(self.config)

        optimize_and_load_gguf(self.model, str(self.args.rule_path), str(self.args.model_path), self.config)
        patch_qwen3_attention_compat(self.model)
        self.model.eval()

        self.device_map = self.model.gguf_loader.tensor_device_map
        self.input_device = get_device("blk.0.self_attn", self.device_map)
        if self.input_device == "cuda":
            self.input_device = "cuda:0"
        self.cuda_devices = self.pick_cuda_devices(get_all_used_cuda_device)
        self.materialize_qwen3_rope(Qwen3MoeRotaryEmbedding)
        self.sync_cuda()
        self.load_s = time.perf_counter() - load_start

    def build_input_ids(self, prompt: str) -> tuple[Any, dict[str, Any]]:
        if self.args.prompt_format == "raw":
            input_ids = self.tokenizer(prompt, return_tensors="pt").input_ids
        else:
            messages = [{"role": "user", "content": prompt}]
            kwargs = {
                "add_generation_prompt": True,
                "return_tensors": "pt",
            }
            try:
                input_ids = self.tokenizer.apply_chat_template(
                    messages,
                    enable_thinking=bool(self.args.enable_thinking),
                    **kwargs,
                )
            except TypeError:
                input_ids = self.tokenizer.apply_chat_template(messages, **kwargs)

        original_tokens = int(input_ids.shape[1])
        max_prompt_tokens = self.args.max_context_length - self.args.max_new_tokens - 8
        if max_prompt_tokens <= 0:
            raise ValueError("--max-context-length must be larger than --max-new-tokens + 8")

        truncated = False
        if original_tokens > max_prompt_tokens:
            truncated = True
            if self.args.truncate_side == "left":
                input_ids = input_ids[:, -max_prompt_tokens:]
            else:
                input_ids = input_ids[:, :max_prompt_tokens]

        info = {
            "prompt_tokens_before_truncation": original_tokens,
            "prompt_tokens": int(input_ids.shape[1]),
            "prompt_truncated": truncated,
            "prompt_truncated_tokens": max(0, original_tokens - int(input_ids.shape[1])),
        }
        return input_ids, info

    def pick_next_token(self, logits: Any) -> Any:
        scores = logits[:, -1, :].float()
        if not self.args.sample:
            return self.torch.argmax(scores, dim=-1)

        scores = scores / self.args.temperature
        if self.args.top_k > 0:
            topk_values, _ = self.torch.topk(scores, self.args.top_k, dim=-1)
            kth = topk_values[:, -1, None]
            scores = scores.masked_fill(scores < kth, -float("inf"))
        if 0.0 < self.args.top_p < 1.0:
            sorted_logits, sorted_indices = self.torch.sort(scores, descending=True, dim=-1)
            sorted_probs = self.torch.softmax(sorted_logits, dim=-1)
            cumulative_probs = self.torch.cumsum(sorted_probs, dim=-1)
            remove = cumulative_probs > self.args.top_p
            remove[:, 1:] = remove[:, :-1].clone()
            remove[:, 0] = False
            indices_to_remove = remove.scatter(1, sorted_indices, remove)
            scores = scores.masked_fill(indices_to_remove, -float("inf"))
        probs = self.torch.softmax(scores, dim=-1)
        return self.torch.multinomial(probs, num_samples=1).squeeze(1)

    def eos_ids(self) -> set[int]:
        eos = self.tokenizer.eos_token_id
        if eos is None:
            return set()
        if isinstance(eos, int):
            return {eos}
        return set(eos)

    def generate(self, prompt: str, seed: int) -> dict[str, Any]:
        torch = self.torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        with torch.inference_mode():
            input_ids, prompt_info = self.build_input_ids(prompt)
            prompt_tokens = int(input_ids.shape[1])
            max_cache_len = prompt_tokens + self.args.max_new_tokens + 8
            past_key_values = self.StaticCache(
                config=self.model.config,
                max_batch_size=1,
                max_cache_len=max_cache_len,
                device=self.device_map,
                dtype=self.dtype,
            )

            cache_position = torch.arange(prompt_tokens, device=self.input_device, dtype=torch.int32)
            inputs_embeds = self.model.model.embed_tokens(input_ids.to("cpu")).to(self.input_device)

            self.sync_cuda()
            ttft_start = time.perf_counter()
            logits = self.model(
                inputs_embeds=inputs_embeds,
                cache_position=cache_position,
                past_key_values=past_key_values,
                return_dict=False,
                use_cache=True,
            )[0].to(self.input_device)
            next_token = self.pick_next_token(logits)
            self.sync_cuda()
            ttft_s = time.perf_counter() - ttft_start

            generated_ids = [int(next_token.item())]
            cache_position = torch.tensor([prompt_tokens], device=self.input_device, dtype=torch.int32)
            position_ids = cache_position.unsqueeze(0)
            cur_token = next_token.unsqueeze(0)

            graph_runner = None
            capture_step = self.args.cuda_graph_capture_step
            capture_s = None
            decode_times: list[float] = []
            graph_times: list[float] = []
            stopped_on_eos = generated_ids[-1] in self.eos_ids()

            for step in range(1, self.args.max_new_tokens):
                if stopped_on_eos:
                    break

                self.sync_cuda()
                step_start = time.perf_counter()

                if (not self.args.disable_cuda_graph) and step == capture_step:
                    capture_start = time.perf_counter()
                    graph_runner = self.CUDAGraphRunner()
                    graph_runner.capture(
                        self.model,
                        cur_token,
                        position_ids,
                        cache_position,
                        past_key_values,
                        self.input_device,
                        return_dict=False,
                        use_cache=True,
                    )
                    self.sync_cuda()
                    capture_s = time.perf_counter() - capture_start

                if graph_runner is None:
                    inputs_embeds = self.model.model.embed_tokens(cur_token.to("cpu")).to(self.input_device)
                    logits = self.model(
                        inputs_embeds=inputs_embeds,
                        cache_position=cache_position,
                        position_ids=position_ids,
                        past_key_values=past_key_values,
                        return_dict=False,
                        use_cache=True,
                    )[0]
                else:
                    logits = graph_runner(cur_token, position_ids, cache_position)

                past_key_values.change_seq_length(1)
                self.sync_cuda()
                step_s = time.perf_counter() - step_start

                next_token = self.pick_next_token(logits)
                token_id = int(next_token.item())
                generated_ids.append(token_id)
                decode_times.append(step_s)
                if graph_runner is not None and step > capture_step:
                    graph_times.append(step_s)

                stopped_on_eos = token_id in self.eos_ids()
                cur_token = next_token.unsqueeze(0)
                cache_position = cache_position + 1
                position_ids = cache_position.unsqueeze(0)

            decoded = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
            including_capture = sum(decode_times) / len(decode_times) if decode_times else None
            graph_only = sum(graph_times) / len(graph_times) if graph_times else None
            chosen_tpot = graph_only if graph_only is not None else including_capture

            result = {
                **prompt_info,
                "generated_tokens": len(generated_ids),
                "stopped_on_eos": stopped_on_eos,
                "ttft_s": ttft_s,
                "ttft_ms": ttft_s * 1000.0,
                "decode_tpot_s": chosen_tpot,
                "decode_tpot_ms": chosen_tpot * 1000.0 if chosen_tpot is not None else None,
                "decode_tpot_source": "graph_replay_only" if graph_only is not None else "including_capture",
                "decode_tpot_including_capture_s": including_capture,
                "decode_tpot_including_capture_ms": including_capture * 1000.0 if including_capture is not None else None,
                "decode_tpot_graph_replay_only_s": graph_only,
                "decode_tpot_graph_replay_only_ms": graph_only * 1000.0 if graph_only is not None else None,
                "decode_tokens_per_second": 1.0 / chosen_tpot if chosen_tpot else None,
                "cuda_graph_used": graph_runner is not None,
                "cuda_graph_capture_s": capture_s,
                "cuda_graph_capture_ms": capture_s * 1000.0 if capture_s is not None else None,
                "decode_times_s": decode_times,
                "graph_replay_times_s": graph_times,
                "decode_time_summary": time_summary_seconds(decode_times),
                "graph_replay_time_summary": time_summary_seconds(graph_times),
                "output_text": decoded,
            }

            del graph_runner
            del past_key_values
            if self.args.empty_cache_between_samples:
                torch.cuda.empty_cache()
            return result


def summarize_dataset(dataset: str, records: list[dict[str, Any]]) -> dict[str, Any]:
    ok_records = [r for r in records if r.get("ok")]

    def collect(name: str) -> list[float]:
        return [float(r[name]) for r in ok_records if r.get(name) is not None]

    tpot = collect("decode_tpot_ms")
    tpot_graph = collect("decode_tpot_graph_replay_only_ms")
    tpot_capture = collect("decode_tpot_including_capture_ms")
    ttft = collect("ttft_ms")
    generated_tokens = [int(r["generated_tokens"]) for r in ok_records if r.get("generated_tokens") is not None]

    return {
        "dataset": dataset,
        "status": "ok" if len(ok_records) == len(records) else "partial" if ok_records else "failed",
        "n_total": len(records),
        "n_ok": len(ok_records),
        "n_failed": len(records) - len(ok_records),
        "generated_tokens_total": sum(generated_tokens),
        "decode_tpot_ms_mean": mean_or_none(tpot),
        "decode_tpot_ms_median": statistics.median(tpot) if tpot else None,
        "decode_tpot_ms_p90": percentile(tpot, 0.90),
        "decode_tokens_per_second_mean": mean_or_none(collect("decode_tokens_per_second")),
        "decode_tpot_graph_replay_only_ms_mean": mean_or_none(tpot_graph),
        "decode_tpot_including_capture_ms_mean": mean_or_none(tpot_capture),
        "ttft_ms_mean": mean_or_none(ttft),
        "ttft_ms_median": statistics.median(ttft) if ttft else None,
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
        ttft = row.get("ttft_ms_mean")
        speed = row.get("decode_tokens_per_second_mean")
        tpot_s = f"{tpot:.3f} ms/token" if isinstance(tpot, (int, float)) else "n/a"
        ttft_s = f", ttft={ttft:.3f} ms" if isinstance(ttft, (int, float)) else ""
        speed_s = f", speed={speed:.3f} tok/s" if isinstance(speed, (int, float)) else ""
        print(f"  {dataset}: {n_ok}/{n_total} ok, tpot={tpot_s}{speed_s}{ttft_s}")


def command_preview(args: argparse.Namespace) -> str:
    argv = [sys.executable, __file__]
    for key, value in vars(args).items():
        option = "--" + key.replace("_", "-")
        if isinstance(value, bool):
            if value:
                argv.append(option)
        elif isinstance(value, list):
            for item in value:
                argv.extend([option, str(item)])
        elif value is not None:
            argv.extend([option, str(value)])
    return shlex.join(argv)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            f"Benchmark ktransformers {BENCHMARK_MODEL_NAME} CPU-experts TPOT on /data1/datasets. "
            "Prompts are run serially with request batch_size=1."
        )
    )
    parser.add_argument("--dataset", action="append", help="Dataset: all, sharegpt, mmlu_pro, mt_bench, humaneval. Can repeat or use comma lists.")
    parser.add_argument("--list-datasets", action="store_true", help="Print available dataset names and exit.")
    parser.add_argument("--dataset-root", type=Path, default=DATASET_ROOT)
    parser.add_argument("--mmlu-split", choices=("validation", "test"), default="validation")
    parser.add_argument("--limit", type=int, default=16, help="Prompts per dataset. Use -1 for all prompts.")
    parser.add_argument("--offset", type=int, default=0, help="Skip this many prompts per selected dataset before applying --limit.")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true", help="Load prompts and print settings without loading the model.")

    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--rule-path", type=Path, default=DEFAULT_RULE_PATH)
    parser.add_argument("--batch-size", type=int, default=1, help="Fixed request batch size. Only 1 is supported.")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--max-context-length", type=int, default=4096)
    parser.add_argument(
        "--prompt-format",
        choices=("chat", "raw"),
        default=DEFAULT_PROMPT_FORMAT,
        help="Use a chat template or tokenize each dataset prompt as raw text.",
    )
    parser.add_argument("--truncate-side", choices=("left", "right"), default="left")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--vary-seed", action="store_true", help="Use seed + global sample ordinal for each prompt.")

    parser.add_argument("--cpu-infer-threads", type=int, default=16, help="Config().cpu_infer worker threads.")
    parser.add_argument("--threads-env", type=int, default=16, help="OMP/MKL/OPENBLAS/NUMEXPR thread env value.")
    parser.add_argument("--cpu-affinity", default="", help="Optional CPU set for this process, e.g. 0-15 or 32-47.")
    parser.add_argument("--disable-cuda-graph", action="store_true")
    parser.add_argument("--cuda-graph-capture-step", type=int, default=2)
    parser.add_argument("--empty-cache-between-samples", action="store_true")

    parser.add_argument("--sample", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument("--prompt-preview-chars", type=int, default=160)
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.batch_size != 1:
        raise SystemExit("Only batch_size=1 is supported by this benchmark script.")
    if args.max_new_tokens < 2:
        raise SystemExit("--max-new-tokens must be >= 2 to measure TPOT.")
    if args.cpu_infer_threads <= 0:
        raise SystemExit("--cpu-infer-threads must be > 0")
    if args.threads_env <= 0:
        raise SystemExit("--threads-env must be > 0")
    if args.sample and args.temperature <= 0:
        raise SystemExit("--temperature must be > 0 when sampling is enabled")
    if args.top_k < 0:
        raise SystemExit("--top-k must be >= 0")
    if not (0.0 <= args.top_p <= 1.0):
        raise SystemExit("--top-p must be in [0, 1]")
    if args.cuda_graph_capture_step < 1:
        raise SystemExit("--cuda-graph-capture-step must be >= 1")


def main() -> int:
    args = parse_args()
    validate_args(args)

    if args.list_datasets:
        print("\n".join(DATASET_NAMES))
        return 0

    datasets = expand_datasets(args.dataset)
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = args.output_dir or REPO_ROOT / "benchmark_outputs" / f"{DEFAULT_OUTPUT_PREFIX}_{timestamp}"
    out_dir.mkdir(parents=True, exist_ok=True)

    affinity = apply_cpu_affinity(args.cpu_affinity)
    configure_thread_env(args.threads_env)

    config = vars(args).copy()
    config["dataset"] = datasets
    config["effective_cpu_affinity"] = affinity
    config["command_preview"] = command_preview(args)
    for key, value in list(config.items()):
        if isinstance(value, Path):
            config[key] = str(value)
    (out_dir / "run_config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    all_records: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    selected: dict[str, list[Sample]] = {}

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

        selected[dataset] = samples
        if not samples:
            row = {"dataset": dataset, "status": "empty", "n_total": 0, "n_ok": 0, "n_failed": 0}
            summary_rows.append(row)
            print("  no prompts selected")
            continue

        print(f"  selected prompts: {len(samples)}")
        print(f"  first prompt preview: {samples[0].prompt[: args.prompt_preview_chars]!r}")
        if args.dry_run:
            summary_rows.append({"dataset": dataset, "status": "dry_run", "n_total": len(samples), "n_ok": 0, "n_failed": 0})

    if args.dry_run:
        write_csv(out_dir / "summary.csv", summary_rows)
        print_summary(summary_rows)
        print(f"\nWrote dry-run config to {out_dir}")
        return 0

    total_selected = sum(len(samples) for samples in selected.values())
    if total_selected == 0:
        write_csv(out_dir / "summary.csv", summary_rows)
        print_summary(summary_rows)
        print(f"\nNo prompts to run. Wrote config to {out_dir}")
        return 1

    print("\nLoading ktransformers model once...")
    runner_class = globals().get("RUNNER_CLASS", Qwen3CpuExpertsRunner)
    runner = runner_class(args)
    runner.load()
    print(f"  model loaded in {runner.load_s:.3f}s")
    print(f"  cpu_infer_threads={args.cpu_infer_threads}, threads_env={args.threads_env}, cpu_affinity={affinity or 'process default'}")

    for dataset in datasets:
        samples = selected.get(dataset, [])
        if not samples:
            continue

        records: list[dict[str, Any]] = []
        for local_idx, sample in enumerate(samples):
            ordinal = len(all_records)
            seed = args.seed + ordinal if args.vary_seed else args.seed
            print(f"  [{dataset}] {local_idx + 1}/{len(samples)} sample_id={sample.sample_id}", flush=True)
            started = time.perf_counter()
            record: dict[str, Any] = {
                "dataset": sample.dataset,
                "sample_id": sample.sample_id,
                "source_index": sample.source_index,
                "prompt_chars": len(sample.prompt),
                "prompt_preview": sample.prompt[: args.prompt_preview_chars],
                "seed": seed,
            }
            try:
                result = runner.generate(sample.prompt, seed)
                elapsed_s = time.perf_counter() - started
                record.update(result)
                record["elapsed_s"] = elapsed_s
                record["ok"] = record.get("decode_tpot_ms") is not None
                if record["ok"]:
                    print(
                        f"    tpot={record['decode_tpot_ms']:.3f} ms/token "
                        f"({record['decode_tpot_source']}), ttft={record['ttft_ms']:.3f} ms, "
                        f"generated={record['generated_tokens']}"
                    )
                else:
                    record["error"] = "missing TPOT"
                    print("    failed: missing TPOT")
            except Exception as exc:
                elapsed_s = time.perf_counter() - started
                record.update(
                    {
                        "ok": False,
                        "elapsed_s": elapsed_s,
                        "error": repr(exc),
                    }
                )
                print(f"    failed: {exc!r}")

            records.append(record)
            all_records.append(record)
            write_jsonl(out_dir / "results.jsonl", all_records)

        summary_rows.append(summarize_dataset(dataset, records))
        write_csv(out_dir / "summary.csv", summary_rows)

    write_jsonl(out_dir / "results.jsonl", all_records)
    write_csv(out_dir / "summary.csv", summary_rows)
    print_summary(summary_rows)
    print(f"\nWrote results to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
