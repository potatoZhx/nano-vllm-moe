#!/usr/bin/env python3
import argparse
import csv
import json
import os
import statistics
import subprocess
import threading
import time
import types
from contextlib import nullcontext

import psutil
import torch
from transformers import AutoConfig, AutoTokenizer

from ktransformers.models.custom_cache import StaticCache
from ktransformers.models.modeling_qwen3_moe import Qwen3MoeForCausalLM, Qwen3MoeRotaryEmbedding
from ktransformers.optimize.optimize import optimize_and_load_gguf
from ktransformers.server.config.config import Config
from ktransformers.util.cuda_graph_runner import CUDAGraphRunner
from ktransformers.util.utils import get_all_used_cuda_device, get_device


def patch_qwen3_attention_compat(model):
    for layer in model.model.layers:
        attn = layer.self_attn
        raw_forward = attn.forward

        def make_compatible(raw_forward):
            def compatible_forward(
            self,
            hidden_states,
            attention_mask=None,
            position_ids=None,
            past_key_value=None,
            output_attentions=False,
            use_cache=False,
            cache_position=None,
            position_embeddings=None,
            **kwargs,
            ):
                return raw_forward(
                    hidden_states=hidden_states,
                    position_embeddings=position_embeddings,
                    attention_mask=attention_mask,
                    past_key_value=past_key_value,
                    cache_position=cache_position,
                )
            return compatible_forward

        attn.forward = types.MethodType(make_compatible(raw_forward), attn)


def sync_cuda(devices):
    for device in devices:
        if str(device).startswith("cuda"):
            torch.cuda.synchronize(device)


def pick_cuda_devices(device_map, fallback):
    devices = get_all_used_cuda_device(device_map)
    if not devices and str(fallback).startswith("cuda"):
        devices = [fallback]
    return devices


def materialize_qwen3_rope(model, config, device):
    rotary = model.model.rotary_emb
    inv_freq = getattr(rotary, "inv_freq", None)
    if inv_freq is not None and getattr(inv_freq, "is_meta", False):
        model.model.rotary_emb = Qwen3MoeRotaryEmbedding(config, device=device)
        model.model.rotary_emb.to(device)


class SystemSampler:
    def __init__(self, interval_s=0.1):
        self.interval_s = interval_s
        self.stop_event = threading.Event()
        self.samples = []
        self.thread = None
        self.process = psutil.Process(os.getpid())

    def __enter__(self):
        self.process.cpu_percent(None)
        psutil.cpu_percent(None)
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=2.0)

    def _gpu_rows(self):
        cmd = [
            "nvidia-smi",
            "--query-gpu=index,utilization.gpu,utilization.memory,memory.used,power.draw,clocks.sm,clocks.mem,temperature.gpu",
            "--format=csv,noheader,nounits",
        ]
        try:
            out = subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL, timeout=1.0)
        except Exception:
            return []
        rows = []
        for row in csv.reader(out.splitlines()):
            if len(row) < 8:
                continue
            rows.append(
                {
                    "index": int(row[0].strip()),
                    "gpu_util": float(row[1].strip()),
                    "mem_util": float(row[2].strip()),
                    "mem_used_mb": float(row[3].strip()),
                    "power_w": float(row[4].strip()),
                    "sm_clock_mhz": float(row[5].strip()),
                    "mem_clock_mhz": float(row[6].strip()),
                    "temperature_c": float(row[7].strip()),
                }
            )
        return rows

    def _run(self):
        while not self.stop_event.is_set():
            sample = {
                "t": time.perf_counter(),
                "proc_cpu_percent": self.process.cpu_percent(None),
                "system_cpu_percent": psutil.cpu_percent(None),
                "rss_mb": self.process.memory_info().rss / (1024 * 1024),
                "num_threads": self.process.num_threads(),
                "gpus": self._gpu_rows(),
            }
            self.samples.append(sample)
            self.stop_event.wait(self.interval_s)

    @staticmethod
    def _summary(values):
        if not values:
            return None
        values = sorted(values)
        return {
            "avg": sum(values) / len(values),
            "max": max(values),
            "p50": statistics.median(values),
            "p95": values[min(len(values) - 1, int(0.95 * (len(values) - 1)))],
        }

    def summary(self):
        gpu_by_index = {}
        for sample in self.samples:
            for gpu in sample["gpus"]:
                gpu_by_index.setdefault(gpu["index"], []).append(gpu)
        return {
            "sample_count": len(self.samples),
            "interval_s": self.interval_s,
            "process_cpu_percent": self._summary([s["proc_cpu_percent"] for s in self.samples]),
            "system_cpu_percent": self._summary([s["system_cpu_percent"] for s in self.samples]),
            "rss_mb": self._summary([s["rss_mb"] for s in self.samples]),
            "num_threads": self._summary([s["num_threads"] for s in self.samples]),
            "gpu": {
                str(idx): {
                    "gpu_util_percent": self._summary([g["gpu_util"] for g in rows]),
                    "mem_util_percent": self._summary([g["mem_util"] for g in rows]),
                    "mem_used_mb": self._summary([g["mem_used_mb"] for g in rows]),
                    "power_w": self._summary([g["power_w"] for g in rows]),
                    "sm_clock_mhz": self._summary([g["sm_clock_mhz"] for g in rows]),
                    "mem_clock_mhz": self._summary([g["mem_clock_mhz"] for g in rows]),
                    "temperature_c": self._summary([g["temperature_c"] for g in rows]),
                }
                for idx, rows in gpu_by_index.items()
            },
        }


def time_summary(values):
    if not values:
        return None
    sorted_values = sorted(values)
    return {
        "count": len(values),
        "avg_s": sum(values) / len(values),
        "min_s": min(values),
        "max_s": max(values),
        "p50_s": statistics.median(sorted_values),
        "p95_s": sorted_values[min(len(sorted_values) - 1, int(0.95 * (len(sorted_values) - 1)))],
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", default="/data1/models/Qwen3-30B-A3B")
    parser.add_argument(
        "--rule-path",
        default="sosp25-ae/ktransformers-utils/Qwen3Moe-serve-bf16-cpu-experts.yaml",
    )
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--prompt", default="Briefly explain heterogeneous LLM inference in two sentences.")
    parser.add_argument("--disable-cuda-graph", action="store_true")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--profile-output", default="")
    parser.add_argument("--profile-row-limit", type=int, default=30)
    parser.add_argument("--sample", action="store_true")
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--cpu-infer-threads", type=int, default=None)
    parser.add_argument("--system-profile", action="store_true")
    parser.add_argument("--system-profile-interval-ms", type=int, default=100)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this benchmark")

    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = True
    Config().force_think = False
    if args.cpu_infer_threads is not None:
        Config().cpu_infer = args.cpu_infer_threads
    torch.manual_seed(args.seed)

    sampler_context = (
        SystemSampler(interval_s=args.system_profile_interval_ms / 1000.0)
        if args.system_profile
        else nullcontext()
    )

    with sampler_context as sampler:
        load_start = time.perf_counter()
        tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
        config = AutoConfig.from_pretrained(args.model_path, trust_remote_code=True)
        dtype = getattr(config, "torch_dtype", torch.bfloat16) or torch.bfloat16
        torch.set_default_dtype(dtype)

        with torch.device("meta"):
            model = Qwen3MoeForCausalLM(config)

        optimize_and_load_gguf(model, args.rule_path, args.model_path, config)
        patch_qwen3_attention_compat(model)
        model.eval()

        device_map = model.gguf_loader.tensor_device_map
        input_device = get_device("blk.0.self_attn", device_map)
        if input_device == "cuda":
            input_device = "cuda:0"
        cuda_devices = pick_cuda_devices(device_map, input_device)
        materialize_qwen3_rope(model, config, input_device)
        sync_cuda(cuda_devices)
        load_s = time.perf_counter() - load_start

        messages = [{"role": "user", "content": args.prompt}]
        input_ids = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            return_tensors="pt",
            enable_thinking=False,
        )
        prompt_tokens = int(input_ids.shape[1])
        max_cache_len = prompt_tokens + args.max_new_tokens + 8
        past_key_values = StaticCache(
            config=model.config,
            max_batch_size=1,
            max_cache_len=max_cache_len,
            device=device_map,
            dtype=dtype,
        )

        cache_position = torch.arange(prompt_tokens, device=input_device, dtype=torch.int32)
        inputs_embeds = model.model.embed_tokens(input_ids.to("cpu")).to(input_device)

        def pick_next_token(logits):
            next_token_scores = logits[:, -1, :].float()
            if not args.sample:
                return torch.argmax(next_token_scores, dim=-1)

            next_token_scores = next_token_scores / args.temperature
            if args.top_k > 0:
                topk_values, _ = torch.topk(next_token_scores, args.top_k, dim=-1)
                kth = topk_values[:, -1, None]
                next_token_scores = next_token_scores.masked_fill(next_token_scores < kth, -float("inf"))
            if 0.0 < args.top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(next_token_scores, descending=True, dim=-1)
                sorted_probs = torch.softmax(sorted_logits, dim=-1)
                cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
                sorted_indices_to_remove = cumulative_probs > args.top_p
                sorted_indices_to_remove[:, 1:] = sorted_indices_to_remove[:, :-1].clone()
                sorted_indices_to_remove[:, 0] = False
                indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
                next_token_scores = next_token_scores.masked_fill(indices_to_remove, -float("inf"))
            probs = torch.softmax(next_token_scores, dim=-1)
            return torch.multinomial(probs, num_samples=1).squeeze(1)

        sync_cuda(cuda_devices)
        ttft_start = time.perf_counter()
        logits = model(
            inputs_embeds=inputs_embeds,
            cache_position=cache_position,
            past_key_values=past_key_values,
            return_dict=False,
            use_cache=True,
        )[0].to(input_device)
        next_token = pick_next_token(logits)
        sync_cuda(cuda_devices)
        ttft_s = time.perf_counter() - ttft_start

        generated_ids = [int(next_token.item())]
        cache_position = torch.tensor([prompt_tokens], device=input_device, dtype=torch.int32)
        position_ids = cache_position.unsqueeze(0)
        cur_token = next_token.unsqueeze(0)

        graph_runner = None
        capture_step = 2
        capture_s = None
        decode_times = []
        graph_times = []

        eos_ids = tokenizer.eos_token_id
        if eos_ids is None:
            eos_ids = set()
        elif isinstance(eos_ids, int):
            eos_ids = {eos_ids}
        else:
            eos_ids = set(eos_ids)

        profiler_context = (
            torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
                record_shapes=True,
                profile_memory=True,
                with_stack=False,
            )
            if args.profile
            else nullcontext()
        )

        profile_cpu_top = None
        profile_cuda_top = None
        with profiler_context as prof:
            for step in range(1, args.max_new_tokens):
                sync_cuda(cuda_devices)
                step_start = time.perf_counter()

                if (not args.disable_cuda_graph) and step == capture_step:
                    capture_start = time.perf_counter()
                    graph_runner = CUDAGraphRunner()
                    graph_runner.capture(
                        model,
                        cur_token,
                        position_ids,
                        cache_position,
                        past_key_values,
                        input_device,
                        return_dict=False,
                        use_cache=True,
                    )
                    sync_cuda(cuda_devices)
                    capture_s = time.perf_counter() - capture_start

                if graph_runner is None:
                    inputs_embeds = model.model.embed_tokens(cur_token.to("cpu")).to(input_device)
                    logits = model(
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
                sync_cuda(cuda_devices)
                step_s = time.perf_counter() - step_start

                next_token = pick_next_token(logits)
                token_id = int(next_token.item())
                generated_ids.append(token_id)
                decode_times.append(step_s)
                if graph_runner is not None and step > capture_step:
                    graph_times.append(step_s)

                if token_id in eos_ids:
                    break

                cur_token = next_token.unsqueeze(0)
                cache_position = cache_position + 1
                position_ids = cache_position.unsqueeze(0)

        system_profile = sampler.summary() if args.system_profile else None

        if args.profile:
            if args.profile_output:
                os.makedirs(os.path.dirname(os.path.abspath(args.profile_output)), exist_ok=True)
                prof.export_chrome_trace(args.profile_output)
            profile_cpu_top = prof.key_averages().table(
                sort_by="self_cpu_time_total",
                row_limit=args.profile_row_limit,
            )
            profile_cuda_top = prof.key_averages().table(
                sort_by="self_cuda_time_total",
                row_limit=args.profile_row_limit,
            )
            print("PROFILE_CPU_TOP")
            print(profile_cpu_top)
            print("PROFILE_CUDA_TOP")
            print(profile_cuda_top)

    decoded = tokenizer.decode(generated_ids, skip_special_tokens=True)
    result = {
        "model_path": args.model_path,
        "dtype": str(dtype).replace("torch.", ""),
        "prompt_tokens": prompt_tokens,
        "generated_tokens": len(generated_ids),
        "load_s": load_s,
        "cuda_graph_used": graph_runner is not None,
        "cpu_infer_threads": args.cpu_infer_threads if args.cpu_infer_threads is not None else Config().cpu_infer,
        "do_sample": args.sample,
        "temperature": args.temperature if args.sample else None,
        "top_k": args.top_k if args.sample else None,
        "top_p": args.top_p if args.sample else None,
        "experts_prefill_device": "cpu",
        "experts_generate_device": "cpu",
        "ttft_s": ttft_s,
        "decode_tpot_including_capture_s": sum(decode_times) / len(decode_times)
        if decode_times
        else None,
        "decode_tpot_graph_replay_only_s": sum(graph_times) / len(graph_times)
        if graph_times
        else None,
        "cuda_graph_capture_s": capture_s,
        "decode_times_s": decode_times,
        "decode_time_summary": time_summary(decode_times),
        "graph_replay_time_summary": time_summary(graph_times),
        "system_profile": system_profile,
        "torch_profiler": {
            "chrome_trace": args.profile_output if args.profile and args.profile_output else "",
            "cpu_top": profile_cpu_top or "",
            "cuda_top": profile_cuda_top or "",
        },
        "output_text": decoded,
    }
    print("RESULT_JSON " + json.dumps(result, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
