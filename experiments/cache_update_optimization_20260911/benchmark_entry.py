"""Official benchmark with config/prior capture and optional weight probes.

Run from the worktree to measure. --audit-weights samples 64 BF16 words per
active expert before and after each GPU GEMM; its timings are diagnostic only.
"""
import dataclasses
import json
import os
from pathlib import Path
import runpy
import sys

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
AUDIT = "--audit-weights" in sys.argv
if AUDIT:
    sys.argv.remove("--audit-weights")
KV_CAP = 0
if "--kv-block-cap" in sys.argv:
    cap_index = sys.argv.index("--kv-block-cap")
    KV_CAP = int(sys.argv[cap_index + 1])
    if KV_CAP <= 0:
        raise ValueError('--kv-block-cap must be positive when supplied')
    del sys.argv[cap_index:cap_index + 2]
OUT = Path(sys.argv[sys.argv.index("--output-dir") + 1])
OUT.mkdir(parents=True, exist_ok=True)

import torch
import triton
import triton.language as tl
from benchmarks.eval_tpot import runner

memory_snapshots = {}


def record_runtime_memory(stage):
    # Called outside timed requests. Allocator bytes distinguish live pinned
    # blocks and cached reservations; /proc RSS also contains unrelated maps.
    host_stats = getattr(torch.cuda.memory, 'host_memory_stats', None)
    fields = {'VmRSS', 'VmHWM', 'VmPin', 'VmLck', 'RssAnon', 'RssFile', 'RssShmem'}
    memory_snapshots[stage] = dict(
        pinned_allocator=host_stats() if host_stats is not None else None,
        cuda_allocated_bytes=torch.cuda.memory_allocated(),
        cuda_reserved_bytes=torch.cuda.memory_reserved(),
        process_status={key: value.strip() for line in Path('/proc/self/status').read_text().splitlines()
                        if ':' in line for key, value in [line.split(':', 1)] if key in fields})
    (OUT / 'runtime_memory.json').write_text(json.dumps(memory_snapshots, indent=2)+'\n')

if KV_CAP:
    from nanovllm.engine import model_runner
    original_kv_budget = model_runner._kv_cache_block_budget

    def capped_kv_budget(*args, **kwargs):
        usable, raw, reserved = original_kv_budget(*args, **kwargs)
        # Preserve runtime safety reserves; never increase available capacity.
        return min(usable, KV_CAP), raw, reserved

    model_runner._kv_cache_block_budget = capped_kv_budget


@triton.jit
def probe_weights(weight, lut, sizes, expected, counts,
                  WORDS: tl.constexpr, SAMPLES: tl.constexpr, INDEX: tl.constexpr):
    slot = tl.program_id(0)
    expert = tl.load(lut + slot)
    routes = tl.load(sizes + slot)
    j = tl.arange(0, SAMPLES)
    offset = j.to(tl.int64) * (WORDS - 1) // (SAMPLES - 1)
    active = (expert >= 0) & (routes > 0)
    actual = tl.load(weight + slot * WORDS + offset, mask=active, other=0).to(tl.int16, bitcast=True)
    reference = tl.load(expected + expert * SAMPLES + j, mask=active, other=0).to(tl.int16, bitcast=True)
    wrong = tl.sum(((actual != reference) & active).to(tl.int32), 0)
    tl.atomic_add(counts + INDEX * 2, tl.where(active, SAMPLES, 0).to(tl.int64))
    tl.atomic_add(counts + INDEX * 2 + 1, wrong.to(tl.int64))


registry = {}
references = {}
counters = None
lut_counters = None
if AUDIT:
    from lut_probe import probe_lut_consistency
    from nanovllm.expert.cache import LayerExpertCache
    from nanovllm.models import qwen3_moe
    from nanovllm.layers.fuse_moe import heterogeneous

    original_init = LayerExpertCache.__init__
    original_linear = qwen3_moe.fused_moe_linear

    def cache_init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        for part, weight in (("gate_up", self.gate_up_buffer), ("down", self.down_buffer)):
            registry[weight.data_ptr()] = (self, part, len(registry))

    def checked_linear(x, weight, sizes):
        global counters, lut_counters
        entry = registry.get(weight.data_ptr())
        if entry is None:
            return original_linear(x, weight, sizes)
        cache, part, index = entry
        if counters is None:
            counters = torch.zeros(192, dtype=torch.int64, device=weight.device)
            lut_counters = torch.zeros_like(counters)
        if index not in references:
            assert not torch.cuda.is_current_stream_capturing(), "probe must warm up before capture"
            words = weight[0].numel()
            offsets = torch.arange(64, dtype=torch.int64, device="cpu") * (words - 1) // 63
            rows = []
            for eid in range(cache.num_experts):
                source = cache.cpu_expert_pool[eid][part]
                assert isinstance(source, torch.Tensor) and source.dtype == torch.bfloat16
                rows.append(source.reshape(-1)[offsets].clone())
            references[index] = torch.stack(rows).to(weight.device)
        params = (weight, cache.slot_to_expert_lut, sizes, references[index], counters)
        lut_params = (cache.slot_to_expert_lut, cache.expert_to_slot_lut,
                      cache.cached_expert_mask, lut_counters, cache.num_slots,
                      cache.num_experts, index, triton.next_power_of_2(max(cache.num_slots, cache.num_experts)))
        probe_lut_consistency[(1,)](*lut_params)
        probe_weights[(cache.num_slots,)](*params, weight[0].numel(), 64, index, num_warps=2)
        result = original_linear(x, weight, sizes)
        probe_weights[(cache.num_slots,)](*params, weight[0].numel(), 64, index, num_warps=2)
        probe_lut_consistency[(1,)](*lut_params)
        return result

    LayerExpertCache.__init__ = cache_init
    qwen3_moe.fused_moe_linear = checked_linear
    heterogeneous.fused_moe_linear = checked_linear

create, warmup = runner.create_llm, runner.warmup_llm


def create_recorded(*args, **kwargs):
    llm = create(*args, **kwargs)
    recorded_config = dataclasses.asdict(llm.config)
    if KV_CAP:
        recorded_config['benchmark_kv_block_cap'] = KV_CAP
        if llm.config.num_kvcache_blocks != KV_CAP:
            raise RuntimeError(f'Only {llm.config.num_kvcache_blocks} KV blocks available; comparison requires {KV_CAP}')
    (OUT / "resolved_config.json").write_text(json.dumps(recorded_config, indent=2, default=str) + "\n")
    record_runtime_memory('after_llm_init')
    if AUDIT and counters is not None:
        torch.cuda.synchronize()
        (OUT / "weight_probe_initialization.json").write_text(json.dumps(counters.cpu().tolist()) + "\n")
        with torch.inference_mode():
            counters.zero_()
            lut_counters.zero_()
    return llm


def warmup_recorded(llm, **kwargs):
    warmup(llm, **kwargs)
    record_runtime_memory('after_bucket_warmup')
    engine = llm.spec_engine
    (OUT / "warmup_cost_prior.json").write_text(json.dumps(dict(
        warmup_args=kwargs, verify_ms_by_len=engine._tpot_system_verify_ms_by_len,
        observations_by_len=engine._tpot_system_verify_observation_count_by_len), indent=2) + "\n")


runner.create_llm, runner.warmup_llm = create_recorded, warmup_recorded
completed = False
try:
    runpy.run_path(str(ROOT / "scripts/bench_eval_workload_tpot.py"), run_name="__main__")
    completed = True
finally:
    if completed:
        record_runtime_memory('after_workload')
    if AUDIT and counters is not None:
        torch.cuda.synchronize()
        values = counters.cpu().tolist()
        lut_values = lut_counters.cpu().tolist()
        report = dict(sampled_words=sum(values[::2]), mismatched_words=sum(values[1::2]),
                      checked_lut_entries=sum(lut_values[::2]), inconsistent_lut_entries=sum(lut_values[1::2]),
                      lut_per_layer_part=lut_values,
                      per_layer_part=values, includes_verify_bucket_warmup=True,
                      environment={k: v for k, v in os.environ.items() if k.startswith("NANOVLLM_")})
        (OUT / "weight_probe.json").write_text(json.dumps(report, indent=2) + "\n")
        print("weight_probe:", report["sampled_words"], report["mismatched_words"], flush=True)
        print("lut_probe:", report["checked_lut_entries"], report["inconsistent_lut_entries"], flush=True)
        if completed:
            assert report["sampled_words"] > 0 and report["mismatched_words"] == 0, "weight/LUT mismatch"
            assert report["checked_lut_entries"] > 0 and report["inconsistent_lut_entries"] == 0, "bidirectional LUT mismatch"
