"""Frozen A5-minus-rerouting protocol, shared by the isolated experiment tools."""
from __future__ import annotations

from collections import Counter
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
REFERENCE = REPO / "results/ablation_v2_mt40_20260921"
MODEL = Path("/data1/models/DeepSeek-V2-Lite")
PYTHON = "/home/linke/miniconda3/envs/nano_moe_refactor/bin/python"
PLOT_PYTHON = "/home/linke/miniconda3/envs/ktransformers/bin/python"
MMLU = Path("/home/linke/benchmark_outputs/deepseek_dynamic_k_direct_default_20260915_full/inputs/mmlu_pro_validation.jsonl")
MT = Path("/data1/datasets/mt_bench/question.jsonl")
HE = Path("/data1/datasets/humaneval/HumanEval.jsonl.gz")
LONG = Path("/home/linke/deepseek_budget_length_20260919/metadata/length_requests.json")
BUDGETS = (12, 15, 18, 21, 24)
KS = (1, 2, 3, 4, 6, 8)
LENGTHS = (1024, 2048, 4096, 8192)
GIB = 2**30
GUARD = 256 * 2**20
EXPERT_BYTES = 17301504
KERNEL_ENV = {f"NANOVLLM_DEEPSEEK_{name}": "1" for name in ("FUSED_QKV", "ROUTE_PLAN", "ROUTE_GEMM")}
FIXED_OVERRIDES = dict(draft_stop_policy="none", draft_tpot_stop_rule="first_increase",
                       acceptance_predictor_enabled=False, draft_tpot_model_free_route_cost_mode="shadow")
RESUME_SOURCE_NAMES = ("common.py", "run.py", "worker.py", "report.py")


def read(path):
    with Path(path).open() as stream:
        return json.load(stream)


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    def serial(x):
        if hasattr(x, "to_dict"):
            return x.to_dict()
        if isinstance(x, Path):
            return str(x)
        if type(x).__module__ == "torch" and type(x).__name__ in {"dtype", "device"}:
            return str(x)
        raise TypeError(f"Cannot serialize {type(x)}")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=serial) + "\n")
    temporary.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def stamp():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def reference_helpers():
    return load_module("rebench_reference_common", REPO / "experiments/ablation_v2_mt40_20260921/common.py")


def environment():
    env = dict(os.environ)
    for key in list(env):
        if key.startswith("NANOVLLM_") or key == "LD_PRELOAD":
            del env[key]
    env.update(KERNEL_ENV, CUDA_VISIBLE_DEVICES="1", PYTHONPATH=str(REPO),
               PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               TOKENIZERS_PARALLELISM="false", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    return env


def expected_slots(profile, total):
    from nanovllm.expert.slot_allocation import allocate_slots_per_layer, compute_layer_demand_from_csv
    assert total % 26 == 0 and 26 <= total <= 1092
    demand = compute_layer_demand_from_csv(str(profile))
    assert len(demand) == 26 and bool((demand > 0).all())
    slots = allocate_slots_per_layer(demand, total, 64, 4, 2.0)
    assert sum(slots) == total and all(1 <= x <= 64 for x in slots)
    return {str(i + 1): x for i, x in enumerate(slots)}


def requested_config(plan, job):
    from nanovllm.config.file_config import DERIVED_FIELDS
    values = {k: v for k, v in plan["base_config"].items() if k not in DERIVED_FIELDS}
    values.update(draft_reroute_policy="drop_miss", draft_reroute_artifact="",
                  heterogeneous_slots_per_layer=job["slots"] // 26,
                  heterogeneous_slot_profile_csv=plan["profile_path"],
                  max_model_len=8704 if job["dataset"] == "longbench_write" else 4096,
                  dist_port=39861, cpu_expert_execution_enabled=True)
    if job["k"]:
        values.update(FIXED_OVERRIDES, max_draft_tokens=job["k"])
        values["verify_cuda_graph_bucket_steps"] = sorted(set(values["verify_cuda_graph_bucket_steps"]) | {job["k"] + 1})
        values["kt_capture_bs"] = sorted(set(values["kt_capture_bs"]) | set(values["verify_cuda_graph_bucket_steps"]))
    return values


def job_definition(label, dataset, count, output_tokens=512, slots=1092, k=0,
                   budget=24, phase="formal", request_indices=None):
    return dict(label=label, dataset=dataset, count=count, output_tokens=output_tokens,
                slots=slots, k=k, budget=budget, phase=phase, request_indices=request_indices,
                kv_blocks=34 if dataset == "longbench_write" else 25)


def formal_matrix(capacities=None, long_slots=1092):
    capacities = capacities or {b: 1092 for b in BUDGETS}
    jobs = [job_definition(f"three/{ds}", ds, n) for ds, n in
            (("mmlu_pro", 70), ("mt_bench", 80), ("humaneval", 164))]
    jobs += [job_definition(f"hbm/B{b}", "mt_bench", 80, slots=capacities[b], budget=b) for b in BUDGETS]
    jobs += [job_definition(f"length/L{n}", "longbench_write", 4, n, long_slots) for n in LENGTHS]
    jobs += [job_definition(f"fixed/B{b}/K{k}", "mt_bench", 40, slots=capacities[b], k=k, budget=b)
             for b in BUDGETS for k in KS]
    return jobs


def selected_prompts(plan, job):
    prompts = plan["prompts"][job["dataset"]]
    if job["request_indices"] is not None:
        return [prompts[i] for i in job["request_indices"]]
    return prompts[:job["count"]]


def load_plan(output):
    """Keep the original freeze immutable; allow only an explicit runner revision."""
    output = Path(output)
    original = read(output / "plan.json")
    resume_path = output / "plan.resume.json"
    if not resume_path.exists():
        return original
    resumed = read(resume_path)
    provenance = resumed["resume_provenance"]
    assert provenance["original_plan_sha256"] == sha(output / "plan.json"), "Original plan changed"
    assert provenance["scope"] == "orchestration_only"
    changes = provenance["changed_sources"]
    allowed = {str(HERE / name) for name in RESUME_SOURCE_NAMES}
    assert changes and set(changes) <= allowed, "Resume cannot amend inference code or inputs"
    expected = dict(original, source_hashes=dict(original["source_hashes"]))
    for name, change in changes.items():
        assert change["before"] == original["source_hashes"][name]
        expected["source_hashes"][name] = change["after"]
    expected["resume_provenance"] = provenance
    assert resumed == expected, "Resume changed the frozen experimental protocol"
    for name, digest in provenance["artifact_hashes"].items():
        assert sha(name) == digest, f"Resume evidence changed: {name}"
    return resumed


def verify_frozen(plan):
    for name, digest in plan["source_hashes"].items():
        assert sha(name) == digest, f"Frozen source/input changed: {name}"
    for name, expected in plan["model_stats"].items():
        st = Path(name).stat()
        assert [st.st_size, st.st_mtime_ns] == expected, f"Model file changed: {name}"


def percentile(values, q):
    vals = sorted(values)
    position = (len(vals) - 1) * q / 100
    lo = int(position)
    return vals[lo] + (vals[min(lo + 1, len(vals) - 1)] - vals[lo]) * (position - lo)


def summarize(rows):
    assert rows
    seconds = sum(x["decode_sec"] for x in rows)
    intervals = sum(x["decode_token_intervals"] for x in rows)
    drafted, accepted, rounds = (sum(x[key] for x in rows) for key in ("drafted", "accepted", "rounds"))
    hist = Counter()
    for row in rows:
        hist.update(row["chosen_k"])
    return dict(samples=len(rows), tpot_ms=1000 * seconds / intervals,
                request_mean_tpot_ms=statistics.mean(r["tpot_ms"] for r in rows),
                decode_seconds=seconds, decode_token_intervals=intervals,
                output_tokens=sum(r["generated_output_tokens"] for r in rows),
                p50_ms=percentile([r["tpot_ms"] for r in rows], 50),
                p90_ms=percentile([r["tpot_ms"] for r in rows], 90),
                drafted=drafted, accepted=accepted, rounds=rounds,
                mean_k=drafted / rounds, mal=accepted / rounds,
                acceptance_rate=accepted / drafted if drafted else 0, chosen_k=dict(hist))


def trace_counts(traces, fixed_k, output_tokens):
    hist, drafted, accepted = Counter(), 0, 0
    for step in traces:
        assert len(step["sequences"]) == 1
        seq = step["sequences"][0]
        k, a, remaining = (int(seq[x]) for x in ("drafted_tokens", "accepted_draft_tokens", "remaining_before"))
        assert 0 <= a <= k <= (fixed_k or 6)
        if fixed_k:
            assert k == min(fixed_k, max(0, remaining - 1)), (k, remaining, fixed_k)
        else:
            assert k >= min(3, max(0, remaining - 1)), (k, remaining)
        hist[str(k)] += 1
        drafted += k
        accepted += a
    assert accepted + len(traces) + 1 == output_tokens
    return dict(chosen_k=dict(hist), drafted=drafted, accepted=accepted, rounds=len(traces))


def quality_flags(ids, text, eos):
    lines = [line.strip() for line in text.splitlines() if len(line.strip()) >= 20]
    repeated = max(Counter(lines).values(), default=0)
    first = next((i for i, token in enumerate(ids) if token == eos), None)
    return dict(replacement_character="\ufffd" in text, max_repeated_long_line=repeated,
                first_eos_index=first, post_eos_tokens=0 if first is None else len(ids) - first - 1,
                warning="\ufffd" in text or repeated >= 3, quality_judged=False)
