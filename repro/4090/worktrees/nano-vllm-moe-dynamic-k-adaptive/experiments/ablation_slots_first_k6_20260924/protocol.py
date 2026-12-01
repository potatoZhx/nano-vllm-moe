"""Slots-before-updater K6 protocol, MT10 fixed length then MT80 honoring EOS."""
from collections import Counter
import dataclasses
import math
from pathlib import Path
from types import SimpleNamespace

from experiments.ablation_k56_mt10_20260924 import protocol as legacy

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MODELS = ("deepseek", "qwen")
PHASES = ("smoke", "mt80")
PYTHON = legacy.PYTHON
RUNGS = ("A0_offload_eager", "A1_static_cache", "A2_draft_eager", "A3_cuda_graph",
         "A4_rerouting", "A5_profiled_slots", "A6_updater", "A7_dynamic_k")
LABELS = ("Offload\neager", "+ Static\ncache", "+ Draft\neager", "+ CUDA\nGraph",
          "+ Rerouting", "+ Profiled\nslots", "+ Updater", "+ Dynamic K")
FEATURES = {r: dict(cache=i >= 1, draft=i >= 2, graph=i >= 3, reroute=i >= 4,
                   profiled=i >= 5, updater=i >= 6, dynamic=i == 7)
            for i, r in enumerate(RUNGS)}


def build(model, phase):
    assert model in MODELS and phase in PHASES
    base, runtime = legacy.build(model, 6)
    c = SimpleNamespace(**vars(base))
    c.HERE, c.PHASE, c.MODEL_KEY = HERE, phase, model
    c.RUNGS, c.LABELS, c.FEATURES = RUNGS, LABELS, FEATURES
    c.INDICES = tuple(range(0, 40, 4)) if phase == "smoke" else tuple(range(80))
    c.SAMPLES, c.IGNORE_EOS, c.FIXED_K = len(c.INDICES), phase == "smoke", 6

    def overrides(rung):
        i = RUNGS.index(rung)
        # New A5 starts from old A4 (rerouting, all updater machinery off).
        # New A6/A7 match the existing profiled full updater configurations.
        original = base.RUNGS[4 if i == 5 else i]
        values = base.overrides(original)
        values.update(dist_port=base.overrides(base.RUNGS[0])["dist_port"]+i,
                      heterogeneous_slot_allocation="profile_weighted" if FEATURES[rung]["profiled"] else "uniform",
                      heterogeneous_slot_profile_csv=str(c.PROFILE) if FEATURES[rung]["profiled"] else "")
        return values

    def resolve(rung):
        from nanovllm.config import Config
        from nanovllm.config.file_config import HardwareInfo, resolve_config
        changes = overrides(rung)
        cpu = changes.pop("cpu_expert_execution_enabled")
        values, _, hf = resolve_config(str(c.MODEL), "auto", changes,
            hardware=HardwareInfo(("NVIDIA GeForce RTX 4090",), (24.0,)))
        return Config(model=str(c.MODEL), hf_config=hf, cpu_expert_execution_enabled=cpu, **values)

    def slots(rung):
        f = FEATURES[rung]
        return base.expected_slots(base.RUNGS[6 if f["profiled"] else 1 if f["cache"] else 0])

    def hashes():
        result = base.source_hashes()
        extra = {*HERE.glob("*.py"), HERE / "README.md",
                 ROOT / "tests/test_ablation_slots_first.py", ROOT / "tests/test_spec_engine_eos.py"}
        result.update({str(path): c.sha(path) for path in sorted(extra)})
        return result

    def verify_frozen(plan):
        assert plan["model_key"] == model and plan["phase"] == phase
        assert plan["source_hashes"] == hashes(), "Frozen source/config/input changed"
        for path, stat in plan["model_files"].items():
            info = Path(path).stat()
            assert [info.st_size, info.st_mtime_ns] == stat, f"Checkpoint changed: {path}"

    c.overrides, c.resolve, c.expected_slots = overrides, resolve, slots
    c.source_hashes, c.verify_frozen = hashes, verify_frozen
    c.assert_paths = assert_paths
    c.summarize = summarize
    return c, runtime


def config_dict(cfg):
    return {k: v for k, v in dataclasses.asdict(cfg).items() if k != "hf_config"}


def validate_result(row, *, ignore_eos, eos, max_tokens=512, normalize=False):
    tokens = row["generated_token_ids"]
    n = row["generated_output_tokens"]
    assert 1 <= n == len(tokens) <= max_tokens
    assert not row["output_validation_error"]
    assert row["ignore_eos"] is ignore_eos and row["max_tokens_limit"] == max_tokens
    assert row["decode_token_intervals"] == n-1
    if ignore_eos:
        assert n == max_tokens and row["stopped_by"] == "max_output_tokens"
    else:
        if eos in tokens:
            assert tokens.index(eos) == n-1, "Output continued after an accepted EOS"
            assert row["stopped_by"] == "eos"
        else:
            assert n == max_tokens and row["stopped_by"] == "max_output_tokens", "Unexplained short output"
    assert math.isfinite(row["decode_sec"]) and row["decode_sec"] >= 0
    if n > 1:
        assert row["decode_sec"] > 0
        assert math.isclose(row["tpot_ms"], 1000*row["decode_sec"]/(n-1), rel_tol=1e-10)
    else:
        assert row["decode_sec"] == 0 and row["decode_steps"] == 0
        if normalize:
            row["tpot_ms"] = row["decode_tok_s"] = None
        else:
            assert row["tpot_ms"] is None, "No-decode TPOT must be N/A, not zero"
    if normalize:
        row["tpot_defined"] = n > 1
    else:
        assert row["tpot_defined"] == (n > 1)


def trace_counts(traces, rung, row, c):
    hist, drafted, verified, committed, bonuses, emitted = Counter(), 0, 0, 0, 0, 0
    n = row["generated_output_tokens"]
    if not FEATURES[rung]["draft"]:
        assert not traces
    else:
        assert bool(traces) == (n > 1)
        for j, trace in enumerate(traces):
            assert len(trace["sequences"]) == 1
            seq = trace["sequences"][0]
            before = 1+emitted
            assert seq["completion_before"] == before and seq["max_tokens"] == 512
            assert seq["remaining_before"] == 512-before
            remaining = max(0, 512-before-1)
            k, a = int(seq["drafted_tokens"]), int(seq["accepted_draft_tokens"])
            if FEATURES[rung]["dynamic"]:
                assert min(c.DYNAMIC_MIN, remaining) <= k <= min(c.DYNAMIC_MAX, remaining)
            else:
                assert k == min(6, remaining)
            keep, bonus = int(seq["committed_draft_tokens"]), int(seq["emitted_bonus_tokens"])
            assert 0 <= keep <= a <= k and bonus in (0, 1)
            assert seq["emitted_tokens"] == keep+bonus > 0
            after = before+keep+bonus
            assert after <= n
            assert seq["eos_terminated"] == (not c.IGNORE_EOS and after == n and row["stopped_by"] == "eos")
            if seq["eos_terminated"]:
                assert not c.IGNORE_EOS and j == len(traces)-1
                assert after == n and row["stopped_by"] == "eos"
            else:
                assert keep == a and bonus == 1
            if bonus:
                assert row["generated_token_ids"][after-1] == seq["next_token"]
            else:
                assert keep > 0 and seq["eos_terminated"]
            hist[str(k)] += 1
            drafted += k
            verified += a
            committed += keep
            bonuses += bonus
            emitted += keep+bonus
        assert emitted == n-1
    return dict(chosen_k=dict(hist), drafted=drafted, accepted=committed,
                accepted_verified=verified, bonus_tokens=bonuses,
                emitted_decode_tokens=emitted, rounds=len(traces))


def assert_paths(evidence, rung, *, decode_intervals=None):
    f = FEATURES[rung]
    graphs = sum(evidence.get(k, 0) for k in
        ("_replay_standard_graph", "_replay_draft_graph", "_run_verify_with_kt_hybrid_graph",
         "_run_verify_with_kt_hybrid_segment_graph"))
    if decode_intervals == 0:
        assert graphs == 0 and not evidence.get("run_draft", 0) and not evidence.get("run_verify", 0)
        assert not evidence.get("matched_decode_eager", 0) and not evidence.get("matched_verify_eager", 0)
        return
    if not f["graph"]:
        assert graphs == 0, evidence
        key = "matched_verify_eager" if f["draft"] else "matched_decode_eager"
        assert evidence.get(key, 0) > 0, evidence
    else:
        assert evidence.get("_replay_draft_graph", 0) > 0, evidence
        assert evidence.get("_run_verify_with_kt_hybrid_graph", 0)+evidence.get("_run_verify_with_kt_hybrid_segment_graph", 0) > 0, evidence
    if not f["draft"]:
        assert not evidence.get("run_draft", 0) and not evidence.get("run_verify", 0)
        if decode_intervals is not None:
            assert evidence["matched_decode_eager"] == decode_intervals
    elif not f["graph"]:
        assert evidence.get("matched_verify_eager", 0) == evidence.get("run_verify", 0)


def summarize(rows):
    from benchmarks.eval_tpot.metrics import percentile
    hist = Counter()
    for row in rows:
        hist.update(row["chosen_k"])
    counts = {key: sum(r[key] for r in rows) for key in
              ("drafted", "accepted", "accepted_verified", "bonus_tokens", "emitted_decode_tokens", "rounds")}
    seconds = sum(r["decode_sec"] for r in rows)
    intervals = sum(r["decode_token_intervals"] for r in rows)
    valid = [r["tpot_ms"] for r in rows if r["decode_token_intervals"] > 0]
    lengths = [r["generated_output_tokens"] for r in rows]
    return dict(samples=len(rows), tpot_ms=1000*seconds/intervals if intervals else None,
        decode_seconds=seconds, decode_token_intervals=intervals, output_tokens=sum(lengths),
        output_tokens_mean=sum(lengths)/len(lengths), output_tokens_min=min(lengths), output_tokens_max=max(lengths),
        valid_tpot_requests=len(valid), zero_decode_requests=len(rows)-len(valid),
        eos_stops=sum(r["stopped_by"] == "eos" for r in rows),
        max_output_stops=sum(r["stopped_by"] == "max_output_tokens" for r in rows),
        p50_ms=percentile(valid, 50) if valid else None, p90_ms=percentile(valid, 90) if valid else None,
        **counts, chosen_k=dict(hist), mean_k=counts["drafted"]/counts["rounds"] if counts["rounds"] else None,
        mal=counts["accepted"]/counts["rounds"] if counts["rounds"] else None,
        acceptance_rate=counts["accepted"]/counts["drafted"] if counts["drafted"] else None,
        verified_acceptance_rate=counts["accepted_verified"]/counts["drafted"] if counts["drafted"] else None)
