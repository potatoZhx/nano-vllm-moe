"""CPU publication microbenchmark: clone all candidates vs reuse unchanged values."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import random
import statistics
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/"tests")]
from nanovllm.expert.prefetcher.candidate_snapshot import build_candidate_segments
from test_predictive_prefetch import _build_runtime, _config, _make_cache, _meta, _weights


def metadata(ids_by_layer, step):
    out = {}
    for layer, ids in ids_by_layer.items():
        out.update(_meta(layer, ids, step, mode="verify"))
        m = out[layer]
        m.aggregated_expert_ids = torch.tensor(sorted(ids))
        m.aggregated_score_sum = torch.ones(len(ids))
        m.aggregated_activation_count = torch.ones(len(ids), dtype=torch.int64)
        m.selected_experts = m.routing_weights = None
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rng = random.Random(71)
    results = []
    for changed in (8, 32, 64):
        pair = []
        for reuse, incremental in ((False, False), (True, False), (True, True)):
            pool = {layer: {e: _weights() for e in range(128)} for layer in range(12)}
            caches = {layer: _make_cache(num_experts=128, slots=40, cpu_pool=weights)
                      for layer, weights in pool.items()}
            for c in caches.values():
                for slot in range(40):
                    c.put_to_slot(slot, slot, _weights()["gate_up"], _weights()["down"])
            rt = _build_runtime(caches, pool, _config(predictive_next_segment=True,
                predictive_reroute_confidence=True, predictive_candidate_streaming=True,
                predictive_rank_cache_lazy=True, predictive_metadata_early_publish=True,
                predictive_candidate_snapshots=True, predictive_snapshot_reuse_unchanged=reuse,
                predictive_snapshot_incremental_order=incremental,
                draft_prefetch_segment_size=12))
            m = metadata({layer:list(range(128)) for layer in range(12)},1)
            rt.observe_verify(m,1)
            rt.install_candidate_snapshot(build_candidate_segments(rt.capture_candidate_snapshot(m,mode="verify",step_id=1),rt.config))
            pair.append(rt)
        m = metadata({layer:rng.sample(range(128),changed) for layer in range(12)},2)
        names = ["clone_all", "reuse", "incremental"]
        timings = {name:[] for name in names}
        counts = {name:dict(reused=0,cloned=0) for name in timings}
        for repeat in range(6):
            for index in ([0,1,2] if repeat%2==0 else [2,1,0]):
                rt=pair[index];name=names[index];duration=0
                for offset in range(args.iterations):
                    step=2+repeat*args.iterations+offset
                    rt.observe_verify(m,step)
                    start=time.perf_counter()
                    captured=rt.capture_candidate_snapshot(m,mode="verify",step_id=step)
                    prepared=build_candidate_segments(captured,rt.config)
                    rt.install_candidate_snapshot(prepared)
                    duration+=time.perf_counter()-start
                    counts[name]["reused"]+=prepared[1].snapshot_reused_candidates
                    counts[name]["cloned"]+=prepared[1].snapshot_cloned_candidates
                timings[name].append(duration*1e6/args.iterations)
            snapshots=[{k:asdict(v) for k,v in rt._published_candidate_indexes["verify"].entries_by_segment[0].items()} for rt in pair]
            assert snapshots[0]==snapshots[1]==snapshots[2]
            ordered = [[asdict(e) for e in rt._published_candidate_indexes["verify"]._ranked_cache_by_segment[0]] for rt in pair]
            assert ordered[0] == ordered[1] == ordered[2]
        medians={k:statistics.median(v) for k,v in timings.items()}
        results.append(dict(changed_experts_per_layer=changed,timings_us=timings,median_us=medians,
                            speedup=medians["clone_all"]/medians["reuse"],
                            incremental_speedup=medians["clone_all"]/medians["incremental"],counts=counts))
    out=dict(iterations=args.iterations,layers=12,experts_per_layer=128,resident_slots=40,results=results,
             source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                            for p in [ROOT/"nanovllm/expert/prefetcher/predictive.py",ROOT/"nanovllm/expert/prefetcher/candidate_snapshot.py"]},
             caution="Measures capture/build/install only; excludes metadata collect/observation and model execution. No TPOT conclusion.")
    args.output.write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps(out,indent=2))


if __name__ == "__main__":
    main()
