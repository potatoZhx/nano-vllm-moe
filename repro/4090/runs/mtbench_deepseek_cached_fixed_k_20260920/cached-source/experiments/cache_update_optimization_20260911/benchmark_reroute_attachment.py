"""CPU-only diagnostic for the single-token C-statistics attachment path.

Does not change production code or claim end-to-end performance. Invoke with
CUDA_VISIBLE_DEVICES='' taskset -c 0 using the benchmark Python environment.
"""
import argparse
import hashlib
import inspect
import json
from pathlib import Path
import statistics
import sys
import time
from types import SimpleNamespace
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import torch
from nanovllm.expert.runtime_meta import ModelRuntimeMetaRecorder


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    host={'draft_reroute_stats':torch.arange(96,dtype=torch.float32).reshape(48,1,2)/96}
    out={i:SimpleNamespace(token_count=1) for i in range(48)}
    def direct_single_token():
        values=host['draft_reroute_stats'].numpy()
        for i,meta in out.items():
            meta.draft_reroute_deviation=float(values[i,0,0])
            meta.draft_route_confidence=float(values[i,0,1])
    old=lambda:ModelRuntimeMetaRecorder._attach_reroute_confidence(out,host)
    old()
    expected=[(m.draft_reroute_deviation,m.draft_route_confidence) for m in out.values()]
    direct_single_token()
    assert expected==[(m.draft_reroute_deviation,m.draft_route_confidence) for m in out.values()]
    result={}
    for label,fn in [('existing_two_means_per_layer',old),('diagnostic_direct_read_token_count_one',direct_single_token)]:
        times=[]
        for _ in range(7):
            start=time.perf_counter()
            for _ in range(500):fn()
            times.append((time.perf_counter()-start)*1e6/500)
        result[label]=dict(microseconds_per_48_layers=times,median_us=statistics.median(times))
    args.output.write_text(json.dumps(dict(diagnostic_only=True,shape=[48,1,2],
        iterations_per_repeat=500,repeats=7,results=result,equality_checked=True,
        method_sha256=hashlib.sha256(inspect.getsource(ModelRuntimeMetaRecorder._attach_reroute_confidence).encode()).hexdigest(),
        limitation='Synthetic single-token attachment only; no GIL contention, full collect or end-to-end TPOT measured. Multi-token inputs still need a reduction.'),indent=2)+'\n')


if __name__=='__main__':
    main()
