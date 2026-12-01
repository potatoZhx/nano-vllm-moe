"""Frozen-source measurement of exposed management time and stream waits."""
from __future__ import annotations

import argparse
from collections import Counter
import dataclasses
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[2]
from trace_runtime import Recorder, install, validate_probe


def load_module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def save(path,value):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(value,indent=2,default=str)+"\n")
    tmp.replace(path)


def hashes(snapshot):
    provenance=json.loads((snapshot/"snapshot_provenance.json").read_text())
    out={}
    for relative,expected in provenance["verified_sources"].items():
        actual=hashlib.sha256((snapshot/relative).read_bytes()).hexdigest()
        assert actual==expected,relative
        out[relative]=actual
    return out


def worker(args):
    sys.path.insert(0,str(args.snapshot))
    os.chdir(args.snapshot)
    import torch
    from nanovllm import LLM
    from nanovllm.engine import model_runner
    from benchmarks.eval_tpot.metrics import run_prompt_generate
    from benchmarks.eval_tpot.runtime import reset_runtime_seed
    helper=load_module("frozen_ablation",args.snapshot/"experiments/ablation_qwen_mt40_20260918/run.py")
    old_instrument=load_module("frozen_timer",args.snapshot/"experiments/overhead_direct_active_20260919/instrument.py")
    source_hashes=hashes(args.snapshot)
    plan=json.loads((ROOT/"results/qwen_ablation_mt40_20260918/plan.json").read_text())
    prompts=plan["prompts"][:args.samples]
    args.output.mkdir(parents=True,exist_ok=False)
    save(args.output/"protocol.json",dict(samples=args.samples,output_tokens=args.output_tokens,
        mode=args.mode,snapshot=str(args.snapshot),source_hashes=source_hashes,
        prompts=prompts,seed=args.seed,gpu=os.environ.get("CUDA_VISIBLE_DEVICES"),
        cpus=sorted(os.sched_getaffinity(0)),
        scripts={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob("*.py")}))
    save(args.output/"status.json",dict(state="loading",pid=os.getpid()))
    old_budget=model_runner._kv_cache_block_budget
    def budget(*a,**kw):
        usable,raw,reserved=old_budget(*a,**kw)
        assert usable>=25,usable
        return 25,raw,reserved
    model_runner._kv_cache_block_budget=budget
    llm=None
    try:
        reset_runtime_seed(args.seed)
        overrides=helper.overrides("A5_dynamic_k",args)
        overrides["dist_port"]=38960
        llm=LLM(helper.MODEL,config="auto",**overrides)
        assert llm.config.predictive_segment_direct_active_mode=="all"
        assert not llm.config.engine_profile_cuda_sync
        save(args.output/"resolved_config.json",dataclasses.asdict(llm.config))
        save(args.output/"calibration.json",llm.cost_calibration)
        save(args.output/"warmup_graph_evidence.json",helper.warmup_and_check(llm,"A5_dynamic_k"))
        recorder=Recorder(torch,enabled=args.mode!="control",nvtx=args.mode=="nsys")
        if recorder.enabled:
            save(args.output/"probe_validation.json",validate_probe(recorder))
            manifest,source=install(llm,recorder,old_instrument)
            save(args.output/"instrumentation.json",manifest)
            (args.output/"instrumented_policy.py").write_text(source+"\n")
        if args.mode=="nsys":
            llm.model_runner._nvtx_ranges_enabled=True
            torch.cuda.cudart().cudaProfilerStart()
        rows=[]
        for i,prompt in enumerate(prompts):
            # Common boundary drain in all modes; never inside a timed decode.
            torch.cuda.synchronize()
            reset_runtime_seed(args.seed+i)
            recorder.reset(i)
            before=llm.model_runner.prefetch_runtime.get_profile()
            trace_start=len(llm.spec_engine._step_traces)
            if args.mode=="nsys":torch.cuda.nvtx.range_push(f"overhead_request:{i}")
            row=run_prompt_generate(llm,prompt["tokens"],temperature=0,max_tokens=args.output_tokens,
                ignore_eos=True,eos_token_id=llm.config.eos,max_model_len=4096)
            if args.mode=="nsys":torch.cuda.nvtx.range_pop()
            after=llm.model_runner.prefetch_runtime.get_profile()
            traces=llm.spec_engine._step_traces[trace_start:]
            torch.cuda.synchronize()
            entries=recorder.export()
            assert not row["output_validation_error"] and row["generated_output_tokens"]==args.output_tokens
            ks=Counter(int(t["sequences"][0]["drafted_tokens"]) for t in traces)
            drafted=sum(k*v for k,v in ks.items())
            accepted=sum(int(t["sequences"][0]["accepted_draft_tokens"]) for t in traces)
            assert accepted+len(traces)+1==args.output_tokens
            if recorder.enabled:
                counts=Counter(e["name"] for e in entries)
                assert counts["decision"]==drafted,(counts,drafted)
                assert counts["acceptance_readback"]==drafted
                assert counts["round_setup"]==len(traces)
                assert counts["acceptance_gpu"]==drafted,(counts,drafted)
                assert counts["entropy_gpu"]==drafted,(counts,drafted)
                assert counts["estimator_input"]==drafted,(counts,drafted)
            row.update(sample_index=i,sample_id=prompt["id"],rounds=len(traces),drafted=drafted,
                accepted=accepted,chosen_k=dict(ks),prefetch_before=before,prefetch_after=after)
            save(args.output/f"request_{i:03d}.json",row)
            save(args.output/f"intervals_{i:03d}.json",entries)
            save(args.output/f"trace_{i:03d}.json",traces)
            rows.append(row)
            save(args.output/"status.json",dict(state="running",completed=i+1,total=args.samples,pid=os.getpid()))
            print(f"{args.mode} {i+1}/{args.samples}: {row['tpot_ms']:.3f} ms/token; {len(traces)} rounds; {len(entries)} intervals; {recorder.pool_cursor} events",flush=True)
        if args.mode=="nsys":torch.cuda.cudart().cudaProfilerStop()
        assert hashes(args.snapshot)==source_hashes
        save(args.output/"summary.json",dict(samples=len(rows),mode=args.mode,
            decode_seconds=sum(r["decode_sec"] for r in rows),
            intervals=sum(r["decode_token_intervals"] for r in rows),
            rounds=sum(r["rounds"] for r in rows),drafted=sum(r["drafted"] for r in rows),
            source_hashes_unchanged=True))
        save(args.output/"status.json",dict(state="complete",completed=len(rows)))
    except BaseException:
        save(args.output/"status.json",dict(state="failed",error=traceback.format_exc()))
        raise
    finally:
        if llm is not None:llm.exit()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--snapshot",type=Path,default=ROOT/"results/overhead_direct_active_20260919_source_snapshot")
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--mode",choices=["control","events","nsys"],default="events")
    p.add_argument("--samples",type=int,default=4)
    p.add_argument("--output-tokens",type=int,default=512)
    p.add_argument("--seed",type=int,default=42)
    args=p.parse_args()
    args.output=args.output.resolve()
    args.snapshot=args.snapshot.resolve()
    worker(args)


if __name__=="__main__":main()
