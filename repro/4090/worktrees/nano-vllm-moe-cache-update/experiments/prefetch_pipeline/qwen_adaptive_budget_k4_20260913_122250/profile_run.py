"""One independent fixed-K=4 request, native CPU timing plus cyclic batch attribution."""
import argparse
import json
import os
from pathlib import Path
from common import create_llm,request,check_steps
from instrument import NativeTrace,annotate_graphs


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=['off','on'],required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();args.output=args.output.resolve();args.output.mkdir(parents=True,exist_ok=True)
    for name in ('NANOVLLM_VERIFY_OP_EVENT_TIMING','NANOVLLM_DRAFT_OP_EVENT_TIMING','NANOVLLM_LATENCY_BREAKDOWN'):
        assert os.getenv(name,'0').lower() in ('0','','false')
    os.environ['NANOVLLM_NVTX_RANGES']='1'
    import torch
    from prefetch_audit import PrefetchAudit
    trace=NativeTrace();trace.install()
    llm,tokens,result=create_llm(args.mode);runner=llm.model_runner
    result.update(abi=trace.abi,segment_boundaries=annotate_graphs(runner),rounds=[],requests=[])
    audit=PrefetchAudit(runner)
    step,draft,verify=llm.step,runner.run_draft,runner.run_verify
    step_index,round_index,draft_count=0,-1,0
    capturing=False
    def draft_wrapper(*a,**kw):
        nonlocal draft_count
        draft_count+=1;audit.context=dict(round=round_index,draft=draft_count,phase='draft')
        with torch.cuda.nvtx.range(f'phase:draft:R{round_index}:D{draft_count}'):
            return draft(*a,**kw)
    def verify_wrapper(seqs,lengths,*a,**kw):
        audit.context=dict(round=round_index,draft=0,phase='verify')
        n=sum(lengths);remaining=seqs[0].max_tokens-(len(seqs[0].token_ids)-len(tokens)-draft_count)
        assert draft_count==min(4,max(0,remaining-1)) and n==draft_count+1
        result['rounds'].append(dict(round=round_index,draft_count=draft_count,verify_tokens=n,
            bucket=runner._select_verify_bucket(n),context_token_ids=list(seqs[0].token_ids),tail=draft_count<4))
        with torch.cuda.nvtx.range(f'phase:verify:R{round_index}:B{runner._select_verify_bucket(n)}'):
            return verify(seqs,lengths,*a,**kw)
    def step_wrapper():
        nonlocal step_index,round_index,draft_count,capturing
        if step_index==0:value=step()
        else:
            if not capturing:
                torch.cuda.synchronize();torch.cuda.cudart().cudaProfilerStart()
                trace.enable(True);audit.enabled=True;capturing=True
            round_index+=1;draft_count=0
            with torch.cuda.nvtx.range(f'round:R{round_index}'):value=step()
        step_index+=1;return value
    llm.step=step_wrapper;runner.run_draft=draft_wrapper;runner.run_verify=verify_wrapper
    try:
        before=len(llm.spec_engine._step_traces)
        result['requests'].append(request(llm,tokens))
        with torch.cuda.nvtx.range('profile:final_drain'):
            runner._flush_pending_prefetch_metadata(block=True);torch.cuda.synchronize()
            runtime=runner.prefetch_runtime
            if runtime is not None and getattr(runtime.config,'predictive_adaptive_verify_budget',False):
                runtime.poll_adaptive_verify_feedback(block=True)
        audit.enabled=False;trace.enable(False);torch.cuda.cudart().cudaProfilerStop()
        result['engine_step_traces']=llm.spec_engine.get_profile()['step_traces'][before:]
        check_steps(result['engine_step_traces'])
        result['prefetch_audit']=audit.records
        if runner.prefetch_runtime is not None:
            with runner._prefetch_runtime_lock:
                result['prefetch_counters']=runner.prefetch_runtime.get_profile()
                result['online_costs']=runner.prefetch_runtime.calibrated_cost_snapshot()
        result['notes']=['Independent Nsight diagnostic, not unprofiled TPOT.',
            'CPU experts: native forward wall time, including internal pool dispatch/join; excludes metadata, outer queue and result sync.',
            'Packed H2D and deferred D2D traced by actual runtime correlation IDs; mapped CPU result reads are kernels, not CUPTI DMA.',
            'No additional CUDA synchronization inside segments. Final feedback drain is outside round windows.',
            'Python probes may affect scheduling/adaptive budgets; unprofiled ABBA is the latency evidence.']
        (args.output/f'{args.mode}.json').write_text(json.dumps(result,indent=2,default=str)+'\n')
        print(f'PROFILE DONE {args.mode}: {len(result["rounds"])} rounds',flush=True)
    finally:
        llm.step=step;runner.run_draft=draft;runner.run_verify=verify;llm.exit()


if __name__=='__main__':main()
