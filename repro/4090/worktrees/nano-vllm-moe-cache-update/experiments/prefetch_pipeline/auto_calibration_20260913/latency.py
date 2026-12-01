"""Three sequential 64-token requests; no additional profiler or CUDA sync."""
import argparse
import json
from pathlib import Path
from common import create_llm,request,check_steps


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=['off','on'],required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();args.output=args.output.resolve();args.output.mkdir(parents=True,exist_ok=True)
    llm,tokens,result=create_llm(args.mode)
    result['requests']=[]
    try:
        for i in range(3):
            before=len(llm.spec_engine._step_traces)
            row=request(llm,tokens)
            steps=llm.spec_engine.get_profile()['step_traces'][before:]
            check_steps(steps)
            row.update(request_index=i,engine_step_traces=steps)
            runtime = llm.model_runner.prefetch_runtime
            if runtime is not None:
                with llm.model_runner._prefetch_runtime_lock:
                    row['prefetch_counters'] = runtime.get_profile()
                    if hasattr(runtime, 'calibrated_cost_snapshot'):
                        row['online_costs'] = runtime.calibrated_cost_snapshot()
            result['requests'].append(row)
            (args.output/'result.json').write_text(json.dumps(result,indent=2,default=str)+'\n')
            print(f'{args.mode} request {i}: TPOT={row["tpot_ms"]:.3f} ms, rounds={len(steps)}',flush=True)
    finally:llm.exit()


if __name__=='__main__':main()
