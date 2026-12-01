from common import *
import statistics

def main():
    out=ROOT/'affinity_dynamic_24g'
    rows=json.loads((out/'results.json').read_text());assert len(rows)==80
    cap=json.loads((out/'capacity.json').read_text());slots=cap['slots']
    # Select only the two complete formal groups that the comparison accepted.
    groups=[]
    for mode in ['bound','native']:
        candidates=[]
        for p in (out/'formal').glob(f'r*_slots_{slots}/{mode}'):
            if (p/'complete.json').exists() and json.loads((p/'complete.json').read_text())['ok']:candidates.append(p)
        groups.append(sorted(candidates,key=lambda p:int(p.parent.name.split('_')[0][1:]))[-1])
    configs=[json.loads((p/'requested_config.json').read_text()) for p in groups];assert configs[0]==configs[1]
    details=[];outputs=[]
    for mode,p in zip(['bound','native'],groups):
        env=json.loads((p/'environment.json').read_text())
        assert (env['ld_preload'] is not None)==(mode=='bound')
        aff=json.loads((p/'thread_affinity_after_warmup.json').read_text());experts=[t for t in aff if t['name'].startswith('numa_')]
        assert len(experts)==16 and len({t['cpus'][0] for t in experts})==16 and all(len(t['cpus'])==1 for t in experts)
        w=json.loads((p/'warmup_profile.json').read_text());assert set(range(1,10))<=set(t['draft_steps_actual'] for t in w['spec_step_traces'])
        traces=[];ids=[];generated=[]
        for rid in map(str,range(81,121)):
            d=p/rid;ts=json.loads((d/'profile.json').read_text())['spec_step_traces'];assert all(t['draft_stop_policy']=='tpot' for t in ts);traces.extend(ts)
            x=json.loads((d/'output_token_ids.json').read_text());ids.append(x);generated.append(len(x))
        outputs.append(ids)
        details.append(dict(mode=mode,expert_cpus=sorted(t['cpus'][0] for t in experts),mean_actual_draft=statistics.mean(t['draft_steps_actual'] for t in traces),generated_tokens=sum(generated),requests_below_256=sum(n<256 for n in generated),requests_above_256=sum(n>256 for n in generated),warmup_all_buckets_verified=True))
    result=dict(configs_equal=True,details=details,identical_output_requests=sum(x==y for x,y in zip(*outputs)),verified_requests=80)
    write(out/'detailed_audit.json',result)
    report=(out/'REPORT.md').read_text()+'\n## 核对记录\n\n'
    for d in details:report+=f"- {d['mode']}：专家CPU={d['expert_cpus']}；逐轮平均实际draft长度={d['mean_actual_draft']:.3f}；总输出={d['generated_tokens']} tokens；低于256的请求={d['requests_below_256']}，超出256={d['requests_above_256']}（保留原生行为）。\n"
    report+=f"\n两组请求配置逐字段相同；全部2–10桶的实际预热draft轨迹已核对。输出token IDs完全相同的请求：{result['identical_output_requests']}/40。\n"
    (out/'REPORT.md').write_text(report)
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
