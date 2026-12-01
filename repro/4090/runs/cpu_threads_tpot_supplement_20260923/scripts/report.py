from __future__ import annotations
import csv, math, statistics
from common import *

LABELS={'nano':'nano auto','kt':'KTransformers sosp25-ae','spac':'MoE-SpAc native'}

def csv_write(path,rows):
    if not rows:return
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)

def percentile(values,pct):
    s=sorted(values);x=(len(s)-1)*pct/100;lo=int(x);hi=min(lo+1,len(s)-1)
    return s[lo]+(s[hi]-s[lo])*(x-lo)

def inspect_cell(job,phase):
    out=ROOT/phase/job_key(job)
    if not (out/'complete.json').exists() or not read(out/'complete.json').get('ok'):return None,[]
    rows=[read(p) for p in sorted(out.glob('*/result.json'))]
    expected=read(ROOT/'metadata/requests.json')
    ids={r['request_id'] for r in expected} if phase=='formal' else {'81','133'}
    assert len(rows)==len(ids) and {r['request_id'] for r in rows}==ids,f'Coverage mismatch: {out}'
    assert read(out/'complete.json')['requests']==len(ids)
    for r in rows:
        assert all(r[k]==job[k] for k in ('variant','model','system','threads')) and r['phase']==phase
        assert r['max_new_tokens']==(512 if phase=='formal' else 64)
        assert r['expert_cache_slots']==SLOTS[r['system']][r['model']]
        t=r['tpot_ms'];n=r['decode_token_count']
        if t is not None:assert t>0 and math.isfinite(t) and n>0 and math.isclose(t,r['decode_time_ms']/n,rel_tol=1e-7)
        else:assert r['status']=='no_decode' and n==0
    n=job['threads'];variant=job['variant'];system=job['system']
    assert read(out/'environment.json')['affinity']==expected_affinity(job)
    if system in ('nano','kt'):
        for stage in ('after_load','after_warmup','complete'):
            validate_experts(read(out/f'threads_{stage}.json'),n)
        assert read(out/'dependencies.json')['torch_num_threads']==(1 if variant=='three_dataset' else n)
        if variant=='three_dataset':
            cfg=read(out/'resolved_config.json')
            assert cfg['draft_reroute_policy']=='drop_miss' and cfg['kt_num_threads']==n
            assert cfg['heterogeneous_slot_allocation']=='profile_weighted' and cfg['num_kvcache_blocks']==25
            assert read(out/'cache.json')['slots']==read(ROOT/'metadata/historical_slots.json')
            prompts={p['id']:p for p in read(ROOT/'metadata/historical_prompts.json')}
            for r in rows:
                assert r['ignore_eos'] and r['temperature']==0 and r['top_k']==0 and r['top_p']==1
                assert r['seed']==42+r['source_index'] and r['generated_tokens']==r['max_new_tokens']
                assert read(out/r['request_id']/'input_ids.json')==prompts[r['request_id']]['tokens']
                traces=read(out/r['request_id']/'trace.json')
                assert len(traces)==r['rounds']
                assert sum(s['drafted_tokens'] for t in traces for s in t['sequences'])==r['drafted']
                assert sum(s['accepted_draft_tokens'] for t in traces for s in t['sequences'])==r['accepted']
    else:
        cfg=read(out/'resolved_config.json')
        if variant=='native':assert set(read(out/'thread_probe.json')['parsed'].values())=={n}
        else:
            assert not cfg['native_thread_flags'] and not cfg['thread_environment_limits']
            assert cfg['allowed_cpus']==expected_affinity(job)
            assert not any(x in cfg['command_flags'] for x in ('-t','-tb','-td','-tbd'))
        for r in rows:
            audit=read(out/r['request_id']/'thread_audit.json');assert audit['ok']
            if variant=='taskset':
                snapshots=read(out/r['request_id']/'thread_snapshots.json')
                assert any(snapshots.values())
                assert all(set(t['cpus'])<=set(expected_affinity(job)) for snapshot in snapshots.values() for t in snapshot)
                if phase=='smoke':assert audit['observed_openmp_teams']
            elif phase=='smoke':assert [n,n] in audit['observed_openmp_teams']
    memory=read(out/'gpu_memory_summary.json');assert memory['error'] is None
    values=[r['tpot_ms'] for r in rows if r['tpot_ms'] is not None]
    assert values
    summary=dict(**job,phase=phase,requests=len(rows),valid_requests=len(values),
        mean_tpot_ms=statistics.mean(values),pooled_tpot_ms=sum(r['decode_time_ms'] for r in rows)/sum(r['decode_token_count'] for r in rows),
        median_tpot_ms=statistics.median(values),p95_tpot_ms=percentile(values,95),
        mean_output_tokens=statistics.mean(r['generated_tokens'] for r in rows),
        peak_gpu_gib=memory['peak_bytes']/2**30,directory=str(out))
    if variant=='three_dataset':
        drafts=sum(r['drafted'] for r in rows);rounds=sum(r['rounds'] for r in rows);accepted=sum(r['accepted'] for r in rows)
        summary.update(mean_k=drafts/rounds,acceptance_rate=accepted/drafts,verify_rounds=rounds)
    return summary,rows

def main():
    plan=read(ROOT/'metadata/plan.json');summary=[];smoke=[];all_rows=[];smoke_rows=[];issues=[]
    for phase,dest,raw in [('smoke',smoke,smoke_rows),('formal',summary,all_rows)]:
        for job in plan['jobs']:
            try:
                cell,rows=inspect_cell(job,phase)
                if cell:dest.append(cell);raw.extend(rows)
            except Exception as exc:issues.append(dict(phase=phase,job=job,error=str(exc)))
    for name,data in [('summary',summary),('smoke_summary',smoke),('per_request',all_rows),('smoke_per_request',smoke_rows)]:
        write(ROOT/f'{name}.json',data);csv_write(ROOT/f'{name}.csv',data)
    inherited=[dict(r,variant='native',phase='formal',inherited=True) for r in read(BASELINE/'summary.json')]
    combined=inherited+summary
    write(ROOT/'combined_summary.json',combined);csv_write(ROOT/'combined_summary.csv',combined)
    audit=dict(ok=len(summary)==24 and not issues,complete=len(summary)==24,completed_cells=len(summary),
        expected_cells=24,recorded_requests=len(all_rows),expected_requests=1920,smoke_cells=len(smoke),
        inherited_cells=len(inherited),inherited_requests=2400,issues=issues)
    write(ROOT/'audit.json',audit)
    lines=['# CPU 线程补充实验','',
        f'补测正式结果：{len(summary)}/24 组、{len(all_rows)}/1920 条请求；烟测：{len(smoke)}/24 组、{len(smoke_rows)}/48 条。审计问题：{len(issues)}。','',
        '原实验 30 组 / 2400 条已完成，本报告复用原始统计并保留其来源。补测包括原生24线程6组、DeepSeek三数据集配置6组、MoE-SpAc外部taskset12组。所有补测在GPU1 RTX4090串行执行，MT-Bench首轮80条、输出预算512、每组一次。','',
        '线程档位：4、8、16、24、32、64。native横轴表示专家/原生计算线程数；taskset横轴表示允许使用的不同物理核心数，CPU0至N−1，不能解释为实际创建线程数。','',
        '## 配置与历史结果','',
        'nano auto沿用原实验采样(.8/40/.95)、原生EOS、context8192；DeepSeek为均匀42 slots/层及round_robin。三数据集配置恢复此前14.140 ms对应的严格drop_miss、profile-weighted分层1092 slots（38–48/层）、greedy、seed42+i、ignore_eos=True固定512、context4096、25 KV blocks、32-token预热、NUMA0内存及CPU0–63；仅KT专家线程数随横轴改变，BLAS/OpenMP保持1。167个相关推理/配置源码与历史冻结哈希一致。','',
        'MoE-SpAc taskset使用与原实验相同的二进制、模型、Qwen B24 1106 slots / DeepSeek256 slots、输入和采样；移除-t/-tb/-td/-tbd以及OMP/MKL等线程限制。实际默认线程池与逐请求CPU亲和性另存。烟测使用只观察的OpenMP拦截器，正式测量移除。','',
        '此前14.140 ms与原实验16线程16.799 ms的协议不同，包括采样、rerouting、分层容量、上下文、库线程和NUMA设置；该差异不能归因于单一因素。此次恢复历史协议形成独立曲线，不覆盖auto结果。','',
        '主表为逐请求原生TPOT算术平均：nano decode/(N−1)，KT graph replay，MoE-SpAc decode/N；CSV同时保存补测的pooled TPOT。历史协议固定长度，所以两种汇总完全相同。各框架原生口径仍有差异；一次测量不估计重复误差。','']
    columns=[('native','nano','nano auto'),('native','kt','KT native'),('native','spac','MoE-SpAc native'),('taskset','spac','MoE-SpAc taskset')]
    for model in MODELS:
        cols=columns+([('three_dataset','nano','nano 三数据集配置')] if model=='deepseek' else [])
        lines.extend([f'## {MODELS[model].name} 正式 TPOT（ms/token）','','|N|'+'|'.join(c[2] for c in cols)+'|','|---:|'+'|'.join('---:' for _ in cols)+'|'])
        lookup={(r['variant'],r['system'],r['threads']):r for r in combined if r['model']==model}
        for n in THREADS:
            vals=[lookup.get((v,s,n),{}).get('mean_tpot_ms') for v,s,_ in cols]
            lines.append('|'+str(n)+'|'+'|'.join('—' if v is None else f'{v:.3f}' for v in vals)+'|')
        if model=='deepseek':lines.extend(['','历史三数据集16线程参考：14.140 ms；本轮对应值以最右列为准。'])
    lines.extend(['','## 补测烟测（仅预览，未计入正式统计）','','|配置|模型|N|请求数|TPOT ms/token|','|---|---|---:|---:|---:|'])
    for r in sorted(smoke,key=lambda r:(r['variant'],r['model'],r['system'],r['threads'])):
        lines.append(f"|{r['variant']}/{r['system']}|{r['model']}|{r['threads']}|{r['requests']}|{r['mean_tpot_ms']:.3f}|")
    lines.extend(['','每组烟测只有请求81、133各一次，输出64，不能替代完整80条结果。'])
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for model in MODELS:
        fig,ax=plt.subplots(figsize=(8,4.8))
        for variant,system,label in columns+([('three_dataset','nano','nano historical three-dataset config')] if model=='deepseek' else []):
            if model=='deepseek' and variant=='three_dataset':label='nano historical three-dataset config'
            rr=sorted((r for r in combined if r['model']==model and r['variant']==variant and r['system']==system),key=lambda r:r['threads'])
            if rr:ax.plot([r['threads'] for r in rr],[r['mean_tpot_ms'] for r in rr],marker='o',linestyle='--' if variant!='native' else '-',label=label)
        ax.set(xlabel='N: native compute threads / taskset physical cores',ylabel='Mean native TPOT (ms/token)',title=MODELS[model].name)
        ax.set_xticks(THREADS);ax.grid(alpha=.25);ax.legend(fontsize=8);fig.tight_layout()
        for ext in ('png','pdf','svg'):fig.savefig(ROOT/f'{model}_tpot_threads.{ext}',dpi=180)
        plt.close(fig);lines.extend(['',f'![{model}]({model}_tpot_threads.png)'])
    lines.extend(['','[合并汇总CSV](combined_summary.csv) · [补测逐请求CSV](per_request.csv) · [审计](audit.json)',
        '',f'[原实验报告]({BASELINE}/REPORT.md) · [14.140 ms历史报告]({HISTORICAL}/FINAL_SUMMARY.md)'])
    (ROOT/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(audit),flush=True)
    if issues:raise SystemExit(1)

if __name__=='__main__':main()
