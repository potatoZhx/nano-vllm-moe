from __future__ import annotations
import csv, math, statistics
from common import *

LABELS={'nano':'nano-vllm-moe-dynamic-k-adaptive','kt':'KTransformers sosp25-ae','spac':'MoE-SpAc'}

def percentile(values, pct):
    values=sorted(values); pos=(len(values)-1)*pct/100; low=int(pos); high=min(low+1,len(values)-1)
    return values[low]*(high-pos)+values[high]*(pos-low) if high!=low else values[low]

def validate_row(row):
    t=row['tpot_ms'];count=row['decode_token_count'];elapsed=row['decode_time_ms']
    if t is None:
        assert row['status']=='no_decode' and count==0
    else:
        assert row['status']=='ok' and count>0 and math.isfinite(t) and t>0
        assert math.isclose(t,elapsed/count,rel_tol=1e-7,abs_tol=1e-5),(t,elapsed,count)
    assert row['expert_cache_slots']==SLOTS[row['system']][row['model']]
    assert row['threads'] in THREADS and row['max_new_tokens']==512 and row['phase']=='formal'

def csv_write(path, rows):
    if not rows: return
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=keys);writer.writeheader();writer.writerows(rows)

def main():
    expected=read(ROOT/'metadata/requests.json');ids={r['request_id'] for r in expected}
    all_rows=[];summary=[];issues=[];unfinished=[];completed=0;cache_refs={}
    for job in read(ROOT/'metadata/plan.json')['jobs']:
        model,system,n=job['model'],job['system'],job['threads']
        out=ROOT/'formal'/model/system/f'T{n:02d}'
        if not (out/'complete.json').exists() or not read(out/'complete.json').get('ok'):
            unfinished.append(job);continue
        completed+=1
        rows=[read(p) for p in sorted(out.glob('*/result.json'))]
        try:
            assert len(rows)==80 and {r['request_id'] for r in rows}==ids,'Request coverage mismatch'
            assert read(out/'complete.json')['requests']==80
            for row in rows:
                validate_row(row)
                assert all(row[k]==job[k] for k in ('model','system','threads'))
            cache=read(out/'cache.json');capacity=cache.get('slots',cache['total'])
            ref=cache_refs.setdefault((model,system),capacity);assert capacity==ref,'Cache changed with threads'
            if system in ('nano','kt'):
                for stage in ('after_load','after_warmup','complete'):
                    result=validate_experts(read(out/f'threads_{stage}.json'),n)
                    assert result['distinct_physical_cores']==n
                assert read(out/'dependencies.json')['torch_num_threads']==n
            else:
                assert set(read(out/'thread_probe.json')['parsed'].values())=={n}
                for row in rows:assert read(out/row['request_id']/'thread_audit.json')['ok']
                for p in (ROOT/'smoke'/model/system/f'T{n:02d}').glob('*/thread_audit.json'):
                    assert [n,n] in read(p)['observed_openmp_teams']
            memory=read(out/'gpu_memory_summary.json');assert memory['error'] is None
        except Exception as exc:issues.append(dict(job=job,error=str(exc)))
        all_rows.extend(rows)
        valid=[r for r in rows if r['tpot_ms'] is not None];values=[r['tpot_ms'] for r in valid]
        peak=read(out/'gpu_memory_summary.json')['peak_bytes']/2**30
        summary.append(dict(model=model,system=system,threads=n,requests=len(rows),valid_requests=len(valid),
            mean_tpot_ms=statistics.mean(values) if values else None,median_tpot_ms=statistics.median(values) if values else None,
            p95_tpot_ms=percentile(values,95) if values else None,
            mean_output_tokens=statistics.mean(r['generated_tokens'] for r in rows),
            peak_gpu_gib=peak,expert_cache_slots=SLOTS[system][model],expert_cache_ratio=SLOTS[system][model]/EXPERTS[model],
            kt_fallback_requests=sum(r['metric_definition']=='including_capture' for r in rows),
            mean_including_capture_tpot_ms=statistics.mean(r['including_capture_tpot_ms'] for r in rows if r.get('including_capture_tpot_ms') is not None) if system=='kt' and any(r.get('including_capture_tpot_ms') is not None for r in rows) else None,
            directory=str(out)))
    summary.sort(key=lambda r:(r['model'],r['system'],r['threads']))
    base={(r['model'],r['system']):r['mean_tpot_ms'] for r in summary if r['threads']==16}
    for r in summary:
        b=base.get((r['model'],r['system']));r['speedup_vs_16_threads']=b/r['mean_tpot_ms'] if b and r['mean_tpot_ms'] else None
    csv_write(ROOT/'summary.csv',summary);csv_write(ROOT/'per_request.csv',all_rows)
    write(ROOT/'summary.json',summary);write(ROOT/'results.json',all_rows)
    audit=dict(ok=completed==30 and not issues,complete=completed==30,completed_cells=completed,expected_cells=30,
               recorded_requests=len(all_rows),expected_requests=2400,issues=issues,unfinished=unfinished)
    write(ROOT/'audit.json',audit)
    lines=['# CPU 线程数与 TPOT 对比', '',f'已完成 {completed}/30 组、{len(all_rows)}/2400 条正式请求。结构审计问题：{len(issues)}。', '',
        '两个模型，MT-Bench首轮80条，每组合一次，batch=1，输出预算512，保留原生EOS及投机尾轮。GPU1 RTX4090串行；原生计算线程4/8/16/32/64，无外层绑核和绑核拦截库。', '',
        '固定容量：nano Qwen2016/DeepSeek1092槽位；MoE-SpAc复用Qwen B24的1106槽位及DeepSeek256槽位；KT为BF16 CPU experts。没有重新校准或调整容量。', '',
        '沿用各框架历史生成协议：nano原User:/Assistant: formatter、context8192、temperature/top-k/top-p=.8/40/.95、seed20260719+索引；KT为Qwen chat/DeepSeek raw、context4096、.6/20/.95、seed123；MoE-SpAc为原文+escape、context4096、.8/40/.95/min-p .05、seed8、draft8及原GPU drafter。', '',
        '主指标为有效请求原生TPOT算术平均：nano decode/(N−1)；KT graph replay稳定态（无replay则明确标注including-capture回退，含capture指标另存）；MoE-SpAc decode/N。KT原生逐步计时不含步后采样，nano和SpAc包含各自生成循环开销。各框架的输入、精度、计时和停止语义有差异。', '',
        '各组仅一次，不估计重复测量误差、不声称统计显著；P95描述请求间分布。动态K正常依赖当前线程数的在线计时及自动校准，跨线程输出和实际工作量不保证相同。', '',
        '|模型|框架|线程|有效/记录|平均 TPOT ms|中位数|P95|平均输出|峰值 GiB|相对16线程加速|',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    fmt=lambda x:f'{x:.3f}' if x is not None else '—'
    for r in summary:
        lines.append(f"|{r['model']}|{LABELS[r['system']]}|{r['threads']}|{r['valid_requests']}/{r['requests']}|{fmt(r['mean_tpot_ms'])}|{fmt(r['median_tpot_ms'])}|{fmt(r['p95_tpot_ms'])}|{r['mean_output_tokens']:.1f}|{r['peak_gpu_gib']:.3f}|{fmt(r['speedup_vs_16_threads'])}|")
    if summary:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        for model in MODELS:
            fig,ax=plt.subplots(figsize=(7.2,4.5))
            for system in PYTHONS:
                rr=sorted((r for r in summary if r['model']==model and r['system']==system and r['mean_tpot_ms'] is not None),key=lambda r:r['threads'])
                if rr:ax.plot([r['threads'] for r in rr],[r['mean_tpot_ms'] for r in rr],marker='o',label=LABELS[system])
            ax.set(xlabel='Native CPU compute threads',ylabel='Mean native TPOT (ms/token)',title=f'{MODELS[model].name} · MT-Bench · one run per cell')
            ax.set_xscale('log',base=2);ax.set_xticks(THREADS,labels=THREADS);ax.grid(alpha=.25);ax.legend(fontsize=8)
            fig.tight_layout()
            for ext in ('png','pdf','svg'):fig.savefig(ROOT/f'{model}_tpot_threads.{ext}',dpi=180)
            plt.close(fig)
            lines.extend(['',f'![{model}]({model}_tpot_threads.png)'])
    lines.extend(['','显存为NVML每0.5秒采样，覆盖加载、预热和推理，可能漏掉更短的瞬态。辅助线程不计入N个专家/计算线程；实际线程、核心分布及OpenMP烟测证据保存在各组目录。','',
                  '[汇总CSV](summary.csv) · [逐请求CSV](per_request.csv) · [审计](audit.json)'])
    (ROOT/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(completed_cells=completed,recorded_requests=len(all_rows),issues=issues)),flush=True)
    if issues:raise SystemExit(1)

if __name__=='__main__':main()
