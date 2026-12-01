"""Read-only consolidation of the completed experiments; no inference reruns."""
from __future__ import annotations
import csv, hashlib, json, math, statistics, sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
BASE = ROOT.parent/'cpu_threads_tpot_20260922'
sys.path.insert(0,str(ROOT/'scripts'))
import common
from run import check_frozen
from report import inspect_cell

THREADS=[4,8,16,24,32,64]
SERIES=[('native','nano','nano auto'),('three_dataset','nano','nano historical config'),
        ('native','kt','KT native'),('native','spac','MoE-SpAc native'),('taskset','spac','MoE-SpAc taskset')]
INPUTS={}

def read(path):
    path=Path(path);raw=path.read_bytes()
    INPUTS[str(path)]=hashlib.sha256(raw).hexdigest()
    return json.loads(raw)

def write(path,value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')

def csv_write(path,rows):
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)

def pct(values,q):
    s=sorted(values);x=(len(s)-1)*q/100;a=int(x);b=min(a+1,len(s)-1)
    return s[a]+(s[b]-s[a])*(x-a)

def aggregate():
    check_frozen()
    for root in (BASE,ROOT):
        assert read(root/'audit.json')['ok'] and read(root/'status.json')['state']=='complete'
    assert read(BASE/'metadata/smoke_audit.json')['ok']
    assert len(read(BASE/'smoke_summary.json'))==30 and len(read(ROOT/'smoke_summary.json'))==24
    ids={r['request_id'] for r in read(BASE/'metadata/requests.json')}
    summaries=[];requests=[];cache_refs={};kt_fallbacks=0
    for root in (BASE,ROOT):
        plan=read(root/'metadata/plan.json')
        for original_job in plan['jobs']:
            job=dict(variant='native',**original_job) if root==BASE else original_job
            suffix=Path(job['model'])/job['system']/f"T{job['threads']:02d}"
            if root==ROOT:suffix=Path(job['variant'])/suffix
            folder=root/'formal'/suffix
            assert read(folder/'complete.json')['ok']
            rows=[dict(read(p),variant=job['variant'],source_result=str(p)) for p in sorted(folder.glob('*/result.json'))]
            assert len(rows)==80 and {r['request_id'] for r in rows}==ids
            for row in rows:
                assert all(row[k]==job[k] for k in ('variant','model','system','threads'))
                assert row['phase']=='formal' and row['max_new_tokens']==512
                assert row['status']=='ok' and row['tpot_ms']>0 and math.isfinite(row['tpot_ms'])
                assert math.isclose(row['tpot_ms'],row['decode_time_ms']/row['decode_token_count'],rel_tol=1e-7)
                assert row['expert_cache_slots']==common.SLOTS[job['system']][job['model']]
                kt_fallbacks+=row['metric_definition']=='including_capture'
            cache=read(folder/'cache.json');capacity=cache.get('slots',cache['total'])
            key=(job['variant'],job['model'],job['system'])
            assert capacity==cache_refs.setdefault(key,capacity)
            read(folder/'resolved_config.json');read(folder/'environment.json');read(folder/'launch.json')
            if root==ROOT:
                checked,checked_rows=inspect_cell(job,'formal')
                assert checked and len(checked_rows)==80
            elif job['system'] in ('nano','kt'):
                for stage in ('after_load','after_warmup','complete'):
                    common.validate_experts(read(folder/f'threads_{stage}.json'),job['threads'])
                assert read(folder/'dependencies.json')['torch_num_threads']==job['threads']
            else:
                assert set(read(folder/'thread_probe.json')['parsed'].values())=={job['threads']}
                for row in rows:assert read(folder/row['request_id']/'thread_audit.json')['ok']
            values=[r['tpot_ms'] for r in rows];intervals=sum(r['decode_token_count'] for r in rows)
            memory=read(folder/'gpu_memory_summary.json');assert memory['error'] is None
            summary=dict(**job,requests=80,mean_tpot_ms=statistics.mean(values),
                pooled_tpot_ms=sum(r['decode_time_ms'] for r in rows)/intervals,
                median_tpot_ms=statistics.median(values),p95_tpot_ms=pct(values,95),
                mean_output_tokens=statistics.mean(r['generated_tokens'] for r in rows),
                output_tokens=sum(r['generated_tokens'] for r in rows),decode_token_intervals=intervals,
                expert_cache_slots=common.SLOTS[job['system']][job['model']],peak_gpu_gib=memory['peak_bytes']/2**30,
                source_experiment=root.name,source_directory=str(folder),
                observation='large slowdown; root cause unconfirmed' if job['variant']=='three_dataset' and job['threads']==64 else '')
            summaries.append(summary);requests.extend(rows)
    assert len(summaries)==54 and len(requests)==4320
    assert len({(r['model'],r['variant'],r['system'],r['threads']) for r in summaries})==54
    lookup={(r['model'],r['variant'],r['system'],r['threads']):r for r in summaries}
    for r in summaries:
        r['speedup_vs_16']=lookup[(r['model'],r['variant'],r['system'],16)]['mean_tpot_ms']/r['mean_tpot_ms']
    for reference in read(ROOT/'combined_summary.json'):
        actual=lookup[(reference['model'],reference['variant'],reference['system'],reference['threads'])]
        assert math.isclose(actual['mean_tpot_ms'],reference['mean_tpot_ms'],rel_tol=1e-12)
    summaries.sort(key=lambda r:(r['model'],r['variant'],r['system'],r['threads']))
    requests.sort(key=lambda r:(r['model'],r['variant'],r['system'],r['threads'],r['source_index']))
    return summaries,requests,kt_fallbacks

def history_details(summaries):
    details=[]
    for r in summaries:
        if r['variant']!='three_dataset':continue
        folder=Path(r['source_directory'])
        traces=[t for p in sorted(folder.glob('*/trace.json')) for t in read(p)]
        calls=[v for t in traces for v in t['draft_call_ms']]
        drafted=sum(s['drafted_tokens'] for t in traces for s in t['sequences'])
        accepted=sum(s['accepted_draft_tokens'] for t in traces for s in t['sequences'])
        draft=sum(t['draft_total_ms'] for t in traces)
        verify=sum(t['verify_accept_ready_ms'] for t in traces)
        denom=r['decode_token_intervals']
        calibration=read(folder/'cost_calibration.json')
        smoke_folder=ROOT/'smoke/three_dataset/deepseek/nano'/f"T{r['threads']:02d}"
        smoke=[read(p)['tpot_ms'] for p in smoke_folder.glob('*/result.json')]
        details.append(dict(threads=r['threads'],mean_tpot_ms=r['mean_tpot_ms'],
            draft_ms_per_token=draft/denom,verify_accept_ms_per_token=verify/denom,
            other_ms_per_token=r['pooled_tpot_ms']-(draft+verify)/denom,
            verify_rounds=len(traces),draft_calls=len(calls),mean_k=drafted/len(traces),
            acceptance_rate=accepted/drafted,mean_draft_call_ms=statistics.mean(calls),
            mean_verify_accept_round_ms=verify/len(traces),smoke_mean_tpot_ms=statistics.mean(smoke),
            calibration_verify_ms_by_bucket=calibration['verify_ms_by_bucket']))
        assert math.isclose(r['mean_tpot_ms'],r['pooled_tpot_ms'],rel_tol=1e-12)
    return sorted(details,key=lambda r:r['threads'])

def spac_comparisons(summaries):
    lookup={(r['model'],r['variant'],r['system'],r['threads']):r for r in summaries}
    rows=[]
    for model in ('qwen','deepseek'):
        for n in THREADS:
            native=lookup[model,'native','spac',n];restricted=lookup[model,'taskset','spac',n]
            folder=Path(restricted['source_directory'])
            probe=read(folder/'thread_probe.json')['parsed']
            audits=[read(p) for p in folder.glob('*/thread_audit.json')]
            teams={tuple(t) for p in (ROOT/'smoke/taskset'/model/'spac'/f'T{n:02d}').glob('*/thread_audit.json') for t in read(p)['observed_openmp_teams']}
            assert teams=={(128,128)} and set(probe.values())=={128}
            rows.append(dict(model=model,threads_or_cores=n,native_tpot_ms=native['mean_tpot_ms'],taskset_tpot_ms=restricted['mean_tpot_ms'],
                taskset_tpot_increase_percent=(restricted['mean_tpot_ms']/native['mean_tpot_ms']-1)*100,
                taskset_allowed_physical_cores=n,taskset_native_default_threads=128,smoke_openmp_actual_threads=128,
                formal_os_threads_min=min(a['process_thread_count_max'] for a in audits),
                formal_os_threads_max=max(a['process_thread_count_max'] for a in audits)))
    return rows

def figures(summaries,details,spac):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    colors=['#0072B2','#CC79A7','#E69F00','#009E73','#D55E00']
    fig,axes=plt.subplots(1,2,figsize=(13.8,5.2))
    for ax,model,title in zip(axes,['qwen','deepseek'],['Qwen3-30B-A3B','DeepSeek-V2-Lite']):
        for (variant,system,label),color in zip(SERIES,colors):
            rows=sorted([r for r in summaries if r['model']==model and r['variant']==variant and r['system']==system],key=lambda r:r['threads'])
            if not rows:continue
            ax.plot([r['threads'] for r in rows],[r['mean_tpot_ms'] for r in rows],color=color,
                marker='s' if variant=='taskset' else 'o',linestyle='--' if variant!='native' else '-',label=label)
        ax.set(title=title,xlabel='N: native compute threads / taskset physical cores',ylabel='Mean native TPOT (ms/token)')
        ax.set_xticks(THREADS);ax.set_ylim(bottom=0);ax.grid(alpha=.18);ax.legend(fontsize=8,loc='upper right' if model=='qwen' else 'upper center')
        if model=='deepseek':
            r=next(r for r in summaries if r['model']==model and r['variant']=='three_dataset' and r['threads']==64)
            ax.annotate('64 threads\n42.097 ms (retained)',xy=(64,r['mean_tpot_ms']),xytext=(46,55),
                fontsize=9,color='#9c285d',arrowprops=dict(arrowstyle='->',color='#9c285d'))
    fig.suptitle('MT-Bench first turn · 80 requests per cell · one run · 512-token budget',fontsize=12)
    fig.tight_layout()
    for ext in ('png','pdf','svg'):fig.savefig(OUT/f'tpot_overview.{ext}',dpi=190)
    plt.close(fig)
    fig,(ax,ax2)=plt.subplots(1,2,figsize=(12,4.5))
    x=list(range(6));draft=[r['draft_ms_per_token'] for r in details];verify=[r['verify_accept_ms_per_token'] for r in details]
    ax.bar(x,draft,label='Draft phase',color='#56B4E9')
    ax.bar(x,verify,bottom=draft,label='Verify + acceptance',color='#CC79A7')
    ax.bar(x,[r['other_ms_per_token'] for r in details],bottom=[a+b for a,b in zip(draft,verify)],label='Other',color='#999999')
    ax.set_xticks(x,THREADS);ax.set(xlabel='CPU expert threads',ylabel='ms / output token interval',title='DeepSeek historical config: phase totals')
    ax.legend(fontsize=9);ax.grid(axis='y',alpha=.18)
    for i,r in enumerate(details):ax.text(i,r['mean_tpot_ms']+.5,f"{r['mean_tpot_ms']:.2f}",ha='center',fontsize=9)
    ax.set_ylim(top=47)
    for model,color in [('qwen','#0072B2'),('deepseek','#009E73')]:
        rr=[r for r in spac if r['model']==model]
        ax2.plot([r['threads_or_cores'] for r in rr],[r['taskset_tpot_increase_percent'] for r in rr],marker='o',label=model,color=color)
    ax2.set_xticks(THREADS);ax2.set(xlabel='N: native threads / taskset cores',ylabel='TPOT increase (%)',title='MoE-SpAc: taskset vs native threads')
    ax2.set_ylim(bottom=0);ax2.grid(alpha=.18);ax2.legend()
    fig.tight_layout()
    for ext in ('png','pdf','svg'):fig.savefig(OUT/f'diagnostics.{ext}',dpi=190)
    plt.close(fig)

def report(summaries,requests,details,spac):
    lookup={(r['model'],r['variant'],r['system'],r['threads']):r for r in summaries}
    def val(model,variant,system,n):return lookup[model,variant,system,n]['mean_tpot_ms']
    old=read(ROOT/'metadata/historical_summary.json')['tpot_ms'];new=val('deepseek','three_dataset','nano',16)
    lines=['# CPU 线程数与 TPOT：最终实验整理','',
        '**54/54 组、4,320/4,320 条正式请求已完成。原实验30组＋补测24组；每组80条，均通过结构与线程审计。** 另有54组、108条烟测，未计入正式统计。此次只核对、汇总既有数据，没有新增推理测量。','',
        '## 主要结论','',
        f'- DeepSeek 恢复三数据集 benchmark 配置后，16线程为 **{new:.3f} ms/token**；历史值为 **{old:.3f}**，差 **{new-old:.3f} ms（{(new/old-1)*100:.2f}%）**。此前auto的16.799 ms与该历史值的协议不同，不能视为同配置退化。','- 同一历史配置在32线程得到本次最低值 **12.950 ms/token**，64线程则明显变慢至 **42.097 ms/token**。保留原始测量，并在下文单独分析。','- MoE-SpAc的纯taskset限制在两个模型、全部六档N下均比原生设置线程慢。Qwen增幅 **24.1%–80.5%**，DeepSeek为 **9.9%–75.5%**。','- 4→64线程，KT的观测加速为Qwen **3.58×**、DeepSeek **4.05×**；nano auto分别为 **1.30×、1.35×**。这是各自协议内部的端点比值。','- Qwen MoE-SpAc原生24线程 **31.100 ms/token**，是其本次六档中的最低值；DeepSeek原生24线程 **24.935**，略高于16线程的 **24.562**。单次结果不足以确认稳定最优线程数。','',
        '## 正式 TPOT 全表','',
        '单位：**ms/token，越低越快**；全部为80条有效请求的算术平均。native的N表示原生专家/计算线程数；taskset的N表示允许使用的不同物理核心数。历史配置列是单独协议，不与auto混合平均。','']
    for model,title in [('qwen','Qwen3-30B-A3B'),('deepseek','DeepSeek-V2-Lite')]:
        cols=[('native','nano','nano auto')]+([('three_dataset','nano','nano 历史配置')] if model=='deepseek' else [])+[
            ('native','kt','KT native'),('native','spac','MoE-SpAc native'),('taskset','spac','MoE-SpAc taskset')]
        lines += [f'### {title}','','|N|'+'|'.join(label for _,_,label in cols)+'|','|---:|'+'|'.join('---:' for _ in cols)+'|']
        for n in THREADS:
            cells=[f'{val(model,v,s,n):.3f}'+(' †' if model=='deepseek' and v=='three_dataset' and n==64 else '') for v,s,_ in cols]
            lines.append('|'+str(n)+'|'+'|'.join(cells)+'|')
        lines.append('')
    lines += ['† 历史配置64线程的明显变慢已在烟测和正式测量中观察到，未剔除，原因尚未通过控制实验确认。','',
        '![TPOT曲线](final_20260924/tpot_overview.png)','',
        '## DeepSeek 历史配置复现与64线程异常','',
        '恢复的是此前三数据集实验中 **MT-Bench的整套配置**，本次仍只测MT-Bench，没有重跑MMLU-Pro或HumanEval。使用严格drop_miss、分层1092 slots、greedy、固定512 tokens、seed42+i、context4096、25个KV blocks、原生BOS、32-token预热、NUMA0内存、CPU0–63及BLAS/OpenMP1；只改变KT专家线程数。167个相关推理/配置文件的哈希与历史冻结版本一致。','',
        '|线程|TPOT|draft摊销|verify/接受摊销|单轮verify/接受|平均K|接受率|',
        '|---:|---:|---:|---:|---:|---:|---:|']
    for r in details:
        lines.append(f"|{r['threads']}|{r['mean_tpot_ms']:.3f}|{r['draft_ms_per_token']:.3f}|{r['verify_accept_ms_per_token']:.3f}|{r['mean_verify_accept_round_ms']:.3f}|{r['mean_k']:.3f}|{r['acceptance_rate']:.2%}|")
    lines += ['','TPOT及两个摊销项为ms/token，单轮verify/接受为ms/轮；余下约0.04 ms/token为其他开销。阶段统计直接汇总实际trace。verify/接受包含异步计算等待和接受处理，不是纯CPU kernel计时。','',
        '32→64线程时，verify/接受摊销从 **5.058增至31.416 ms/token**，单轮时间从 **23.699增至190.974 ms**；draft摊销从 **7.856增至10.641**。因此变慢主要体现在verify阶段。64线程烟测均值为 **52.611 ms/token**，启动校准的verify桶耗时约 **187–315 ms**，说明异常并非仅出现在某条正式请求的末尾。','',
        '线程审计确认：64个专家线程绑定64个不同物理核心，另有13个辅助线程，共用进程CPU0–63。**调度竞争是待验证解释**：已用完64个可用核心的专家线程与主线程、CUDA/预取辅助线程共享这些核心；现有记录不能确定调度、同步或内存因素各占多少。原auto的64线程进程没有同样的外层CPU0–63限制，且采样、容量分配等不同，不能拿14.630 ms直接隔离绑核影响。','',
        '## MoE-SpAc：原生线程与taskset','',
        '原生组显式设置-t/-tb/-td/-tbd=N及相关库线程变量。taskset组移除这些设置，仅允许CPU0至N−1；模型、二进制、缓存和生成协议不变。所有taskset烟测的OpenMP实际团队均为 **128线程**，参数探针默认值也为128；正式推理进程采样最多136个OS线程，所有采样亲和性均在允许集合内。正式测量未加载烟测观察器。','',
        '因此taskset结果表示“默认128线程团队在N个物理核心上运行”。它同时改变了可用核心、库线程配置及调度条件，不等价于显式创建N个计算线程；超额线程和调度开销是合理解释，但未单独量化。','',
        '|N|Qwen原生|Qwen taskset|TPOT增加|DeepSeek原生|DeepSeek taskset|TPOT增加|',
        '|---:|---:|---:|---:|---:|---:|---:|']
    by={(r['model'],r['threads_or_cores']):r for r in spac}
    for n in THREADS:
        q,d=by['qwen',n],by['deepseek',n]
        lines.append(f"|{n}|{q['native_tpot_ms']:.3f}|{q['taskset_tpot_ms']:.3f}|{q['taskset_tpot_increase_percent']:.1f}%|{d['native_tpot_ms']:.3f}|{d['taskset_tpot_ms']:.3f}|{d['taskset_tpot_increase_percent']:.1f}%|")
    lines += ['','![阶段与taskset对比](final_20260924/diagnostics.png)','',
        '## 协议、资源与比较边界','',
        '|项目|nano auto|nano DeepSeek历史配置|KT sosp25-ae|MoE-SpAc|','|---|---|---|---|---|',
        '|采样 temperature/top-k/top-p|0.8/40/0.95|greedy，0/0/1|0.6/20/0.95|0.8/40/0.95；min-p0.05|',
        '|seed|20260719+索引|42+索引|123|8|',
        '|EOS与输出|原生EOS，预算512|忽略EOS，固定512|原生EOS，预算512|原生EOS，预算512，保留投机尾轮|',
        '|context|8192|4096|4096|4096|',
        '|Qwen GPU专家slots|2016|不适用|0|1106（B24）|',
        '|DeepSeek GPU专家slots|1092，均匀42/层|1092，分层38–48/层|0|256|',
        '|TPOT口径|decode/(Nout−1)|decode/(Nout−1)|graph replay逐步均值|decode/Nout|','',
        '硬件为同机双EPYC9554、单张物理GPU1 RTX4090，各组串行执行。每个配置只运行一次；24线程、历史配置与taskset来自后续补测，不是随机交错重复的ABBA。KV、预热和prompt formatter按各框架协议保留。KT的replay指标不含步后采样，nano和SpAc包含生成循环开销。主表不能作为统一输入、缓存、精度、停止规则及计时口径下的严格框架加速比。','',
        'P95描述80条请求之间的分布，不表示重复实验的不确定性。native与taskset的N不具有完全相同的资源含义。这里未测答案准确率或生成质量；高接受率不能替代质量评估。显存为每0.5秒NVML采样峰值，可能漏掉短暂峰值。','',
        '### 各曲线的输出长度及显存范围','',
        '|模型|曲线|各档平均输出tokens范围|各档峰值显存GiB范围|','|---|---|---:|---:|']
    for model in ('qwen','deepseek'):
        for variant,system,label in SERIES:
            rr=[r for r in summaries if r['model']==model and r['variant']==variant and r['system']==system]
            if not rr:continue
            lens=[r['mean_output_tokens'] for r in rr];mem=[r['peak_gpu_gib'] for r in rr]
            lines.append(f'|{model}|{label}|{min(lens):.1f}–{max(lens):.1f}|{min(mem):.3f}–{max(mem):.3f}|')
    lines += ['','## 文件与核对记录','',
        '- [54组汇总CSV](final_20260924/summary.csv)：均值、中位数、P95、pooled TPOT、输出长度、显存及来源。',
        '- [4320条逐请求CSV](final_20260924/per_request.csv)：保留配置标签与原始result路径。',
        '- [MoE-SpAc比较CSV](final_20260924/spac_comparison.csv) · [DeepSeek阶段拆分CSV](final_20260924/deepseek_history_details.csv)。',
        '- [主图PDF](final_20260924/tpot_overview.pdf) · [主图SVG](final_20260924/tpot_overview.svg) · [诊断图PDF](final_20260924/diagnostics.pdf)。',
        '- [整理审计](final_20260924/audit.json) · [输入文件SHA256](final_20260924/input_manifest.json) · [可复现整理脚本](final_20260924/organize.py)。',
        '- [补测详细报告及烟测](REPORT.md) · [原实验详细报告](../cpu_threads_tpot_20260922/REPORT.md)。','',
        '重新核对了54组覆盖、4320条TPOT公式、每组80个唯一请求、逐层缓存容量、原生线程证据、taskset边界及汇总一致性；与原汇总值一致。冻结源码/本地输入的校验遵循原manifest，模型权重沿用已有全量SHA256与当前大小/mtime一致性检查，本次没有重新读取全部权重计算哈希。结构审计通过不消除64线程性能异常。']
    (ROOT/'FINAL_REPORT.md').write_text('\n'.join(lines)+'\n')

def main():
    summaries,requests,fallbacks=aggregate()
    details=history_details(summaries);spac=spac_comparisons(summaries)
    for name,rows in [('summary',summaries),('per_request',requests),('deepseek_history_details',details),('spac_comparison',spac)]:
        write(OUT/f'{name}.json',rows);csv_write(OUT/f'{name}.csv',rows)
    figures(summaries,details,spac);report(summaries,requests,details,spac)
    check_frozen()
    write(OUT/'input_manifest.json',dict(sorted(INPUTS.items())))
    audit=dict(ok=True,created_at_utc=datetime.now(timezone.utc).isoformat(),formal_cells=54,formal_requests=4320,
        valid_requests=4320,smoke_excluded=True,smoke_cells=54,smoke_requests=108,
        kt_including_capture_fallback_requests=fallbacks,summary_matches_original=True,
        frozen_input_checks_passed=True,performance_anomalies_retained=['deepseek/three_dataset/nano/T64'],
        inference_reruns=0,input_files_hashed=len(INPUTS),organizer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    write(OUT/'audit.json',audit)
    print(json.dumps(audit,ensure_ascii=False),flush=True)

if __name__=='__main__':main()
