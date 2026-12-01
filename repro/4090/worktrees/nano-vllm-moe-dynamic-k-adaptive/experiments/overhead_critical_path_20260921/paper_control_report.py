"""Generate a paper-facing report of the selected, measured control scopes."""
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path

from accounting import exclusive,percentiles

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/overhead_critical_path_20260921'
CONTROL_NAMES={'decision','request_state','round_setup','step_prepare','signal_processing',
    'cost_feedback','acceptance_readback','entropy_gpu','estimator_input','acceptance_gpu'}
PREFETCH_NAMES={'draft_submit','verify_submit','budget_prepare'}
LABELS={'dynamic_k':'Dynamic K','prefetch':'Prefetch control','metadata':'Metadata dispatch','total':'Listed control subtotal'}


def main():
    source=OUT/'analysis.json';a=json.loads(source.read_text());tokens=a['decode_tokens'];decode=a['decode_ms']
    totals={g:dict(host_ms=0.,exposed_ms=0.,count=0) for g in ['dynamic_k','prefetch','metadata']}
    details=defaultdict(lambda:dict(host=[],exposed=[]))
    omitted=defaultdict(lambda:dict(host_ms=0.,exposed_ms=0.,count=0))
    inputs=[source,Path(__file__),Path(__file__).with_name('accounting.py')]
    outer_metadata_count=0
    for case in ['1_events','2_events']:
        for path in sorted((OUT/'complete'/case).glob('intervals_*.json')):
            inputs.append(path);entries=json.loads(path.read_text());ids={e['id']:e for e in entries}
            # Both wrappers share the tag metadata_enqueue. The outer draft
            # wrapper owns host-buffer acquisition and offload preparation;
            # its child is the actual _enqueue_prefetch_metadata task dispatch.
            outer={e['parent'] for e in entries if e['name']=='metadata_enqueue'
                and e['parent'] is not None and ids[e['parent']]['name']=='metadata_enqueue'}
            outer_metadata_count+=len(outer)
            for e in exclusive(entries):
                name=e['name']
                group=('dynamic_k' if name in CONTROL_NAMES else 'prefetch' if name in PREFETCH_NAMES
                    else 'metadata' if name=='metadata_enqueue' and e['id'] not in outer else None)
                target=totals[group] if group else omitted[name]
                target['host_ms']+=e['host_exclusive_ms'];target['exposed_ms']+=e['exposed_raw_ms'];target['count']+=1
                if group:
                    key='metadata_task_enqueue' if group=='metadata' else name
                    details[key]['host'].append(e['host_exclusive_ms']);details[key]['exposed'].append(e['exposed_raw_ms'])
    # Four captured draft segments per evaluation, one verify dispatch/round.
    assert outer_metadata_count==4*a['drafted']
    assert totals['metadata']['count']==4*a['drafted']+a['rounds']
    assert set(CONTROL_NAMES)|set(PREFETCH_NAMES)<=set(details)
    for key in ['host_ms','exposed_ms']:
        measured=sum(r[key] for r in totals.values());outside=sum(r[key] for r in omitted.values())
        assert abs(measured+outside-a['table'][-1][key])<1e-6
    totals['total']={k:sum(t[k] for t in totals.values()) for k in ['host_ms','exposed_ms','count']}
    rows=[dict(component=g,label=LABELS[g],**v,host_ms_per_token=v['host_ms']/tokens,
        exposed_ms_per_token=v['exposed_ms']/tokens,exposed_decode_pct=v['exposed_ms']/decode*100) for g,v in totals.items()]
    detail={k:{m:percentiles(v) for m,v in values.items()} for k,values in details.items()}
    stats=dict(requests=a['measured_requests'],rounds=a['rounds'],draft_evaluations=a['drafted'],
        output_decode_tokens=tokens,decode_ms=decode,table=rows,detail=detail,
        selection=dict(dynamic_k=sorted(CONTROL_NAMES),prefetch=sorted(PREFETCH_NAMES),
            metadata='Leaf metadata_enqueue only: task registration/queue submission; outer draft offload wrapper excluded.'),
        outside_selected_scope=omitted,outer_metadata_wrappers=outer_metadata_count,
        normalization='Cumulative exclusive scope times / 8176 generated decode tokens; first output token of each request excluded.',
        exposure='Raw compute-stream windows retaining probe costs; excludes separately tagged child scopes.',
        sources={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs})
    (OUT/'paper_control_overhead.json').write_text(json.dumps(stats,indent=2)+'\n')
    with (OUT/'paper_control_overhead.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    render_report(a,rows,detail)
    render_table(rows)
    print(json.dumps(rows,indent=2))


def render_report(a,rows,detail):
    t={r['component']:r for r in rows};d=t['dynamic_k'];p=t['prefetch'];m=t['metadata'];total=t['total']
    decision=detail['decision']['host'];meta=detail['metadata_task_enqueue']['host']
    pref_detail={n:detail[n]['exposed']['mean']*detail[n]['exposed']['count']/a['decode_tokens'] for n in PREFETCH_NAMES}
    paragraph=(
        r'\paragraph{Control overhead.} '
        'We measure online control costs for Dynamic K, prefetch scheduling, and metadata task dispatch '
        'on Qwen3-30B-A3B with an RTX 4090, using eight MT-Bench prompts with 512-token outputs in two instrumented runs. '
        f"K decisions average {decision['mean']*1000:.1f}~$\\mu$s per evaluation (P95: {decision['p95']*1000:.1f}~$\\mu$s). "
        f"Including signal estimation, readback, and feedback, the measured Dynamic-K scopes expose {d['exposed_ms_per_token']:.3f}~ms per generated decode token ({d['exposed_decode_pct']:.2f}\\% of decode time). "
        f"Prefetch candidate selection, budget preparation, and submission take {p['host_ms_per_token']:.3f}~ms/token of host time, with {p['exposed_ms_per_token']:.3f}~ms/token exposed. "
        f"Metadata task dispatch exposes {m['exposed_ms_per_token']:.3f}~ms/token. "
        f"The listed control scopes total {total['exposed_ms_per_token']:.3f}~ms/token ({total['exposed_decode_pct']:.2f}\\% of instrumented decode time). "
        'Times are amortized over generated decode tokens, excluding each request\'s first token; raw exposed windows retain probe costs.'
    )
    (OUT/'paper_control_paragraph.tex').write_text(paragraph+'\n')
    table=['| 控制项 | 主机时间（ms/token） | 暴露窗口（ms/token） | 占 decode |','|---|---:|---:|---:|']
    names=['Dynamic K','Prefetch 调度','Metadata 任务提交','所列控制项合计']
    for name,r in zip(names,rows):table.append(f"| {name} | {r['host_ms_per_token']:.3f} | {r['exposed_ms_per_token']:.3f} | {r['exposed_decode_pct']:.2f}% |")
    report=f'''# 在线控制开销

我们评估 Dynamic K、prefetch 调度和 metadata 任务提交的在线控制成本。实验采用 Qwen3-30B-A3B、单张 RTX 4090、batch size 1 和 direct-active 配置，对 8 个 MT-Bench 请求进行两次计时运行，每个请求生成 512 个 token，共记录 {a['rounds']:,} 个 speculative rounds 和 {a['drafted']:,} 次 K 决策评估。

主机时间表示控制作用域的独占 wall time；暴露窗口表示这些作用域在计算流上的实际时间区间，内部嵌套调用只计一次。表中所有 ms/token 均按最终输出的 decode token 摊销，分母为 16×(512−1)={a['decode_tokens']:,}；百分比使用同一组插桩运行的 decode 时间。原始窗口保留计时探针成本。

{chr(10).join(table)}

**Dynamic K。** 控制范围包括 K 预测与停止判断，以及接受率信号计算、回读、状态准备和成本反馈。K 决策单次平均耗时 {decision['mean']*1000:.1f} μs，P95 为 {decision['p95']*1000:.1f} μs；包含上述支持步骤后，主机成本为 {d['host_ms_per_token']:.3f} ms/token，暴露窗口为 {d['exposed_ms_per_token']:.3f} ms/token，占 decode 时间的 {d['exposed_decode_pct']:.2f}%。

**Prefetch。** 控制范围包括候选选择、准入与预算判断、segment 边界调度和异步传输提交。主机累计时间为 {p['host_ms_per_token']:.3f} ms/token，暴露窗口为 {p['exposed_ms_per_token']:.3f} ms/token。其中 draft 提交、verify 提交和预算准备的暴露窗口分别为 {pref_detail['draft_submit']:.3f}、{pref_detail['verify_submit']:.3f} 和 {pref_detail['budget_prepare']:.3f} ms/token。Verify 在当前计算图提交后执行预取调度，提供了较充分的计算重叠窗口；draft 提交仍是主要的前台控制成本之一。

**Metadata。** 控制范围限定为任务描述构造、队列状态登记和任务入队。共测得 {m['count']:,} 次任务提交，单次主机时间平均 {meta['mean']*1000:.2f} μs、P95 {meta['p95']*1000:.2f} μs。摊销后为 {m['host_ms_per_token']:.3f} ms/token，计算流上的原始窗口为 {m['exposed_ms_per_token']:.3f} ms/token，占 decode 的 {m['exposed_decode_pct']:.2f}%。

所列控制作用域合计暴露 {total['exposed_ms_per_token']:.3f} ms/token，占插桩 decode 时间的 {total['exposed_decode_pct']:.2f}%。其中，prefetch 调度和 Dynamic K 是主要组成，metadata 任务提交的占比较小。

## 论文英文段落

{paragraph}

## 配套文件

[单栏表格 PDF](results/overhead_critical_path_20260921/paper_control_overhead.pdf) · [表格 LaTeX](results/overhead_critical_path_20260921/paper_control_overhead.tex) · [英文段落 LaTeX](results/overhead_critical_path_20260921/paper_control_paragraph.tex) · [精确数值与计时映射](results/overhead_critical_path_20260921/paper_control_overhead.json)
'''
    (ROOT/'overhead_report.md').write_text(report)


def render_table(rows):
    lines=[r'\begin{table}[t]',r'\centering',
        r'\caption{Online control overhead. Times are amortized ms per generated decode token, excluding the first token of each request.}',
        r'\label{tab:control-overhead}',r'\small',r'\setlength{\tabcolsep}{3pt}',r'\begin{tabular}{lrrr}',r'\toprule',
        r'Control scope & Host & Exposed & Decode \\',r'\midrule']
    for r in rows:
        if r['component']=='total':lines.append(r'\midrule')
        lines.append(f"{r['label']} & {r['host_ms_per_token']:.3f} & {r['exposed_ms_per_token']:.3f} & {r['exposed_decode_pct']:.2f}\\% \\\\")
    lines += [r'\bottomrule',r'\end{tabular}',r'\vspace{2pt}',r'\parbox{\columnwidth}{\scriptsize Host times use exclusive foreground scopes. Exposed times use raw compute-stream windows with nested calls counted once and probe costs retained.}',r'\end{table}']
    (OUT/'paper_control_overhead.tex').write_text('\n'.join(lines)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(3.5,1.6));ax.axis('off')
    data=[[r['label'],f"{r['host_ms_per_token']:.3f}",f"{r['exposed_ms_per_token']:.3f}",f"{r['exposed_decode_pct']:.2f}%"] for r in rows]
    tb=ax.table(cellText=data,colLabels=['Control scope','Host','Exposed','Decode'],cellLoc='right',colLoc='right',
        colWidths=[.52,.15,.17,.16],bbox=[0,.28,1,.72])
    tb.auto_set_font_size(False);tb.set_fontsize(7)
    for (r,c),cell in tb.get_celld().items():
        cell.set_linewidth(0)
        if c==0:cell.set_text_props(ha='left')
        if r in [0,len(rows)]:cell.set_text_props(weight='bold');cell.set_facecolor('#edf2f7')
    ax.text(0,.15,'Amortized ms / generated decode token (first excluded).',fontsize=6)
    ax.text(0,.04,'Raw exposed windows; nested calls counted once.',fontsize=6)
    fig.subplots_adjust(left=.025,right=.975,top=.98,bottom=.03)
    fig.savefig(OUT/'paper_control_overhead.pdf');fig.savefig(OUT/'paper_control_overhead.png',dpi=250);plt.close(fig)


if __name__=='__main__':main()
