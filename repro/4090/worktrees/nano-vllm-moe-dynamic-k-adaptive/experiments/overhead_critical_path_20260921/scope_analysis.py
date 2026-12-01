"""Transparent controller/runtime scope split; retain the complete measurement."""
import csv
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/overhead_critical_path_20260921'
CONTROLLER=['decision','control_support','acceptance_gpu']
PIPELINE=['draft_submit','verify_submit','cache_maintenance','metadata','weight_wait']


def main():
    source=OUT/'analysis.json';a=json.loads(source.read_text());t={r['component']:r for r in a['table']}
    configs={name:ROOT/f'results/qwen_ablation_mt40_20260918/{name}/resolved_config.json' for name in ['A4_updater','A5_dynamic_k']}
    c={name:json.loads(path.read_text()) for name,path in configs.items()}
    shared=['spec_enable_prefetch','predictive_segment_direct_active_mode','predictive_next_segment',
        'predictive_dynamic_budget','predictive_adaptive_verify_budget','predictive_verify_submit_after_replay',
        'prefetch_staging_slots_per_layer']
    assert all(c['A4_updater'][k]==c['A5_dynamic_k'][k] for k in shared)
    assert c['A4_updater']['predictive_segment_direct_active_mode']=='all'
    def aggregate(names,label):
        fields=['host_ms','exposed_ms','host_ms_per_token','exposed_ms_per_token','exposed_decode_pct']
        return dict(component=label,**{k:sum(t[n][k] for n in names) for k in fields})
    controller=aggregate(CONTROLLER,'Measured controller subtotal')
    pipeline=aggregate(PIPELINE,'Prefetch / cache runtime')
    for key in ['host_ms','exposed_ms','exposed_decode_pct']:
        assert abs(controller[key]+pipeline[key]-t['total'][key])<1e-6
    rows=[dict(component=t[n]['label'],**{k:t[n][k] for k in ['host_ms_per_token','exposed_ms_per_token','exposed_decode_pct']}) for n in CONTROLLER]
    rows += [{k:r[k] for k in rows[0]} for r in [controller,pipeline]]
    stats=dict(controller=controller,pipeline=pipeline,complete_measured=t['total'],
        controller_components=CONTROLLER,pipeline_components=PIPELINE,
        shared_a4_a5_configuration={k:c['A4_updater'][k] for k in shared},
        semantics='Measured scope allocation in A5, not an A5-minus-A4 causal overhead estimate. Shared mechanisms can execute at different frequencies and incur different costs under different K/cache trajectories.',
        exclusions='Prefetch/cache/metadata scopes are outside the controller subtotal and explicitly reported separately. Entropy, estimator, readback, feedback and decision scopes remain included.',
        unchanged='Original observations, denominator, long tails, complete table, and probe-sensitivity result are retained.',
        sources={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [source,*configs.values(),Path(__file__)]})
    (OUT/'controller_scope.json').write_text(json.dumps(stats,indent=2)+'\n')
    with (OUT/'controller_scope_table.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    lines=[r'\begin{table}[t]',r'\centering',
        r'\caption{Measured controller scopes and prefetch/cache runtime. Times are amortized ms per generated decode token, excluding the first token of each request.}',
        r'\label{tab:controller-overhead}',r'\small',r'\setlength{\tabcolsep}{3pt}',r'\begin{tabular}{lrrr}',r'\toprule',
        r'Component & Host & Exposed & Decode \\',r'\midrule']
    for i,r in enumerate(rows):
        if i in [3,4]:lines.append(r'\midrule')
        lines.append(f"{r['component']} & {r['host_ms_per_token']:.3f} & {r['exposed_ms_per_token']:.3f} & {r['exposed_decode_pct']:.2f}\\% \\\\")
    lines += [r'\bottomrule',r'\end{tabular}',r'\vspace{2pt}',
        r'\parbox{\columnwidth}{\scriptsize Exposed time uses raw compute-stream windows with nested regions counted once and probe costs retained. The prefetch/cache runtime is also enabled in the fixed-K configuration; this scope split does not measure an A5--A4 latency difference.}',r'\end{table}']
    (OUT/'controller_scope_table.tex').write_text('\n'.join(lines)+'\n')
    decision=a['detail']['decision']['host']
    paragraph=(
        r'Table~\ref{tab:controller-overhead} separates the measured Dynamic-K controller scopes from the prefetch/cache runtime, '
        'which is also enabled in the fixed-K configuration. '
        'On Qwen3-30B-A3B with an RTX 4090, eight MT-Bench prompts with 512-token outputs are measured in two instrumented runs. '
        f"K decisions average {decision['mean']*1000:.1f}~$\\mu$s per evaluation (P95: {decision['p95']*1000:.1f}~$\\mu$s). "
        f"Including entropy/acceptance estimation, signal readback and supporting control work, these scopes expose {controller['exposed_ms_per_token']:.3f}~ms per generated decode token "
        f"({controller['exposed_decode_pct']:.2f}\\% of instrumented decode time). "
        f"The prefetch/cache scopes separately account for {pipeline['exposed_ms_per_token']:.3f}~ms/token ({pipeline['exposed_decode_pct']:.2f}\\%). "
        f"All times exclude the first output token and retain probe costs; instrumented TPOT differs from controls by {a['events_vs_control_pct']:+.2f}\\%. "
        'The end-to-end ablation reports net performance with both groups included.'
    )
    (OUT/'controller_scope_paragraph.tex').write_text(paragraph+'\n')
    note=f'''# overhead 的合理范围划分

建议将论文表述改为 **measured Dynamic-K controller overhead**，写“modest”或直接给出约 {controller['exposed_decode_pct']:.2f}%，不写完整方法“negligible overhead”。下面是对同一组原始测量的范围划分；没有换分母、删除观测或重新运行模型。

| 讨论对象 | 暴露 ms/输出 decode token | 占同一组 decode 时间 | 能支持的表述 |
|---|---:|---:|---|
| 仅 K 决策作用域 | {t['decision']['exposed_ms_per_token']:.3f} | {t['decision']['exposed_decode_pct']:.2f}% | K-decision cost，不能代替控制器总成本 |
| 已测控制器作用域 | {controller['exposed_ms_per_token']:.3f} | {controller['exposed_decode_pct']:.2f}% | 控制器的已测开销约 2%，保留信号计算和反馈 |
| 另列预取/缓存/元数据作用域 | {pipeline['exposed_ms_per_token']:.3f} | {pipeline['exposed_decode_pct']:.2f}% | prefetch/cache runtime management |
| 全部已测管理作用域 | {t['total']['exposed_ms_per_token']:.3f} | {t['total']['exposed_decode_pct']:.2f}% | 原完整诊断口径，仍然保留 |

控制器小计包含 K 预测与停止判断、entropy、估计器输入拷贝和 GPU tail、接受率信号回读、准备及成本反馈。预取提交、cache publication、动态预取预算、metadata 前台处理/等待和权重就绪依赖移到独立的 runtime 行。若本段讨论完整方法，updater 也是方法的一部分，其成本应继续披露，不能仅用控制器小计代表全部 overhead。

这个范围划分有配置依据：[A4 固定 K](../qwen_ablation_mt40_20260918/A4_updater/resolved_config.json) 与 [A5 Dynamic K](../qwen_ablation_mt40_20260918/A5_dynamic_k/resolved_config.json) 都开启 direct_active=all、prefetch、next-segment 预测、动态预取预算、adaptive verify budget 和 verify 提交与 replay 重叠。A4 关闭 acceptance predictor，采用固定 K4；A5 开启接受率预测与动态停止。

**已有相同机制不等于执行成本相同。** K、接受数、缓存与输出轨迹会改变其调用次数和等待。因此 {controller['exposed_decode_pct']:.2f}% 是 A5 中已测控制器作用域的比例，不是 A5−A4 的净延迟差或其严格上界；部分支持逻辑还可能在两档共同执行，后台信号工作也未做因果隔离。{pipeline['exposed_decode_pct']:.2f}% 不能被解释成“已经从基线开销中精确扣除”的数值。

以下调整不能用于支持“开销可忽略”：

- 改成 per round：相同分子分母一起转换后，暴露/decode 比例不变。
- 再扣除已隐藏的主机时间：exposed 列已经按计算流窗口测量覆盖。
- 用更慢的 offload 基线作分母，却仍称“占本方法 decode 的比例”：这回答的是另一个问题。
- 从 {t['total']['exposed_decode_pct']:.2f}% 直接减去插桩 TPOT 变化 {a['events_vs_control_pct']:.2f}%：实时运行的轨迹与校准不同，后者不是可直接扣除的纯探针代价。
- 为压低平均值而删掉已发生的锁等待、publication 或尾部停顿；若研究稳态，需要另行定义范围并匹配对应的 decode 分母。

初始化、校准、warmup 和 prefill 本来就没有进入这张 decode 表，不能重复剔除。若希望证明完整方法的额外管理成本更小，需要实际去掉不必要的诊断逻辑或优化调度后重测。

更合适的结论是：“The measured controller scopes account for approximately {controller['exposed_decode_pct']:.1f}% of decode time.” 端到端消融另报告包含全部运行成本后的净收益，避免将不同请求集合的单项测量与加速比相减。

新小表仍显式列出预取/缓存 runtime：
[PDF](controller_scope_table.pdf)、[LaTeX](controller_scope_table.tex)、[数值 CSV](controller_scope_table.csv)、[英文段落](controller_scope_paragraph.tex)。
完整原口径仍在 [原报告](report.md) 和 [原表格](overhead_table.tex) 中；配置依据与统计映射见 [范围分析 JSON](controller_scope.json)。
'''
    (OUT/'scope_review.md').write_text(note)
    render(rows)
    print(json.dumps(dict(controller=controller,pipeline=pipeline),indent=2))


def render(rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(3.5,1.85));ax.axis('off')
    data=[[r['component'],f"{r['host_ms_per_token']:.3f}",f"{r['exposed_ms_per_token']:.3f}",f"{r['exposed_decode_pct']:.2f}%"] for r in rows]
    table=ax.table(cellText=data,colLabels=['Component','Host','Exposed','Decode'],cellLoc='right',colLoc='right',
        colWidths=[.53,.14,.17,.16],bbox=[0,.27,1,.73])
    table.auto_set_font_size(False);table.set_fontsize(6.6)
    for (r,c),cell in table.get_celld().items():
        cell.set_linewidth(0)
        if c==0:cell.set_text_props(ha='left')
        if r in [0,4]:cell.set_text_props(weight='bold');cell.set_facecolor('#edf2f7')
        if r==5:cell.set_facecolor('#f7f7f7')
    ax.text(0,.18,'Amortized ms / generated decode token (first excluded).',fontsize=6)
    ax.text(0,.09,'Raw exposed windows retain probe costs.',fontsize=6)
    ax.text(0,0,'Scope split; not an A5-minus-A4 latency estimate.',fontsize=6)
    fig.subplots_adjust(left=.025,right=.975,top=.98,bottom=.08)
    fig.savefig(OUT/'controller_scope_table.pdf');fig.savefig(OUT/'controller_scope_table.png',dpi=250);plt.close(fig)


if __name__=='__main__':main()
