#!/usr/bin/env python3
"""Create an immutable snapshot of current valid benchmark results."""
import argparse,csv,json,math,statistics,time
from datetime import datetime,timezone
from pathlib import Path

NAMES=['hybrimoe','mixtral_offloading','moe_infinity']
EXPECTED={'mt_bench':80,'humaneval':164,'mmlu_pro':70}
def read_rows(p):
    if not p.exists():return []
    for _ in range(5):
        try:
            text=p.read_text(); out=[json.loads(x) for x in text.splitlines() if x.strip()]
            if out:return out
        except json.JSONDecodeError:pass
        time.sleep(.05)
    return []
def number(x):return isinstance(x,(int,float)) and math.isfinite(x)
def avg(xs):return statistics.mean(xs) if xs else None
def pct(xs,q):
    if not xs:return None
    s=sorted(xs);i=(len(s)-1)*q;lo=int(i);hi=min(lo+1,len(s)-1)
    return s[lo]+(s[hi]-s[lo])*(i-lo)
def csvout(p,rows):
    with p.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def fmt(x):return '—' if x is None else f'{x:.2f}'

def main():
    p=argparse.ArgumentParser();p.add_argument('--run-dir',type=Path,required=True);a=p.parse_args()
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ');out=a.run_dir/'summaries'/stamp;out.mkdir(parents=True)
    datasets={}; summaries=[];records=[];issues=[]
    for n in NAMES:
        for d,total in EXPECTED.items():
            source=a.run_dir/n/'datasets'/d;rs=read_rows(source/'results.jsonl');datasets[n,d]=rs
            if len({x['sample_id'] for x in rs})!=len(rs):raise RuntimeError('Duplicate sample IDs')
            if d=='mmlu_pro' and (source/'run_config.json').exists():
                cfg=json.loads((source/'run_config.json').read_text())
                assert cfg['mmlu_split']=='validation',source
            valid=[x for x in rs if x.get('ok') and number(x.get('tpot_ms'))]
            vals=[x['tpot_ms'] for x in valid]
            lens=[x['generated_tokens'] for x in valid]
            row=dict(baseline=n,dataset=d,completed=len(rs),expected=total,valid_timing=len(valid),failed_records=sum(not x.get('ok') for x in rs),
                     coverage='complete' if len(rs)==total else 'partial' if rs else 'pending_or_previous_failure',
                     tpot_mean_ms=avg(vals),tpot_median_ms=pct(vals,.5),tpot_p95_ms=pct(vals,.95),
                     ttft_mean_ms=avg([x['first_token_ms'] for x in valid if number(x.get('first_token_ms'))]),
                     output_tokens_mean=avg(lens),output_tokens_total=sum(lens),at_512=sum(x==512 for x in lens),below_512=sum(x<512 for x in lens),
                     measured_request_seconds=sum(x.get('generation_seconds',0) for x in valid),
                     tpot_basis=';'.join(sorted({x.get('tpot_basis','') for x in valid})))
            summaries.append(row)
            for x in rs:records.append(dict(baseline=n,dataset=d,**{k:x.get(k) for k in ['sample_id','source_index','ok','prompt_tokens','generated_tokens','tpot_ms','first_token_ms','generation_seconds','tpot_basis','raw_log','error']}))
            if rs:
                (out/f'{n}_{d}_results.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in rs))
            for filename in ['run_config.json','resources.json','resource_health.json']:
                if (source/filename).exists():(out/f'{n}_{d}_{filename}').write_bytes((source/filename).read_bytes())
    paired=[]
    for d in EXPECTED:
        maps={n:{x['sample_id']:x for x in datasets[n,d] if x.get('ok')} for n in NAMES}
        ids=set.intersection(*(set(x) for x in maps.values()))
        if not ids:continue
        equal=sum(len({maps[n][i]['prompt_tokens'] for n in NAMES})==1 for i in ids)
        for n in NAMES:
            paired.append(dict(dataset=d,baseline=n,common_sample_count=len(ids),identical_prompt_token_count=equal,
                mean_tpot_ms=avg([maps[n][i]['tpot_ms'] for i in ids]),mean_output_tokens=avg([maps[n][i]['generated_tokens'] for i in ids])))
    excluded=[]
    for n in NAMES:
        path=a.run_dir/'excluded_test_split'/n/'mmlu_pro/results.jsonl'
        excluded.append(dict(baseline=n,dataset='mmlu_pro_test',records=len(read_rows(path)),reason='wrong split; excluded'))
    failed_path=a.run_dir/'excluded_test_split/moe_infinity/original_suite_status.json'
    if failed_path.exists():
        for r in json.loads(failed_path.read_text())['runs']:
            if r.get('return_code',0) not in [0,None]:issues.append(dict(baseline='moe_infinity',dataset=r['dataset'],return_code=r['return_code'],status='recovered' if len(datasets['moe_infinity',r['dataset']]) == EXPECTED[r['dataset']] else 'prior attempt failed; queued for retry'))
    csvout(out/'summary.csv',summaries);csvout(out/'records.csv',records);csvout(out/'excluded.csv',excluded)
    if paired:csvout(out/'common_samples.csv',paired)
    payload=dict(snapshot_utc=stamp,source=str(a.run_dir),summary=summaries,common_samples=paired,excluded=excluded,prior_failures=issues)
    (out/'summary.json').write_text(json.dumps(payload,indent=2)+'\n')
    lines=[f'# DeepSeek-V2-Lite 已有实验结果快照\n\n截止 UTC {stamp}。后台任务继续运行，本目录为独立快照。',
        '\n## 当前有效数据集结果\n\nTPOT 为每请求 TPOT 的算术平均/中位数/P95；仅统计有效计时记录。完整与部分结果分开标识。ok 表示请求和计时成功，不代表答案正确。',
        '| Baseline | 数据集 | 已完成/应有 | 覆盖 | TPOT 均值 ms | 中位数 ms | P95 ms | TTFT 均值 ms | 平均输出 tokens | 达512条数 |',
        '|---|---|---:|---|---:|---:|---:|---:|---:|---:|']
    for x in summaries:lines.append(f"| {x['baseline']} | {x['dataset']} | {x['completed']}/{x['expected']} | {x['coverage']} | {fmt(x['tpot_mean_ms'])} | {fmt(x['tpot_median_ms'])} | {fmt(x['tpot_p95_ms'])} | {fmt(x['ttft_mean_ms'])} | {fmt(x['output_tokens_mean'])} | {x['at_512']} |")
    lines += ['\n## 口径与可比性\n',
      '- 模型 DeepSeek-V2-Lite base；batch=1；greedy；raw prompt；自然停止，最多512 tokens；总上下文预算4096。MMLU-Pro 为 validation 70条，MT-Bench 为80题首轮，HumanEval为164题。',
      '- HybriMoE 是已适配的 CPU 路由专家变体，不是完整论文方法：GPU BF16、CPU专家 F16权重/BF16接口。此处没有使用撤回的4-bit草稿。',
      '- HybriMoE TPOT 仅统计 CUDA Graph replay；其他两者为首token后的decode。不得称为完全相同计时口径。',
      '- 三个baseline并行启动，各自独立推进；部分数据集发生在其他baseline加载/不同数据集阶段，不能视为逐题同步的严格并发对照实验。',
      '- 已观察到相同原始题目的prompt token数不一致（首个MT-Bench：HybriMoE/MoE-Infinity=24，Mixtral=23），表明tokenizer/特殊token处理尚未完全对齐。输出也不同；当前仅能比较各自现有适配的性能，不能声称数值等价或准确率相同。',
      '- below_512仅表示未达到长度上限；不能仅凭长度确认每条请求的具体停止原因。全量任务未运行答案评分，不报告MMLU准确率、MT-Bench质量分或HumanEval全量pass@1。',
      '\n资源：HybriMoE GPU2/CPU64–95/NUMA1；Mixtral GPU0/CPU0–31/NUMA0；MoE-Infinity GPU1/CPU32–63/NUMA0。均16计算线程，绑定NUMA内存。',
      '\n## 相同样本集合（仅阶段性参考）\n\n使用三者均已有有效记录的sample_id交集，详见 common_samples.csv。它只统一题目集合，并未统一token序列、输出长度或执行时刻。',
      '\n## 排除与失败记录\n']
    for x in excluded:lines.append(f"- {x['baseline']}：错误MMLU-Pro test结果 {x['records']} 条，完全排除。")
    for x in issues:lines.append(f"- {x['baseline']}/{x['dataset']}此前进程退出码{x['return_code']}（SIGSEGV），历史失败状态：{x['status']}；本次有效结果仅统计恢复后的记录。")
    lines += ['\n## 历史单请求实验（不混入本次512-token统计）\n',
       '| Baseline | 旧DeepSeek TPOT | 旧Qwen TPOT | 同资源串行DeepSeek | 同资源并行DeepSeek |\n|---|---:|---:|---:|---:|']
    acceptance=json.loads(Path('/home/linke/benchmark_outputs/deepseek_baselines_20260909/acceptance/acceptance.json').read_text())
    comparison=json.loads(Path('/home/linke/benchmark_outputs/deepseek_parallel_20260909/comparison.json').read_text())['rows']
    for n in NAMES:
        x=next(x for x in acceptance if x['baseline']==n);y=next(x for x in comparison if x['baseline']==n)
        lines.append(f"| {n} | {x['deepseek_tpot_ms']:.2f} | {x['qwen_tpot_ms']:.2f} | {y['serial_tpot_ms']:.2f} | {y['parallel_tpot_ms']:.2f} |")
    lines+=['\n单位ms/token。历史请求上限64，DeepSeek目标函数经提取后通过HumanEval/0原始测试；不代表完整输出必然未截断。旧HybriMoE基准与后续NUMA绑定不同，不可把36→24ms解释为并发带来的提升。单请求并发重叠不覆盖整个decode，不能据此推断持续并发无影响。',
      '\n文件：summary.csv汇总；records.csv逐请求指标；*_results.jsonl原始输出快照；summary.json含排除/失败记录。未修改原始结果。']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print(out);print(json.dumps(summaries,indent=2))
if __name__=='__main__':main()
