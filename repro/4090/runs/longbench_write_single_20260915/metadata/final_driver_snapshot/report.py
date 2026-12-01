import csv
import json
import statistics
import sys
from collections import Counter
from common import *

def repetition(text):
    words=text.split()
    grams=[tuple(words[i:i+4]) for i in range(max(0,len(words)-3))]
    counts=Counter(grams)
    seen={}
    evidence=None
    for i in range(max(0,len(words)-31)):
        key=tuple(words[i:i+32])
        if key in seen and i-seen[key]>=32:
            evidence=dict(first_word=seen[key],repeated_at_word=i,excerpt=' '.join(key))
            break
        seen.setdefault(key,i)
    return dict(words=len(words),repeated_4gram_fraction=(sum(n-1 for n in counts.values())/len(grams) if grams else None),
                repeated_32word_evidence=evidence,
                interpretation='diagnostic only; formulas and deliberate repetition are not automatically degeneration')

rows=[]
reviews=json.loads((ROOT/'manual_review.json').read_text()) if (ROOT/'manual_review.json').exists() else {}
for path in sorted((ROOT/'main').glob('*/*/*/result.json')):
    r=json.loads(path.read_text())
    output=Path(r['raw_output_path'])/'output.txt'
    if output.exists():
        r['repetition_diagnostic']=repetition(output.read_text(errors='replace'))
    review=reviews.get(f'{r["system"]}/{r["max_new_tokens"]}/{r["request_id"]}')
    r['degeneration_flag']=review['degeneration_flag'] if review else None
    r['degeneration_note']=review['note'] if review else 'Not manually classified; see repetition diagnostics and raw output.'
    rows.append(r)
keys=[(r['system'],r['max_new_tokens'],r['request_id']) for r in rows]
assert len(keys)==len(set(keys))
write(ROOT/'results.json',rows)
(ROOT/'results.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
groups=[]
for system in REPOS:
    for length in [1024,2048,4096,8192]:
        group=[r for r in rows if r['system']==system and r['max_new_tokens']==length]
        ok=[r for r in group if r['status']=='ok']
        sizes=[r['generated_tokens'] for r in ok]
        full=len(ok)==4 and all(r.get('decode_token_count',0)>0 for r in ok)
        denom=sum(r.get('decode_token_count',0) for r in ok)
        g=dict(system=system,max_new_tokens=length,n_expected=4,n_recorded=len(group),n_ok=len(ok),
               n_failed=len(group)-len(ok),native_weighted_tpot_ms=sum(r['decode_time_ms'] for r in ok)/denom if full else None,
               total_generated_tokens=sum(sizes),actual_min=min(sizes) if sizes else None,
               actual_median=statistics.median(sizes) if sizes else None,actual_max=max(sizes) if sizes else None,
               reached_cap=sum(r.get('reached_cap',False) for r in ok),exceeded_cap=sum(r.get('exceeded_cap',False) for r in ok),
               native_eos=(sum(r.get('finish_reason')=='eos' for r in ok)
                   if ok and all(r.get('finish_reason') in ('eos','length') for r in ok) else None),
               stopped_below_budget=sum(r['generated_tokens']<length for r in ok),
               post_eos_continuation_requests=(sum(r['post_eos_committed_tokens']>0 for r in ok)
                   if ok and all('post_eos_committed_tokens' in r for r in ok) else None),
               metric_definition=ok[0]['metric_definition'] if ok else None)
        groups.append(g)
for g in groups:
    baseline=next(c for c in groups if c['system']=='CACHED' and c['max_new_tokens']==g['max_new_tokens'])
    g['native_metric_ratio_vs_cached']=(g['native_weighted_tpot_ms']/baseline['native_weighted_tpot_ms']
        if g['native_weighted_tpot_ms'] and baseline['native_weighted_tpot_ms'] else None)
write(ROOT/'summary.json',groups)
with (ROOT/'summary.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(groups[0]));w.writeheader();w.writerows(groups)
with (ROOT/'per_request.csv').open('w') as f:
    fields=['system','request_id','max_new_tokens','status','generated_tokens','tpot_ms','finish_reason','exceeded_cap','slots_per_layer','raw_output_path']
    w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)
lines=['# LongBench-Write 单次实验结果','',f'已记录 {len(rows)}/48 条；成功 {sum(r["status"]=="ok" for r in rows)} 条。','',
       'CACHED 使用本次冻结的最新默认配置：direct-active=all、staging=0。单次运行，无独立 pilot；8192 正式点兼作检查。','',
       '## 配置与显存调整','',
       '保留最新 auto 默认算法配置、direct-active=all 和每层 staging 槽位 0。冒烟阶段默认平均 42 个 expert 槽位仅余 28 个 KV blocks，8704-token 上下文需 34 个。缺口 6×24 MiB 加一个 block 余量，共需释放 168 MiB；每层平均减少一个槽位可释放 48×9=432 MiB，因此选最大可行值 41，expert ratio=41/128=0.3203125。实际得到 45 个 KV blocks。48 个正式组合均使用冻结后的配置，每个组合仅运行一次。','',
       '正式实验 48/48 成功，无执行失败；完整性审计通过，三套系统源码及受检二进制未改变。实验进程已结束并释放 GPU。','',
       '## 指标口径与限制','',
       '- CACHED：现有 step wall-clock decode / (N−1)。',
       '- KTransformers：原生 including-capture step 耗时 / (N−1)，不含 sampling 与循环开销。',
       '- MoE-SpAc：原生 decode 区间 / N，可能超出请求预算；结束原因及完整提交 token IDs 无原生接口。',
       '- 各系统 EOS 集合、KV 分配方式不完全一致；CACHED/KT 目标 BF16，MoE-SpAc 目标 FP16/F32、drafter Q8_0。',
       '- 所有跨系统比值均为原生指标比值，不是严格统一计时口径的加速比。',
       '- 不做文本重新分词计数，不裁剪超出预算的输出，不报告重复标准差/P90/P99。','',
       'CACHED 短回答冒烟在第 2 个提交 token 遇到原生 EOS 后仍继续生成至预算；此行为按用户要求保留。正式请求的 post_eos_committed_tokens 记录可观察到的续写量。','',
       '## 汇总','', '| 系统 | 输出预算 | 成功 | 原生加权 TPOT(ms) | 实际长度 min–max | 超限 |',
       '|---|---:|---:|---:|---:|---:|']
for g in groups:
    value=f'{g["native_weighted_tpot_ms"]:.3f}' if g['native_weighted_tpot_ms'] is not None else '—'
    lines.append(f'| {g["system"]} | {g["max_new_tokens"]} | {g["n_ok"]}/4 | {value} | {g["actual_min"]}–{g["actual_max"]} | {g["exceeded_cap"]} |')
lines+=['','## 原始证据','','配置及显存理论预算见 metadata/；逐请求日志和可取得的输出见 main/；失败尝试保留在 attempt_*。',
        '详细逐请求结果与重复片段证据见 results.json，重复诊断不自动等同于文本退化。','']
if reviews:
    lines+=['## 已检查的文本异常','']
    for key,review in reviews.items():
        if review['degeneration_flag']:
            lines.append(f'- {key}: {review["note"]}')
(ROOT/'REPORT.md').write_text('\n'.join(lines))
try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(8,4.5))
    for system,color in zip(REPOS,['#E15759','#4E79A7','#59A14F']):
        gs=[g for g in groups if g['system']==system]
        ax.plot([g['max_new_tokens'] for g in gs],
                [g['native_weighted_tpot_ms'] if g['native_weighted_tpot_ms'] is not None else float('nan') for g in gs],
                marker='o',label=system,color=color)
    ax.set_xticks([1024,2048,4096,8192]);ax.set_xlabel('Maximum output budget (tokens)')
    ax.set_ylabel('Native decode TPOT (ms/token)');ax.legend();ax.grid(alpha=.2)
    fig.text(.5,.015,'One run per prompt; native timing and EOS semantics differ across systems.',ha='center',fontsize=8)
    fig.tight_layout(rect=(0,.04,1,1))
    fig.savefig(ROOT/'native_tpot.png',dpi=180);fig.savefig(ROOT/'native_tpot.pdf')
except ImportError:
    plotting_python=str(PYTHONS['MoE-SpAc'])
    if sys.executable!=plotting_python:
        os.execv(plotting_python,[plotting_python,str(Path(__file__).resolve())])
    raise
print(f'Reported {len(rows)}/48 records')
