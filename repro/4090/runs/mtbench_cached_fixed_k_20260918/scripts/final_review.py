"""Independent final review of saved raw records; performs no inference."""
import json,re,csv,statistics,datetime
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(p.read_text())
reqs=read(ROOT/'metadata/requests_cached.json');ids=[r['request_id'] for r in reqs]
rows=read(ROOT/'summary.json');assert len(rows)==25
rounds=tails=0
for row in rows:
 b,k=row['budget_gib'],row['k'];d=ROOT/'main'/f'B{b}'/f'K{k}'
 assert re.findall(r'^REQUEST (\d+) ',(d/'worker.log').read_text(),re.M)==ids
 vals=[]
 for req in reqs:
  p=d/req['request_id'];result=read(p/'result.json');native=read(p/'native.json');profile=read(p/'profile.json');drafts=read(p/'draft_lengths.json')
  traces=profile['spec_step_traces'];assert len(traces)==len(drafts)==native['decode_steps']
  assert len(native['generated_token_ids'])==result['generated_tokens']==native['generated_output_tokens']
  assert abs(native['decode_sec']*1000-result['decode_time_ms'])<1e-9
  assert abs(native['tpot_ms']-result['tpot_ms'])<1e-9
  assert result['config_sha256']==__import__('hashlib').sha256(json.dumps(read(d/'requested_config.json'),sort_keys=True).encode()).hexdigest()
  for trace,saved in zip(traces,drafts):
   seq=trace['sequences'][0];expected=min(k,max(0,seq['remaining_before']-1))
   assert trace['draft_stop_policy']=='none'
   assert seq['max_tokens']==512 and seq['remaining_before']==512-seq['completion_before']
   assert trace['draft_steps']==trace['draft_steps_actual']==seq['drafted_tokens']==saved['drafted']==expected
   rounds+=1;tails+=expected<k
  vals.append(result['tpot_ms'])
 assert abs(statistics.mean(vals)-row['tpot_ms'])<1e-9
 memory=[json.loads(line)['used_bytes'] for line in (d/'gpu_memory.jsonl').read_text().splitlines()]
 assert max(memory)==read(d/'gpu_memory_summary.json')['peak_bytes']
 assert abs(max(memory)/2**30-row['peak_gib'])<1e-9
assert not list((ROOT/'main').glob('B*/K*/error.txt'))
review=dict(groups=25,requests=1000,draft_rounds=rounds,tail_rounds=tails,normal_rounds=rounds-tails,issues=[],request_order_verified_from_logs=True,raw_profiles_and_native_timing_verified=True,memory_samples_verified=True)
(ROOT/'final_review.json').write_text(json.dumps(review,indent=2)+'\n')
best=[]
for b in [12,15,18,21,24]:
 group=[s for s in rows if s['budget_gib']==b];s=min(group,key=lambda s:s['tpot_ms'])
 best.append(dict(budget_gib=b,best_fixed_k=s['k'],fixed_tpot_ms=s['tpot_ms'],dynamic_tpot_ms=s['dynamic_k_tpot_ms'],fixed_vs_dynamic_percent=(s['tpot_ms']/s['dynamic_k_tpot_ms']-1)*100,cache_slots=s['cache_slots'],cache_ratio=s['cache_ratio'],min_peak_gib=min(x['peak_gib'] for x in group),max_peak_gib=max(x['peak_gib'] for x in group)))
with (ROOT/'best_k.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=list(best[0]));w.writeheader();w.writerows(best)
status=read(ROOT/'status.json');stamp=datetime.datetime.fromtimestamp(status['updated_at'],datetime.timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')
p=ROOT/'REPORT.md';text=p.read_text();marker='\n## 完成复核与结果解读\n';text=text.split(marker)[0]
lines=[marker,f'实验于 {stamp} 完成。25组均为40条相同请求，顺序、提示词、种子和采样参数一致；正式阶段无OOM、无重测、无容量调整，未运行其他推理系统。',f'独立复核原始profile、native计时、请求日志与显存采样：{rounds:,}轮draft中，{rounds-tails:,}轮等于指定K，{tails:,}轮缩短全部符合剩余输出预算；0项问题。','', '|预算 GiB|最优固定 K|固定 TPOT|旧动态 TPOT|固定相对动态差异|','|---:|---:|---:|---:|---:|']
for s in best:lines.append(f"|{s['budget_gib']}|{s['best_fixed_k']}|{s['fixed_tpot_ms']:.3f}|{s['dynamic_tpot_ms']:.3f}|{s['fixed_vs_dynamic_percent']:+.2f}%|")
lines+=['','差异定义为(固定/动态−1)，负值表示固定K的TPOT更低。12/15/18 GiB档K=2最低，21/24 GiB档K=3最低；这些是本次候选K中的观测最优值。12 GiB档K=8比K=2慢58.25%，较大K在低缓存容量下的代价更明显。24 GiB档K=3与K=2仅相差约0.50%，不据此声称稳定优劣。','动态K相对每档事后选出的最优固定K，TPOT差异在约4%以内。两批结果来自不同日期，且每组只测一次；因此不报告统计显著性，也不把小差异解释为稳定性能优势。','最高容量启动验证峰值23.922 GiB；正式组峰值均在对应预算内，NVML采样峰值不代表连续测量的绝对最大值。','', '[最优K及相对差异CSV](best_k.csv) · [独立原始记录复核](final_review.json) · [矢量图SVG](tpot_by_budget.svg) · [PDF](tpot_by_budget.pdf)']
p.write_text(text+'\n'.join(lines)+'\n')
print(json.dumps(dict(review=review,best=best),indent=2))
