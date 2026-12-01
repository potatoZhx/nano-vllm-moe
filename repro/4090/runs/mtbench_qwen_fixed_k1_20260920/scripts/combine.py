"""Validate the K=1 supplement against the original fixed-K run and combine saved results."""
import csv,json,re,statistics
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
BASE=Path('/home/linke/mtbench_cached_fixed_k_20260918')
def read(p):return json.loads(p.read_text())
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
def csvwrite(name,rows):
 with (ROOT/name).open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
 reqs=read(BASE/'metadata/requests_cached.json');assert reqs==read(ROOT/'metadata/requests_cached.json')
 ids=[r['request_id'] for r in reqs];rounds=tails=0
 new=read(ROOT/'summary.json');old=read(BASE/'summary.json');assert len(old)==25 and read(BASE/'final_review.json')['issues']==[]
 for row in new:
  b=row['budget_gib'];d=ROOT/'main'/f'B{b}'/'K1';baseline=BASE/'main'/f'B{b}'/'K2'
  requested=read(d/'requested_config.json');assert requested==dict(read(baseline/'requested_config.json'),max_draft_tokens=1)
  assert read(d/'request_order.json')==ids
  assert re.findall(r'^REQUEST (\d+) ',(d/'worker.log').read_text(),re.M)==ids
  cfg=read(d/'resolved_config.json');assert cfg['max_draft_tokens']==1 and cfg['draft_stop_policy']=='none' and not cfg['acceptance_predictor_enabled']
  assert cfg['num_kvcache_blocks']==25 and cfg['verify_cuda_graph_bucket_steps']==list(range(2,11))
  assert read(d/'actual_cache_allocation.json')==read(baseline/'actual_cache_allocation.json')
  assert read(d/'runtime_environment.json')==read(baseline/'runtime_environment.json')
  vals=[]
  for req in reqs:
   p=d/req['request_id'];r=read(p/'result.json');prior=read(baseline/req['request_id']/'result.json');native=read(p/'native.json')
   assert read(p/'prompt_token_ids.json')==req['prompt_token_ids']
   for key in ['seed','temperature','top_k','top_p','ignore_eos','max_new_tokens','input_tokens','expert_cache_slots','expert_cache_ratio','kv_blocks']:assert r[key]==prior[key]
   assert len(native['generated_token_ids'])==native['generated_output_tokens']==r['generated_tokens']
   assert abs(r['decode_time_ms']-native['decode_sec']*1000)<1e-9
   if r['generated_tokens']>1:assert abs(r['tpot_ms']-r['decode_time_ms']/(r['generated_tokens']-1))<1e-9;vals.append(r['tpot_ms'])
   else:assert r['tpot_ms'] is None
   traces=read(p/'profile.json')['spec_step_traces'];drafts=read(p/'draft_lengths.json')
   assert len(traces)==len(drafts)==native['decode_steps']
   for t,saved in zip(traces,drafts):
    seq=t['sequences'][0];expected=min(1,max(0,seq['remaining_before']-1));assert t['draft_stop_policy']=='none'
    assert t['draft_steps_actual']==t['draft_steps']==seq['drafted_tokens']==saved['drafted']==expected
    rounds+=1;tails+=expected<1
  assert abs(statistics.mean(vals)-row['tpot_ms'])<1e-9
  samples=[json.loads(x)['used_bytes'] for x in (d/'gpu_memory.jsonl').read_text().splitlines()]
  assert max(samples)==read(d/'gpu_memory_summary.json')['peak_bytes'] and max(samples)<=b*2**30
 allrows=sorted(old+new,key=lambda r:(r['budget_gib'],r['k']));csvwrite('combined_summary.csv',allrows);write(ROOT/'combined_summary.json',allrows)
 table=[]
 for b in [12,15,18,21,24]:
  group=[r for r in allrows if r['budget_gib']==b]
  table.append(dict(budget_gib=b,**{f'K{k}':next((r['tpot_ms'] for r in group if r['k']==k),None) for k in [1,2,3,4,6,8]},dynamic_k=group[0]['dynamic_k_tpot_ms'],best_fixed_k=min(group,key=lambda r:r['tpot_ms'])['k'] if len(group)==6 else None))
 csvwrite('combined_tpot_table.csv',table)
 write(ROOT/'supplement_audit.json',dict(complete=len(new)==5,new_groups=len(new),new_requests=len(new)*40,combined_groups=len(allrows),draft_rounds=rounds,tail_rounds=tails,issues=[],only_requested_config_change='max_draft_tokens=1',source_matches_original=read(ROOT/'metadata/source_reproduction.json')['matches_baseline']))
 lines=['# Qwen 固定 K=1 补充实验与合并结果','',f'K=1完成 {len(new)}/5 组、{len(new)*40}/200 条正式请求；合并旧K=2/3/4/6/8结果，共 {len(allrows)}/30 组。','', '模型Qwen3-30B-A3B，CACHED。严格复用2026-09-18固定K实验配置，仅max_draft_tokens从2改为1。使用独立源码副本，165个源码/配置文件及reroute、slot-profile资源哈希与旧实验一致。原共享仓库后续已有变更，因此没有用新源码替代原配置对应实现。','原GPU1、CPU affinity32–63、CPU expert后端16线程；temperature=0.8、top-k=40、top-p=0.95、原生EOS、512-token输出预算、8192上下文、25块KV。direct-active=all、staging=0、CPU expert enabled；draft_stop_policy=none、acceptance_predictor_enabled=False、draft_tpot_stop_rule=first_increase、route-cost mode=shadow，verify graph buckets 2–10。每档独立引擎，预热不计入正式均值。','MT-Bench原顺序前40条(ID81–120)，writing、roleplay、reasoning、math子集，seed=20260719+source_index。每组只测一次，旧固定K和动态K均复用，不报告统计显著性或完整MT-Bench结论。','', '|预算 GiB|K=1|K=2|K=3|K=4|K=6|K=8|旧动态K|最优固定K|','|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
 for r in table:
  lines.append('|'+ '|'.join('—' if v is None else str(v) if key in ['budget_gib','best_fixed_k'] else f'{v:.3f}' for key,v in r.items())+'|')
 lines+=['','TPOT单位ms/token，主指标为逐请求decode/(N−1)的算术均值，越低越好。','', '|预算 GiB|K=1槽位|缓存比例|K=1峰值GiB|','|---:|---:|---:|---:|']
 for r in new:lines.append(f"|{r['budget_gib']}|{r['cache_slots']}|{r['cache_ratio']:.5%}|{r['peak_gib']:.3f}|")
 lines += ['',f'已复核{rounds:,}轮draft，{tails:,}轮尾部缩短全部符合剩余预算；逐请求提示词、顺序、种子、采样参数、配置差异、缓存分配、25块KV和TPOT算术校验通过。显存NVML每0.5秒采样，含加载和预热，可能漏掉瞬时尖峰。','', '[合并对照表CSV](combined_tpot_table.csv) · [合并汇总CSV](combined_summary.csv) · [新增逐请求CSV](per_request.csv) · [补充校验](supplement_audit.json) · [合并曲线图](combined_tpot_by_budget.png)']
 (ROOT/'COMBINED_REPORT.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':main()
