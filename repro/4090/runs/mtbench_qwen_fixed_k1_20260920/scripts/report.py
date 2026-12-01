import csv,statistics
from common import *
from run import KS,SLOTS,hashes
OLD=HOME/'mtbench_legacy_config_budget_20260917'

def read(p):return json.loads(p.read_text())
def csvwrite(name,rows):
    if not rows:return
    with (ROOT/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    reqs=read(ROOT/'metadata/requests_cached.json');assert reqs==read(OLD/'metadata/requests_cached.json')[:40]
    ids=[r['request_id'] for r in reqs];summ=[];allrows=[];dynamic={};issues=[]
    for b in BUDGETS:
        old=[read(OLD/'main/CACHED'/f'B{b}'/rid/'result.json') for rid in ids]
        vals=[r['tpot_ms'] for r in old];dynamic[b]=statistics.mean(vals)
        for k in KS:
            d=ROOT/'main'/f'B{b}'/f'K{k}'
            if not (d/'complete.json').exists():continue
            assert read(d/'complete.json')==dict(read(d/'complete.json'),ok=True,requests=40)
            assert read(d/'request_order.json')==ids
            runtime=read(d/'runtime_environment.json');assert runtime==dict(cpu_affinity=list(range(32,64)),cuda_visible_devices='1',omp_num_threads='16')
            cfg=read(d/'resolved_config.json');requested=read(d/'requested_config.json')
            assert cfg['max_draft_tokens']==k and cfg['draft_stop_policy']=='none' and not cfg['acceptance_predictor_enabled']
            assert cfg['draft_tpot_stop_rule']=='first_increase' and cfg['draft_tpot_model_free_route_cost_mode']=='shadow'
            assert cfg['predictive_segment_direct_active_mode']=='all' and cfg['prefetch_staging_slots_per_layer']==0
            assert cfg['kt_num_threads']==16 and cfg['cpu_expert_execution_enabled']
            assert cfg['verify_cuda_graph_bucket_steps']==list(range(2,11)) and cfg['max_model_len']==8192
            base=read(OLD/'main/CACHED'/f'B{b}'/'requested_config.json')
            changes={'max_draft_tokens':k,'draft_stop_policy':'none','acceptance_predictor_enabled':False,'draft_tpot_stop_rule':'first_increase','draft_tpot_model_free_route_cost_mode':'shadow'}
            assert requested==dict(base,**changes),'Unexpected baseline config difference'
            assert read(d/'capacity.json')['available_blocks']==25
            alloc=read(d/'actual_cache_allocation.json');assert sum(alloc['slots'])==SLOTS[b] and alloc['runtime_verified']
            assert {p.parent.name for p in d.glob('*/result.json')}==set(ids)
            rows=[];rounds=0;tails=0
            for req,oldrow in zip(reqs,old):
                p=d/req['request_id'];r=read(p/'result.json');native=read(p/'native.json')
                assert read(p/'prompt_token_ids.json')==req['prompt_token_ids']==read(OLD/'main/CACHED'/f'B{b}'/req['request_id']/'prompt_token_ids.json')
                for key in ['request_id','seed','temperature','top_k','top_p','max_new_tokens','ignore_eos','input_tokens','expert_cache_slots','expert_cache_ratio']:
                    assert r[key]==oldrow[key],(p,key)
                assert r['seed']==SEED+req['source_index'] and r['kv_blocks']==25 and r['fixed_k']==k
                assert r['generated_tokens']==native['generated_output_tokens']
                assert r['decode_token_count']==r['generated_tokens']-1
                if r['generated_tokens']>1:assert abs(r['tpot_ms']-r['decode_time_ms']/(r['generated_tokens']-1))<1e-8
                else:assert r['tpot_ms'] is None
                drafts=read(p/'draft_lengths.json');assert drafts
                for t in drafts:
                    assert t['drafted']==t['expected']==min(k,max(0,t['remaining']-1));rounds+=1;tails+=int(t['drafted']<k)
                rows.append(r)
            peak=read(d/'gpu_memory_summary.json')['peak_bytes'];assert peak<=b*2**30
            vals=[r['tpot_ms'] for r in rows if r['tpot_ms'] is not None]
            summ.append(dict(budget_gib=b,k=k,count=len(rows),valid_tpot_count=len(vals),tpot_ms=statistics.mean(vals),dynamic_k_tpot_ms=dynamic[b],cache_slots=SLOTS[b],cache_ratio=SLOTS[b]/6144,peak_gib=peak/2**30,kv_blocks=25,draft_rounds=rounds,tail_rounds=tails))
            allrows+=rows
    write(ROOT/'summary.json',summ);csvwrite('summary.csv',summ);csvwrite('per_request.csv',allrows)
    table=[]
    for b in BUDGETS:
        ss=[s for s in summ if s['budget_gib']==b]
        row=dict(budget_gib=b,**{f'K{k}':next((s['tpot_ms'] for s in ss if s['k']==k),None) for k in KS},dynamic_k=dynamic[b],best_fixed_k=min(ss,key=lambda s:s['tpot_ms'])['k'] if len(ss)==1 else None)
        table.append(row)
    csvwrite('tpot_table.csv',table)
    lines=['# CACHED 固定 K × 五档 HBM', '',f'已完成 {len(summ)}/5 组、{len(allrows)}/200 条正式请求。', '', '仅 MT-Bench 原顺序前40条（ID 81–120），覆盖 writing、roleplay、reasoning、math；不是完整 MT-Bench 结论。每组一次正式运行、独立引擎、预热不计入均值；不报告统计显著性。动态 K 对照复用2026-09-17相同40条，没有新增测量。', '', 'TPOT 为逐请求 decode/(N−1) 的算术平均，单位 ms/token。temperature=0.8、top-k=40、top-p=0.95、原生EOS、512输出预算、8192上下文、25 KV块，种子20260719+source_index。GPU1，CPU affinity32–63，CPU expert后端16线程。配置、提示词、容量、逐轮draft长度及TPOT算术逐项校验。引擎源码及公共接口未修改；驱动复用原KV容量上限处理。', '', '|预算 GiB|K=1|旧动态 K|最优固定 K|','|---:|---:|---:|---:|']
    for r in table:lines.append('|'+ '|'.join(str(r['budget_gib']) if key=='budget_gib' else ('—' if r[key] is None else str(r[key]) if key=='best_fixed_k' else f'{r[key]:.3f}') for key in r)+'|')
    lines+=['','|预算|K|实际槽位|实际比例|采样峰值 GiB|','|---:|---:|---:|---:|---:|']
    for s in summ:lines.append(f"|{s['budget_gib']}|{s['k']}|{s['cache_slots']}|{s['cache_ratio']:.5%}|{s['peak_gib']:.3f}|")
    lines+=['','显存由NVML每0.5秒采样，包含加载及预热，可能漏掉瞬时尖峰。固定K仅在原生剩余输出预算不足时缩短；保留verify graph buckets 2–10及缓存更新/预取配置。容量保持旧动态K相同。','', '[汇总CSV](summary.csv) · [逐请求CSV](per_request.csv) · [TPOT对照表](tpot_table.csv) · [完整性校验](audit.json) · [曲线图](tpot_by_budget.png)']
    (ROOT/'REPORT.md').write_text('\n'.join(lines)+'\n')
    final='--final' in sys.argv
    if final:assert len(summ)==5 and len(allrows)==200
    unchanged=hashes()==read(ROOT/'metadata/source_hashes.json');assert unchanged
    write(ROOT/'audit.json',dict(complete=len(summ)==5,groups=len(summ),requests=len(allrows),issues=issues,source_unchanged=unchanged,request_order=ids,all_completed_groups_validated=True))

if __name__=='__main__':
    main()
    from combine import main as combine_main
    combine_main()
