from common import *
requests={r['request_id']:r for r in json.loads((ROOT/'metadata/requests.json').read_text())}
issues=[];observations=[];count=0
cfg=json.loads((ROOT/'metadata/final_budget_config.json').read_text())
for system in REPOS:
    budgets=[0] if system=='KTransformers' else [12,15,18,21]
    for budget in budgets:
        d=ROOT/'main'/system/(f'B{budget}' if budget else 'native')
        found=list(d.glob('*/result.json'));count+=len(found)
        if len(found)!=80:issues.append(f'{system}/{budget}: {len(found)}/80 records')
        for p in found:
            r=json.loads(p.read_text());req=requests[r['request_id']]
            ids=json.loads((p.parent/'prompt_token_ids.json').read_text())
            if ids!=req['prompt_token_ids']:issues.append(f'{p}: input mismatch')
            if r['status']!='ok':issues.append(f'{p}: execution error')
            if r['tpot_ms'] is not None and abs(r['tpot_ms']-r['decode_time_ms']/r['decode_token_count'])>1e-5:
                issues.append(f'{p}: native TPOT arithmetic mismatch')
            if r['expert_cache_ratio']!=r['expert_cache_slots']/6144:issues.append(f'{p}: ratio mismatch')
            if system!='KTransformers':
                c=cfg['CACHED' if system=='CACHED' else 'MoE_SpAc'][str(budget)]
                if r['expert_cache_ratio']!=c['ratio']:issues.append(f'{p}: ratio differs from frozen configuration')
            if r['generated_tokens']>512 or r.get('post_eos_tokens',0)>0:
                observations.append(dict(system=system,budget=budget,request=r['request_id'],tokens=r['generated_tokens'],post_eos=r.get('post_eos_tokens')))
        mem=d/'gpu_memory_summary.json'
        if not mem.exists():issues.append(f'{d}: missing memory summary')
        elif budget and json.loads(mem.read_text())['peak_bytes']>budget*2**30:issues.append(f'{d}: sampled peak over budget')
        if system=='MoE-SpAc' and (d/'actual_cache_allocation.json').exists():
            allocation=json.loads((d/'actual_cache_allocation.json').read_text())
            if not allocation.get('gguf_shape_verified'):issues.append(f'{d}: GGUF capacity not verified')
        if system=='CACHED' and (d/'resolved_config.json').exists():
            resolved=json.loads((d/'resolved_config.json').read_text())
            if resolved['prefetch_staging_slots_per_layer']!=0 or resolved['predictive_segment_direct_active_mode']!='all':
                issues.append(f'{d}: direct-active/staging contract differs')
        if system=='CACHED' and (d/'capacity.json').exists():
            if not 4<=json.loads((d/'capacity.json').read_text())['available_blocks']<=8:issues.append(f'{d}: KV allocation outside calibrated 4–8 block band')
            if not json.loads((d/'actual_cache_allocation.json').read_text()).get('runtime_verified'):issues.append(f'{d}: runtime cache capacity not verified')
for name in REPOS:
    repo=HOME/'MoE-SpAc' if name=='MoE-SpAc' else REPOS[name]
    hashes=json.loads((ROOT/'metadata'/f'{name}_original_source_hashes.json').read_text())
    for p,h in hashes.items():
        if not (repo/p).exists() or file_hash(repo/p)!=h:issues.append(f'Original source changed: {repo/p}')
write(ROOT/'audit.json',dict(expected=720,recorded=count,integrity_issues=issues,native_behavior_observations=observations,
    complete=count==720 and not issues,native_metrics_not_strictly_unified=True))
print('Audit',count,'records;',len(issues),'issues',flush=True)
if issues:raise SystemExit(1)
