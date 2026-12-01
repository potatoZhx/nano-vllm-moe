from common import *
requests={r['request_id']:r for r in json.loads((ROOT/'metadata/requests.json').read_text())}
cfg=json.loads((ROOT/'metadata/final_config.json').read_text());issues=[];observations=[];count=0
for system in ['CACHED','MoE-SpAc']:
    d=ROOT/'main'/system;found=list(d.glob('*/result.json'));count+=len(found)
    if len(found)!=80:issues.append(f'{system}: {len(found)}/80 records')
    keys=set()
    conf=cfg['CACHED' if system=='CACHED' else 'MoE_SpAc']
    for p in found:
        r=json.loads(p.read_text());keys.add(r['request_id'])
        if r['status']!='ok':issues.append(f'{p}: execution error')
        if json.loads((p.parent/'prompt_token_ids.json').read_text())!=requests[r['request_id']]['prompt_token_ids']:issues.append(f'{p}: input mismatch')
        if r['tpot_ms'] is not None and abs(r['tpot_ms']-r['decode_time_ms']/r['decode_token_count'])>1e-5:issues.append(f'{p}: TPOT arithmetic mismatch')
        if r['expert_cache_ratio']!=conf['ratio'] or r['expert_cache_slots']!=conf['total_cache_slots']:issues.append(f'{p}: cache capacity mismatch')
        if r['hbm_budget_gib'] is not None:issues.append(f'{p}: unexpected nominal budget')
        if r['generated_tokens']>512 or r.get('post_eos_tokens',0)>0:observations.append(dict(system=system,request=r['request_id'],tokens=r['generated_tokens'],post_eos=r.get('post_eos_tokens')))
    if keys!=set(requests):issues.append(f'{system}: incomplete request set')
    mem=json.loads((d/'gpu_memory_summary.json').read_text())
    if mem['peak_bytes']>conf['physical_memory_bytes']:issues.append(f'{system}: inconsistent memory peak')
    alloc=json.loads((d/'actual_cache_allocation.json').read_text())
    if system=='CACHED':
        actual=json.loads((d/'resolved_config.json').read_text())
        if actual['prefetch_staging_slots_per_layer']!=0 or actual['predictive_segment_direct_active_mode']!='all':issues.append('CACHED direct-active/staging changed')
        if not 4<=json.loads((d/'capacity.json').read_text())['available_blocks']<=8:issues.append('CACHED KV outside calibrated range')
        if not alloc.get('runtime_verified'):issues.append('CACHED cache allocation not verified')
    elif not alloc.get('gguf_shape_verified'):issues.append('MoE-SpAc cache shape not verified')
for name in ['CACHED','KTransformers']:
    for p,h in json.loads((ROOT/'metadata'/f'{name}_original_source_hashes.json').read_text()).items():
        if not (REPOS[name]/p).exists() or file_hash(REPOS[name]/p)!=h:issues.append(f'Source changed: {name}/{p}')
for item in json.loads((ROOT/'metadata/model_inventory.json').read_text()):
    p=Path(item['path'])
    if p.stat().st_size!=item['size'] or p.stat().st_mtime_ns!=item['mtime_ns']:issues.append(f'Original model inventory changed: {p}')
for item in json.loads((ROOT/'metadata/cached_artifact_hashes.json').read_text()).values():
    if file_hash(item['path'])!=item['sha256']:issues.append(f'CACHED artifact changed: {item["path"]}')
if (ROOT/'main/KTransformers').exists():issues.append('Unexpected new KTransformers run')
write(ROOT/'audit.json',dict(expected=160,recorded=count,complete=count==160 and not issues,integrity_issues=issues,
    native_behavior_observations=observations,ktransformers_reused_from_20260915=True))
print('Audit',count,'records;',len(issues),'issues',flush=True)
if issues:raise SystemExit(1)
