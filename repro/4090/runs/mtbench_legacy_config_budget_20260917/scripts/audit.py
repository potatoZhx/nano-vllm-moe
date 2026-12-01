from common import *
cfg=json.loads((ROOT/'metadata/final_config.json').read_text());issues=[];observations=[];count=0
for system in ['CACHED','MoE-SpAc']:
 reqs={r['request_id']:r for r in json.loads((ROOT/'metadata'/('requests_cached.json' if system=='CACHED' else 'requests_spac.json')).read_text())}
 capacities=[]
 for b in BUDGETS:
    d=ROOT/'main'/system/f'B{b}';found=list(d.glob('*/result.json'));count+=len(found);keys=set();conf=cfg['systems'][system][str(b)];capacities.append(conf['total_cache_slots'])
    if len(found)!=80:issues.append(f'{system} B{b}: {len(found)}/80')
    if not json.loads((d/'complete.json').read_text()).get('ok'):issues.append(f'{d}: failed')
    for p in found:
        r=json.loads(p.read_text());keys.add(r['request_id']);req=reqs[r['request_id']]
        if r['status']!='ok':issues.append(f'{p}: status')
        if json.loads((p.parent/'prompt_token_ids.json').read_text())!=req['prompt_token_ids']:issues.append(f'{p}: input')
        if r['decode_token_count']>0 and r['tpot_ms'] is not None and abs(r['tpot_ms']-r['decode_time_ms']/r['decode_token_count'])>1e-5:issues.append(f'{p}: TPOT math')
        if r['expert_cache_ratio']!=conf['ratio'] or r['expert_cache_slots']!=conf['total_cache_slots']:issues.append(f'{p}: capacity')
        if r['hbm_budget_gib']!=b or r['temperature']!=.8 or r['top_k']!=40 or r['top_p']!=.95 or r['ignore_eos']:issues.append(f'{p}: parameters')
        if r['seed']!=(20260719+req['source_index'] if system=='CACHED' else 8):issues.append(f'{p}: seed')
        if r['generated_tokens']>512 or r.get('post_eos_tokens',0)>0:observations.append(dict(system=system,budget=b,request=r['request_id'],tokens=r['generated_tokens'],post_eos=r.get('post_eos_tokens')))
        if system=='MoE-SpAc':
            cmd=json.loads((p.parent/'command.json').read_text())
            if cmd[cmd.index('-p')+1]!=req['rendered_prompt'] or cmd[cmd.index('-c')+1]!='4096' or cmd[cmd.index('-s')+1]!='8':issues.append(f'{p}: native command')
            if any(x in cmd for x in ['--temp','--top-k','--top-p','--min-p','--samplers','-t','-tb','-td','-tbd']):issues.append(f'{p}: unexpected native override')
    if keys!=set(reqs):issues.append(f'{d}: request set')
    if json.loads((d/'gpu_memory_summary.json').read_text())['peak_bytes']>min(b*2**30,cfg['physical_memory_bytes']):issues.append(f'{d}: over budget')
    alloc=json.loads((d/'actual_cache_allocation.json').read_text())
    if system=='CACHED':
        c=json.loads((d/'resolved_config.json').read_text())
        if c['prefetch_staging_slots_per_layer']!=0 or c['predictive_segment_direct_active_mode']!='all' or c['num_kvcache_blocks']!=25 or c['max_model_len']!=8192:issues.append(f'{d}: CACHED config')
        if not alloc['runtime_verified']:issues.append(f'{d}: allocation not verified')
    elif not alloc['gguf_shape_verified']:issues.append(f'{d}: GGUF not verified')
 if any(a>=b for a,b in zip(capacities,capacities[1:])):issues.append(f'{system}: capacity not strictly increasing')
 if capacities[-1]!=(2016 if system=='CACHED' else 1106):issues.append(f'{system}: anchor changed')
for name,repo in {**REPOS,'MoE-SpAc-original':HOME/'MoE-SpAc'}.items():
 for p,h in json.loads((ROOT/'metadata'/f'{name}_source_hashes.json').read_text()).items():
    if not (repo/p).exists() or file_hash(repo/p)!=h:issues.append(f'Source changed {name}/{p}')
for item in json.loads((ROOT/'metadata/model_inventory.json').read_text()):
 p=Path(item['path'])
 if p.stat().st_size!=item['size'] or p.stat().st_mtime_ns!=item['mtime_ns']:issues.append(f'Model changed {p}')
for item in json.loads((ROOT/'metadata/cached_artifact_hashes.json').read_text()).values():
 if file_hash(item['path'])!=item['sha256']:issues.append(f'Artifact changed {item["path"]}')
if (ROOT/'main/KTransformers').exists():issues.append('Unexpected new KTransformers run')
write(ROOT/'audit.json',dict(expected=800,recorded=count,complete=count==800 and not issues,integrity_issues=issues,native_behavior_observations=observations,ktransformers_reused_from_20260916=True))
print('Audit',count,'records;',len(issues),'issues',flush=True)
if issues:raise SystemExit(1)
