from common import *
OLD=HOME/'mtbench_legacy_config_budget_20260917';caps=json.loads((ROOT/'metadata/capacities.json').read_text());requests={r['request_id']:r for r in json.loads((ROOT/'metadata/requests_spac.json').read_text())};issues=[];count=0
for b in BUDGETS:
 d=ROOT/f'main/MoE-SpAc/B{b}';paths=list(d.glob('*/result.json'));count+=len(paths);seen=set();cap=caps[str(b)]
 if len(paths)!=80:issues.append(f'B{b}: {len(paths)} results')
 if not json.loads((d/'complete.json').read_text()).get('ok'):issues.append(f'B{b}: worker failed')
 for p in paths:
  r=json.loads(p.read_text());rid=r['request_id'];seen.add(rid)
  oc=json.loads((OLD/f'main/MoE-SpAc/B{b}'/rid/'command.json').read_text());oc[oc.index('-m')+1]=str(ROOT/'models'/f"slots_{cap['slots']}.gguf")
  expected=oc+['-t','16','-tb','16','-td','16','-tbd','16']
  if json.loads((p.parent/'command.json').read_text())!=expected:issues.append(f'{p}: command mismatch')
  if json.loads((p.parent/'prompt_token_ids.json').read_text())!=requests[rid]['prompt_token_ids']:issues.append(f'{p}: token mismatch')
  if r['status']!='ok' or r['seed']!=8 or r['ignore_eos'] or r['hbm_budget_gib']!=b or r['expert_cache_slots']!=cap['slots'] or r['expert_cache_ratio']!=cap['ratio']:issues.append(f'{p}: runtime configuration')
  if abs(r['tpot_ms']-r['decode_time_ms']/r['decode_token_count'])>1e-5:issues.append(f'{p}: TPOT arithmetic')
 if seen!=set(requests):issues.append(f'B{b}: request set')
 if json.loads((d/'gpu_memory_summary.json').read_text())['peak_bytes']>min(b*2**30,25757220864):issues.append(f'B{b}: exceeded memory')
 alloc=json.loads((d/'actual_cache_allocation.json').read_text())
 if not alloc['gguf_shape_verified'] or alloc['slots']!=cap['slots']:issues.append(f'B{b}: allocation')
 check=json.loads((ROOT/'metadata'/f'B{b}_thread_parameter_probe.json').read_text())['stdout']
 if 'target=16 batch=16 draft=16 draft_batch=16' not in check or 'explicit_OpenMP_team=16' not in check:issues.append(f'B{b}: native thread parameters')
 sidecar=json.loads((ROOT/'models'/f"slots_{cap['slots']}.capacity.json").read_text())
 if sidecar['slots']!=cap['slots'] or not sidecar['packed_layout']:issues.append(f'B{b}: capacity sidecar')
for name,repo in [('MoE-SpAc',REPOS['MoE-SpAc']),('MoE-SpAc-original',HOME/'MoE-SpAc')]:
 for p,h in json.loads((ROOT/'metadata'/f'{name}_source_hashes.json').read_text()).items():
  if not (repo/p).exists() or file_hash(repo/p)!=h:issues.append(f'Source changed {name}/{p}')
info=json.loads((ROOT/'metadata/spac_binary_hash.json').read_text())
if file_hash(info['path'])!=info['sha256']:issues.append('Binary changed')
for x in json.loads((ROOT/'metadata/model_inventory.json').read_text()):
 p=Path(x['path'])
 if p.stat().st_size!=x['size'] or p.stat().st_mtime_ns!=x['mtime_ns']:issues.append(f'Original model changed {p}')
if any((ROOT/'main'/s).exists() for s in ['CACHED','KTransformers']):issues.append('Unexpected other system run')
write(ROOT/'audit.json',dict(expected=400,recorded=count,complete=count==400 and not issues,integrity_issues=issues))
write(ROOT/'metadata/final_driver_hashes.json',{p.name:file_hash(p) for p in sorted((ROOT/'scripts').glob('*.py'))})
print('Audit:',count,'records;',len(issues),'issues',flush=True)
if issues:raise SystemExit(1)
