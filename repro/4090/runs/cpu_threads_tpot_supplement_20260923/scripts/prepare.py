from __future__ import annotations
import random, shutil
from common import *

def main():
    assert not (ROOT/'metadata/prepared.json').exists(),'Preparation already frozen'
    meta=ROOT/'metadata';meta.mkdir(exist_ok=True)
    assert read(BASELINE/'audit.json')['ok'] and read(BASELINE/'status.json')['state']=='complete'
    reference=HISTORICAL/'formal/three/mt_bench/r0_S1092'
    for src,name in [(BASELINE/'metadata/requests.json','requests.json'),
        (reference/'requested_config.json','historical_requested_config.json'),
        (reference/'resolved_config.json','historical_resolved_config.json'),
        (reference/'summary.json','historical_summary.json'),
        (HISTORICAL/'inputs/slot_profile.csv','slot_profile.csv')]:
        shutil.copy2(src,meta/name)
    plan=read(HISTORICAL/'plan.json')
    write(meta/'historical_prompts.json',plan['prompts']['mt_bench'])
    slots={k:v['count'] for k,v in read(reference/'initial_slots.json').items()}
    assert sum(slots.values())==1092 and min(slots.values())==38 and max(slots.values())==48
    write(meta/'historical_slots.json',slots)
    verified={}
    for path,digest in plan['source_hashes'].items():
        p=Path(path)
        if not p.is_relative_to(NANO):continue
        rel=p.relative_to(NANO)
        if rel.parts[0] not in ('nanovllm','configs','benchmarks'):continue
        frozen=SOURCES/'nano'/rel
        assert sha(frozen)==digest, f'Historical inference source differs: {rel}'
        verified[str(rel)]=digest
    write(meta/'historical_source_equivalence.json',dict(ok=True,matched_files=len(verified),files=verified,
        historical_plan_sha256=sha(HISTORICAL/'plan.json')))
    requests=read(meta/'requests.json');prompts=plan['prompts']['mt_bench']
    assert len(requests)==len(prompts)==80
    assert [(r['request_id'],r['source_index']) for r in requests]==[(p['id'],p['source_index']) for p in prompts]
    topology=[]
    for cpu in range(64):
        p=Path(f'/sys/devices/system/cpu/cpu{cpu}/topology')
        topology.append(dict(cpu=cpu,package=int((p/'physical_package_id').read_text()),core=int((p/'core_id').read_text())))
    assert len({(r['package'],r['core']) for r in topology})==64
    assert len({r['package'] for r in topology})==1
    write(meta/'taskset_topology.json',dict(cpus=topology,rule='first N distinct physical cores, CPU 0 through N-1, one socket'))
    jobs=[dict(variant='native',model=m,system=s,threads=24) for m in MODELS for s in PYTHONS]
    jobs += [dict(variant='three_dataset',model='deepseek',system='nano',threads=n) for n in THREADS]
    jobs += [dict(variant='taskset',model=m,system='spac',threads=n) for m in MODELS for n in THREADS]
    random.Random(20260923).shuffle(jobs)
    # First establish the requested historical 16-thread reference and both taskset binaries.
    front=[('three_dataset','deepseek','nano',16),('taskset','deepseek','spac',4),('taskset','qwen','spac',4)]
    def rank(j):
        k=(j['variant'],j['model'],j['system'],j['threads'])
        return front.index(k) if k in front else len(front)
    jobs.sort(key=rank)
    assert len(jobs)==24 and len({job_key(j) for j in jobs})==24
    write(meta/'plan.json',dict(jobs=jobs,threads=THREADS,gpu=GPU,repeats=1,
        workload='MT-Bench first turn',formal_requests=1920,smoke_requests=48,
        formal_requests_per_job=80,smoke_requests_per_job=2,formal_max_tokens=512,smoke_max_tokens=64,
        historical_reference=str(reference),baseline=str(BASELINE),original_data_untouched=True))
    inherited={}
    for filename in ('model_manifest.json','source_manifest.json'):
        for path,ref in read(BASELINE/'metadata'/filename).items():
            st=Path(path).stat();assert st.st_size==ref['size'] and st.st_mtime_ns==ref['mtime_ns'],path
            inherited[path]=ref
    for path in (BASELINE/'scripts').glob('*.py'):
        st=path.stat();inherited[str(path)]=dict(size=st.st_size,mtime_ns=st.st_mtime_ns,sha256=sha(path))
    for path in [BASELINE/'summary.json',BASELINE/'audit.json',HISTORICAL/'plan.json',reference/'summary.json']:
        st=path.stat();inherited[str(path)]=dict(size=st.st_size,mtime_ns=st.st_mtime_ns,sha256=sha(path))
    write(meta/'inherited_manifest.json',inherited)
    local={str(p):sha(p) for p in [*SCRIPTS.glob('*.py'),*meta.glob('*.json'),meta/'slot_profile.csv']}
    write(meta/'local_manifest.json',local)
    write(meta/'prepared.json',dict(ok=True,time=time.time(),jobs=len(jobs),historical_sources=len(verified),local_files=len(local)))
    print('Prepared 24 cells / 1920 formal requests / 48 smoke requests',flush=True)

if __name__=='__main__':main()
