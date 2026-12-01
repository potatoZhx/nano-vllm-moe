from __future__ import annotations
import argparse, random, shutil, subprocess
from common import *

def copytree(src, dst):
    if dst.exists(): return
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns('__pycache__', '*.pyc', 'node_modules', '.git'), dirs_exist_ok=False)

def main():
    if (ROOT/'metadata/prepared.json').exists():
        print('Already prepared; refusing to replace frozen inputs.'); return
    ROOT.mkdir(exist_ok=True); (ROOT/'metadata').mkdir(exist_ok=True)
    for name, repo in [('nano', NANO), ('kt', KT), ('spac_qwen', SPAC_REPOS['qwen']), ('spac_deepseek', SPAC)]:
        result = {}
        for label, command in [('head', ['git','rev-parse','HEAD']), ('status', ['git','status','--short']), ('diff', ['git','diff','HEAD'])]:
            p = subprocess.run(command, cwd=repo, capture_output=True, text=True)
            (ROOT/'metadata'/f'{name}_{label}.txt').write_text(p.stdout + p.stderr)
            result[label] = p.returncode
        write(ROOT/'metadata'/f'{name}_git.json', result)
    for name in ('nanovllm', 'configs', 'artifacts'):
        copytree(NANO/name, SOURCES/'nano'/name)
    copytree(NANO/'benchmarks/eval_tpot', SOURCES/'nano/benchmarks/eval_tpot')
    (SOURCES/'nano/benchmarks/__init__.py').write_text('')
    for name in ('pyproject.toml', 'README.md'):
        shutil.copy2(NANO/name, SOURCES/'nano'/name)
    copytree(KT/'ktransformers', SOURCES/'kt/ktransformers')
    copytree(KT/'sosp25-ae/ktransformers-utils', SOURCES/'kt/sosp25-ae/ktransformers-utils')
    shutil.copy2(SPAC/'scripts/bench_speculative_tpot.py', SOURCES/'spac_metrics.py')
    copytree(SPAC/'gguf-py', SOURCES/'gguf-py')
    for model, build in SPAC_BUILDS.items():
        dest = SOURCES/f'spac_{model}'
        dest.mkdir(exist_ok=True)
        for p in (build/'bin').iterdir():
            if p.is_file() and ('.so' in p.name or p.name in ('llama-speculative', 'llama-tokenize')):
                shutil.copy2(p, dest/p.name, follow_symlinks=True)
        repo = SPAC_REPOS[model]
        cmd = ['g++', '-O2', '-fopenmp', str(SCRIPTS/'params_probe.cpp'),
               '-I'+str(repo/'common'), '-I'+str(repo/'include'), '-I'+str(repo/'ggml/include'),
               str(build/'common/libcommon.a'), '-L'+str(dest), '-Wl,-rpath,'+str(dest),
               '-lllama', '-lggml', '-lggml-cpu', '-lggml-cuda', '-lggml-base', '-lcurl', '-pthread',
               '-o', str(dest/'params_probe')]
        p = subprocess.run(cmd, capture_output=True, text=True)
        write(ROOT/'metadata'/f'{model}_probe_build.json', dict(command=cmd, returncode=p.returncode, stdout=p.stdout, stderr=p.stderr))
        assert p.returncode == 0, p.stderr
        for component in ('common', 'src', 'ggml/src', 'include', 'examples/speculative'):
            # Retain relevant source provenance without altering or rebuilding the inference binary.
            files = {str(p): sha(p) for p in (repo/component).rglob('*') if p.suffix in ('.h','.c','.cpp','.cu','.cuh')}
            write(ROOT/'metadata'/f'{model}_{component.replace("/","_")}_sources.json', files)
    subprocess.run(['gcc','-O2','-shared','-fPIC','-fopenmp',str(SCRIPTS/'omp_observer.c'),'-ldl','-o',str(SOURCES/'omp_observer.so')], check=True)
    raw = [json.loads(s) for s in DATA.read_text().splitlines() if s.strip()]
    requests = [dict(request_id=str(x['question_id']), source_index=i, raw_prompt=str(x['turns'][0]).replace('\r\n','\n').replace('\r','\n').strip(), category=x.get('category')) for i,x in enumerate(raw)]
    assert len(requests) == 80 and len({r['request_id'] for r in requests}) == 80
    write(ROOT/'metadata/requests.json', requests)
    jobs = [dict(model=m, system=s, threads=n) for m in MODELS for s in PYTHONS for n in THREADS]
    random.Random(20260922).shuffle(jobs)
    write(ROOT/'metadata/plan.json', dict(jobs=jobs, formal_requests_per_job=80, formal_max_tokens=512,
         smoke_requests_per_job=2, smoke_max_tokens=64, repeats=1, gpu=GPU, slots=SLOTS,
         native_placement=True, external_affinity=False, workload='MT-Bench first turn', seed_order=20260922))
    for name, cmd in [('lscpu',['lscpu','-e']), ('gpu',['nvidia-smi','-q']), ('numa',['numactl','--hardware'])]:
        if shutil.which(cmd[0]) is None:
            (ROOT/'metadata'/f'{name}.txt').write_text(f'{cmd[0]} unavailable; NUMA topology is recorded by lscpu.\n')
            continue
        p = subprocess.run(cmd, capture_output=True, text=True)
        (ROOT/'metadata'/f'{name}.txt').write_text(p.stdout+p.stderr)
    # Hash large immutable weights once, then verify stat fingerprints before each launch.
    weights = set(TARGETS.values()) | set(DRAFTERS.values()) | {DATA}
    for model in MODELS.values():
        weights.update(p for p in model.iterdir() if p.is_file() and p.suffix in ('.json','.safetensors','.model','.py'))
    manifest = {}
    for p in sorted(weights):
        st = p.stat(); print('HASH', p, st.st_size, flush=True)
        manifest[str(p)] = dict(size=st.st_size, mtime_ns=st.st_mtime_ns, sha256=sha(p))
        write(ROOT/'metadata/model_manifest.json', manifest)
    frozen = {str(p): dict(size=p.stat().st_size, mtime_ns=p.stat().st_mtime_ns, sha256=sha(p)) for p in SOURCES.rglob('*') if p.is_file()}
    write(ROOT/'metadata/source_manifest.json', frozen)
    write(ROOT/'metadata/prepared.json', dict(ok=True, time=time.time(), frozen_files=len(frozen), model_files=len(manifest), jobs=len(jobs)))
    print('Prepared 30 jobs, 2400 formal requests.', flush=True)

if __name__ == '__main__': main()
