#!/usr/bin/env python3
"""Compare serial and synchronized concurrent requests on disjoint NUMA-local resources."""
import argparse
import ctypes
import csv
import gzip
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
RESOURCES = {
    'hybrimoe': dict(gpu=2, cpus='64-95', node=1),
    'mixtral_offloading': dict(gpu=0, cpus='0-31', node=0),
    'moe_infinity': dict(gpu=1, cpus='32-63', node=0),
}


def write_json(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    tmp.replace(path)


def bind_resources(resource):
    lo, hi = map(int, resource['cpus'].split('-'))
    cpus = set(range(lo, hi + 1))
    os.sched_setaffinity(0, cpus)
    lib = ctypes.CDLL('libnuma.so.1', use_errno=True)
    lib.set_mempolicy.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_ulong), ctypes.c_ulong]
    lib.set_mempolicy.restype = ctypes.c_long
    mask = ctypes.c_ulong(1 << resource['node'])
    if lib.set_mempolicy(2, ctypes.byref(mask), 64) != 0:  # MPOL_BIND, process-local allocation policy
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err))
    return cpus


def worker(args):
    name = args.worker
    resource = RESOURCES[name]
    cpus = bind_resources(resource)
    run_dir = args.output_dir / args.phase / name
    run_dir.mkdir(parents=True, exist_ok=True)
    module = importlib.import_module(f'bench_{name}_tpot')
    original_build, original_sample = module.build_model, module.run_sample
    release = args.output_dir / args.phase / 'release'

    def build(config):
        started = time.perf_counter()
        bundle = original_build(config)
        bundle['torch'].cuda.synchronize()
        affinity = {p.name: sorted(os.sched_getaffinity(int(p.name))) for p in Path('/proc/self/task').iterdir()}
        # MoE-Infinity's TaskScheduler assigns global CPU IDs during construction,
        # overriding inherited taskset masks. Repair before releasing the barrier.
        repairs = {}
        for tid, assigned in affinity.items():
            if not set(assigned).issubset(cpus):
                target = {sorted(cpus)[int(tid) % len(cpus)]} if len(assigned) == 1 else cpus
                os.sched_setaffinity(int(tid), target)
                repairs[tid] = dict(before=assigned, after=sorted(target))
        affinity = {p.name: sorted(os.sched_getaffinity(int(p.name))) for p in Path('/proc/self/task').iterdir()}
        if any(not set(value).issubset(cpus) for value in affinity.values()):
            raise RuntimeError('A backend thread escaped the assigned CPUs')
        info = dict(pid=os.getpid(), resource=resource, model_load_seconds=time.perf_counter()-started,
                    torch_threads=bundle['torch'].get_num_threads(),
                    torch_interop_threads=bundle['torch'].get_num_interop_threads(),
                    thread_affinity=affinity, affinity_repairs=repairs, memory_policy='MPOL_BIND',
                    environment={k:os.environ.get(k) for k in ['CUDA_VISIBLE_DEVICES','OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']})
        if name == 'hybrimoe':
            from ktransformers.operators.cpuinfer import CPUInfer
            info['cpuinfer_threads'] = CPUInfer.cur_backend_thread_num
        (run_dir / 'numa_maps.txt').write_text(Path('/proc/self/numa_maps').read_text())
        write_json(run_dir / 'ready.json', info)
        deadline = time.monotonic() + 1800
        while not release.exists():
            if time.monotonic() > deadline:
                raise TimeoutError('Timed out waiting for synchronized start')
            time.sleep(0.02)
        return bundle

    def sample(*pos, **kw):
        begin = time.perf_counter()
        record = original_sample(*pos, **kw)
        end = time.perf_counter()
        after_affinity = {p.name: sorted(os.sched_getaffinity(int(p.name))) for p in Path('/proc/self/task').iterdir()}
        write_json(run_dir / 'affinity_after_request.json', after_affinity)
        if any(not set(value).issubset(cpus) for value in after_affinity.values()):
            raise RuntimeError('A backend thread escaped during inference')
        record.update(request_start_monotonic=begin, request_end_monotonic=end,
                      assigned_gpu=resource['gpu'], assigned_cpus=resource['cpus'], assigned_numa_node=resource['node'])
        return record

    module.build_model, module.run_sample = build, sample
    sys.argv = [str(ROOT/f'bench_{name}_tpot.py'), '--model-path', '/data1/models/DeepSeek-V2-Lite',
                '--dataset', 'humaneval', '--limit', '1', '--max-new-tokens', '64', '--no-sample', '--no-chat-template',
                '--cpu-infer-threads', '16', '--cpu-affinity', resource['cpus'], '--cuda-visible-devices', str(resource['gpu']),
                '--output-dir', str(run_dir)]
    if name == 'mixtral_offloading':
        sys.argv += ['--main-size','208','--offload-size','1456','--offload-per-layer','56']
    if name == 'moe_infinity':
        sys.argv += ['--offload-path','/tmp/moe-infinity-deepseek-v2-lite-offload']
    return module.main()


def launch(root, phase, name):
    r = RESOURCES[name]
    folder = root / phase
    folder.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env['CUDA_VISIBLE_DEVICES'] = str(r['gpu'])
    for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:
        env[key] = '16'
    cmd = ['taskset','-c',r['cpus'],f'/home/linke/miniconda3/envs/baseline_{name}/bin/python','-u',str(Path(__file__).resolve()),
           '--worker',name,'--phase',phase,'--output-dir',str(root)]
    log = (folder / f'{name}.log').open('w')
    write_json(folder / f'{name}_command.json', dict(command=cmd, resource=r))
    proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
    log.close()
    return proc


def run_group(root, phase, names):
    print(f'START {phase}: {names}', flush=True)
    procs = {n:launch(root, phase, n) for n in names}
    deadline = time.monotonic() + 1800
    try:
        while not all((root/phase/n/'ready.json').exists() for n in names):
            for name, proc in procs.items():
                if proc.poll() is not None:
                    raise RuntimeError(f'{phase}/{name} exited before ready: {proc.returncode}')
            if time.monotonic() > deadline:
                raise TimeoutError(f'{phase} model loading timed out')
            time.sleep(0.1)
        write_json(root/phase/'release', dict(monotonic=time.perf_counter(), names=names))
        print(f'RELEASE {phase}: all models loaded', flush=True)
        for name, proc in procs.items():
            if proc.wait(timeout=300) != 0:
                raise RuntimeError(f'{phase}/{name} failed')
    finally:
        for proc in procs.values():
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=30)
    print(f'DONE {phase}', flush=True)


def summarize(root):
    from verify_deepseek_baselines import validate_output
    with gzip.open('/data1/datasets/humaneval/HumanEval.jsonl.gz','rt') as handle:
        problem = json.loads(next(handle))
    rows, concurrent = [], []
    for name, resource in RESOURCES.items():
        records = {}
        for label, phase in [('serial',f'serial_{name}'),('parallel','parallel')]:
            folder = root/phase/name
            record = json.loads((folder/'results.jsonl').read_text())
            if not record.get('ok'):
                raise RuntimeError(record)
            validate_output(record, problem)
            write_json(folder/'output_validation.json', dict(humaneval_original_tests_passed=True))
            records[label] = record
        a,b = records['serial'],records['parallel']
        concurrent.append(b)
        row = dict(baseline=name, **resource, cpu_threads=16, serial_tpot_ms=a['tpot_ms'], parallel_tpot_ms=b['tpot_ms'],
                   tpot_change_pct=(b['tpot_ms']/a['tpot_ms']-1)*100,
                   serial_ttft_ms=a['first_token_ms'], parallel_ttft_ms=b['first_token_ms'],
                   serial_tokens=a['generated_tokens'], parallel_tokens=b['generated_tokens'],
                   same_output=a['output_text']==b['output_text'], output_tests_passed=True)
        rows.append(row)
    begin = max(r['request_start_monotonic'] for r in concurrent)
    end = min(r['request_end_monotonic'] for r in concurrent)
    overlap = max(0,end-begin)
    if overlap <= 0:
        raise RuntimeError('Inference requests did not overlap')
    details = dict(rows=rows, all_three_request_overlap_seconds=overlap,
                   overlap_fraction_by_baseline={r['baseline']:overlap/(r['request_end_monotonic']-r['request_start_monotonic']) for r in concurrent},
                   note='One request per system per condition. Full-request TPOT includes time after faster peers finish. No statistical significance claim.')
    write_json(root/'comparison.json', details)
    with (root/'comparison.csv').open('w') as handle:
        w=csv.DictWriter(handle,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(json.dumps(details, indent=2),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--worker',choices=list(RESOURCES))
    p.add_argument('--phase')
    p.add_argument('--summarize-only',action='store_true')
    args=p.parse_args()
    if args.worker:
        return worker(args)
    args.output_dir=args.output_dir.resolve()
    if not args.summarize_only:
        if args.output_dir.exists():
            raise RuntimeError('Use a fresh output directory so stale barrier files cannot release workers')
        args.output_dir.mkdir(parents=True)
        for name in RESOURCES:
            run_group(args.output_dir, f'serial_{name}', [name])
        run_group(args.output_dir, 'parallel', list(RESOURCES))
    summarize(args.output_dir)
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
