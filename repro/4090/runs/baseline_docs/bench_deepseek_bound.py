#!/usr/bin/env python3
"""Resource-only wrapper around the existing DeepSeek benchmark implementations."""
import importlib
import json
import os
from pathlib import Path
import sys
import time
from compare_deepseek_parallel import RESOURCES, bind_resources, write_json

name = os.environ['DEEPSEEK_BASELINE']
resource = RESOURCES[name]
cpus = bind_resources(resource)
module = importlib.import_module(f'bench_{name}_tpot')
original_build, original_sample = module.build_model, module.run_sample
repairs = []

def enforce_affinity():
    for path in Path('/proc/self/task').iterdir():
        tid = int(path.name)
        try:
            before = os.sched_getaffinity(tid)
            if not before.issubset(cpus):
                target = {sorted(cpus)[tid % len(cpus)]} if len(before) == 1 else cpus
                os.sched_setaffinity(tid, target)
                repairs.append(dict(tid=tid, before=sorted(before), after=sorted(target)))
        except ProcessLookupError:
            continue
    current = {}
    for path in Path('/proc/self/task').iterdir():
        try: current[path.name] = sorted(os.sched_getaffinity(int(path.name)))
        except ProcessLookupError: continue
    if any(not set(mask).issubset(cpus) for mask in current.values()):
        raise RuntimeError('Thread affinity escaped assigned resources')
    return current

def build(args):
    assert args.cpu_infer_threads == 16
    assert args.cpu_affinity == resource['cpus']
    assert args.cuda_visible_devices == str(resource['gpu'])
    b = original_build(args)
    info = dict(pid=os.getpid(), resource=resource, memory_policy='MPOL_BIND',
                torch_threads=b['torch'].get_num_threads(),
                torch_interop_threads=b['torch'].get_num_interop_threads(),
                thread_affinity=enforce_affinity(), affinity_repairs=repairs)
    assert info['torch_threads'] == 16
    if name == 'hybrimoe':
        from ktransformers.operators.cpuinfer import CPUInfer
        info['cpuinfer_threads'] = CPUInfer.cur_backend_thread_num
        assert info['cpuinfer_threads'] == 16
        info['method_variant'] = 'existing CPU routed experts; not paper hybrid method'
    write_json(args.output_dir / 'resources.json', info)
    return b

def sample(args, bundle, item, out_dir, ordinal):
    enforce_affinity()
    r = original_sample(args, bundle, item, out_dir, ordinal)
    masks = enforce_affinity()
    r.update(assigned_gpu=resource['gpu'], assigned_cpus=resource['cpus'],
             assigned_numa_node=resource['node'], cpu_compute_threads=16)
    write_json(out_dir/'resource_health.json', dict(time=time.time(), completed_ordinal=ordinal,
               thread_count=len(masks), all_within_assigned_cpus=True, affinity_repairs=repairs))
    return r

module.build_model, module.run_sample = build, sample
sys.argv[1:1] = ['--model-path','/data1/models/DeepSeek-V2-Lite','--no-chat-template']
if name == 'mixtral_offloading':
    sys.argv[1:1] = ['--main-size','208','--offload-size','1456','--offload-per-layer','56']
if name == 'moe_infinity':
    sys.argv[1:1] = ['--offload-path',os.environ['DEEPSEEK_INFINITY_OFFLOAD']]
if __name__ == '__main__':
    raise SystemExit(module.main())
