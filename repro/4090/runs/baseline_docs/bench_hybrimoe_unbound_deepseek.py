#!/usr/bin/env python3
"""CPU affinity ablation: same GPU2/NUMA1 memory and 16 compute threads."""
import ctypes,json,os
from pathlib import Path
import bench_hybrimoe_tpot as bench
lib=ctypes.CDLL('libnuma.so.1',use_errno=True)
lib.set_mempolicy.argtypes=[ctypes.c_int,ctypes.POINTER(ctypes.c_ulong),ctypes.c_ulong]
lib.set_mempolicy.restype=ctypes.c_long
mask=ctypes.c_ulong(2)
if lib.set_mempolicy(2,ctypes.byref(mask),64)!=0:raise OSError(ctypes.get_errno(),'set_mempolicy failed')
original=bench.build_model

def build(args):
    assert args.cpu_affinity=='' and args.cpu_infer_threads==16 and args.cuda_visible_devices=='2'
    b=original(args)
    from ktransformers.operators.cpuinfer import CPUInfer
    info=dict(cpu_affinity_setting=None,memory_policy='MPOL_BIND',memory_node=1,gpu=2,
              torch_threads=b['torch'].get_num_threads(),cpuinfer_threads=CPUInfer.cur_backend_thread_num,
              thread_affinity={p.name:sorted(os.sched_getaffinity(int(p.name))) for p in Path('/proc/self/task').iterdir()})
    assert info['torch_threads']==info['cpuinfer_threads']==16
    (args.output_dir/'resources.json').write_text(json.dumps(info,indent=2)+'\n')
    return b
bench.build_model=build
if __name__=='__main__':raise SystemExit(bench.main())
