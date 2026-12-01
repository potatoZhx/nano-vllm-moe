import os,sys,json,pathlib,ctypes,collections,time
root=pathlib.Path(__file__).parent
sys.path[:0]=['/home/linke/baseline_docs','/home/linke/HybriMoE']
lib=ctypes.CDLL('libnuma.so.1',use_errno=True);lib.set_mempolicy.argtypes=[ctypes.c_int,ctypes.POINTER(ctypes.c_ulong),ctypes.c_ulong];mask=ctypes.c_ulong(1<<int(os.getenv('DIAG_NUMA_NODE','0')));assert lib.set_mempolicy(2,ctypes.byref(mask),64)==0
import bench_hybrimoe_tpot as bench
raise SystemExit(bench.main())
