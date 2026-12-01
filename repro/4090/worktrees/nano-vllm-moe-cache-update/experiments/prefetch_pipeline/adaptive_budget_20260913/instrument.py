"""Native expert-body and asynchronous graph-launch annotation, process-local."""
import ctypes
import hashlib
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
PINNED_SHA256 = '4d685aa9326feed6133d4a8dd1cd5c46307c4b8fe5c551c398436161dff462d5'


class NativeTrace:
    def __init__(self):
        from kt_kernel import kt_kernel_ext
        binary = Path(kt_kernel_ext.__file__)
        actual = hashlib.sha256(binary.read_bytes()).hexdigest()
        if actual != PINNED_SHA256:
            raise RuntimeError(f'Unsupported native ABI: {binary}, SHA256={actual}')
        library = HERE / 'native_trace.so'
        if not library.exists() or library.stat().st_mtime < (HERE / 'native_trace.cpp').stat().st_mtime:
            subprocess.run(['g++', '-std=c++17', '-O2', '-shared', '-fPIC',
                '-I/usr/local/cuda/include', str(HERE / 'native_trace.cpp'),
                '-o', str(library), '-ldl', '-pthread'], check=True)
        self.lib = ctypes.CDLL(str(library))
        self.lib.trace_wrap.argtypes = [ctypes.c_size_t] * 4 + [ctypes.c_int]
        self.lib.trace_wrap.restype = ctypes.c_void_p
        self.lib.trace_enabled.argtypes = [ctypes.c_int]
        self.callback = ctypes.cast(self.lib.trace_callback, ctypes.c_void_p).value
        self.sync_callback = ctypes.cast(self.lib.trace_sync_callback, ctypes.c_void_p).value
        self.lib.trace_wrap_sync.argtypes = [ctypes.c_size_t,ctypes.c_size_t,ctypes.c_int]
        self.lib.trace_wrap_sync.restype = ctypes.c_void_p
        self.current_layer = -1
        self.base = None
        self.abi = dict(binary=str(binary), sha256=actual, version='0.6.2.post4',
                        task_callback_offset='0x9c0c0', enqueue_offset='0x2f70b0',
                        forward_offset='0xdd540', sync_offset='0x2f7160')

    def wrap(self, task, mask, layer):
        class DlInfo(ctypes.Structure):
            _fields_ = [('name', ctypes.c_char_p), ('base', ctypes.c_void_p),
                        ('symbol', ctypes.c_char_p), ('address', ctypes.c_void_p)]
        info = DlInfo()
        assert ctypes.CDLL(None).dladdr(ctypes.c_void_p(task[0]), ctypes.byref(info))
        if task[0] - info.base != 0x9c0c0:
            raise RuntimeError('Unexpected native forward-task callback')
        ptr = self.lib.trace_wrap(task[0], task[1], info.base, mask, layer)
        self.base = info.base
        self.current_layer = layer
        return self.callback, ptr

    def install_sync(self):
        from kt_kernel import kt_kernel_ext
        original = kt_kernel_ext.CPUInfer.sync_with_cuda_stream
        submit = kt_kernel_ext.CPUInfer.submit_with_cuda_stream
        tracer = self
        def sync(runtime, stream, remaining=0):
            if tracer.base is None:
                return original(runtime, stream, remaining)
            args = tracer.lib.trace_wrap_sync(tracer.base, remaining, tracer.current_layer)
            return submit(runtime, stream, (tracer.sync_callback,args))
        kt_kernel_ext.CPUInfer.sync_with_cuda_stream = sync

    def install(self):
        from nanovllm.layers.fuse_moe.kt_direct_backend import KtDirectCpuMoeBackend
        original = KtDirectCpuMoeBackend._make_forward_task
        tracer = self
        def annotated(backend, **kwargs):
            task = original(backend, **kwargs)
            return tracer.wrap(task, backend.gpu_expert_mask_cpu.data_ptr(), backend.layer_idx)
        KtDirectCpuMoeBackend._make_forward_task = annotated
        self.install_sync()

    def enable(self, enabled):
        self.lib.trace_enabled(int(enabled))


def annotate_graphs(runner):
    import torch
    boundaries = {}
    class Graph:
        def __init__(self, graph, label):
            self.graph, self.label = graph, label
        def replay(self):
            with torch.cuda.nvtx.range(self.label):
                return self.graph.replay()
        def __getattr__(self, name):
            return getattr(self.graph, name)
    for phase, graph_attr, boundary_attr in (
            ('draft', 'draft_segment_graphs', 'draft_segment_boundaries'),
            ('verify', 'verify_kt_hybrid_segment_graphs', 'verify_kt_hybrid_segment_boundaries')):
        graphs = getattr(runner, graph_attr)
        bounds = getattr(runner, boundary_attr)
        boundaries[phase] = bounds
        for bucket, group in graphs.items():
            for segment, graph in enumerate(group):
                lo, hi = bounds[bucket][segment]
                group[segment] = Graph(graph, f'graph:{phase}:B{bucket}:S{segment}:L{lo}-{hi}')
    return boundaries
