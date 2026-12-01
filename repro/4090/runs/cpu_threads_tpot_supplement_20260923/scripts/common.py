"""Shared, experiment-local protocol; framework repositories are read-only."""
from __future__ import annotations
import ctypes, hashlib, importlib.util, json, os, sys, threading, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = Path('/home/linke')
SCRIPTS = ROOT / 'scripts'
BASELINE = BASE / 'cpu_threads_tpot_20260922'
SOURCES = BASELINE / 'sources'
HISTORICAL = BASE / 'nano-vllm-moe-dynamic-k-adaptive/results/deepseek_no_reroute_rebench_20260921'
NANO = BASE / 'nano-vllm-moe-dynamic-k-adaptive'
KT = BASE / 'ktransformers'
SPAC = BASE / 'MoE-SpAc'
DATA = Path('/data1/datasets/mt_bench/question.jsonl')
MODELS = {'qwen': Path('/data1/models/Qwen3-30B-A3B'), 'deepseek': Path('/data1/models/DeepSeek-V2-Lite')}
PYTHONS = {'nano': BASE/'miniconda3/envs/nano_moe_refactor/bin/python',
           'kt': BASE/'miniconda3/envs/ktransformers/bin/python', 'spac': SPAC/'.venv/bin/python'}
SPAC_REPOS = {'qwen': BASE/'mtbench_hbm_budget_20260915/MoE-SpAc', 'deepseek': SPAC}
SPAC_BUILDS = {'qwen': SPAC_REPOS['qwen']/'build', 'deepseek': SPAC/'build-deepseek'}
TARGETS = {'qwen': BASE/'mtbench_legacy_config_budget_20260917/models/slots_1106.gguf',
           'deepseek': Path('/data1/models/DeepSeek-V2-Lite-f16-cache4.gguf')}
DRAFTERS = {'qwen': Path('/data1/models/Qwen3-4B-Q8_0.gguf'), 'deepseek': Path('/data1/models/DeepSeek-V2-Lite-Q4_K_M.gguf')}
SLOTS = {'nano': {'qwen': 2016, 'deepseek': 1092}, 'kt': {'qwen': 0, 'deepseek': 0}, 'spac': {'qwen': 1106, 'deepseek': 256}}
EXPERTS = {'qwen': 6144, 'deepseek': 1664}
THREADS = [4, 8, 16, 24, 32, 64]
GPU = 1
SEED = 20260719
ENV_THREADS = ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS')

def serial(v):
    if hasattr(v, 'to_dict'): return v.to_dict()
    if hasattr(v, 'item'): return v.item()
    return str(v)

def write(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=serial) + '\n')
    tmp.replace(path)

def read(path): return json.loads(Path(path).read_text())
def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8*1024*1024), b''): h.update(block)
    return h.hexdigest()

def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); sys.modules[name] = m; spec.loader.exec_module(m)
    return m

def environment(n):
    e = os.environ.copy()
    for k in list(e):
        if k.startswith(('NANOVLLM_', 'LLAMA_ARG_', 'OMP_', 'GOMP_', 'KMP_')) or k in ('LD_PRELOAD', 'PYTHONPATH', 'CUDA_VISIBLE_DEVICES', 'LD_LIBRARY_PATH'):
            e.pop(k)
    e.update({k: str(n) for k in ENV_THREADS})
    e.update(CUDA_VISIBLE_DEVICES=str(GPU), PYTHONUNBUFFERED='1', PYTHONDONTWRITEBYTECODE='1',
             TOKENIZERS_PARALLELISM='false', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', OMP_DYNAMIC='FALSE')
    return e

def job_environment(job):
    e = environment(job['threads'])
    if job['variant'] == 'three_dataset':
        e.update({k: '1' for k in ENV_THREADS})
        e.update({f'NANOVLLM_DEEPSEEK_{k}': '1' for k in ('FUSED_QKV', 'ROUTE_PLAN', 'ROUTE_GEMM')})
    elif job['variant'] == 'taskset':
        for k in list(e):
            if k.startswith(('OMP_', 'GOMP_', 'KMP_', 'MKL_', 'OPENBLAS_', 'NUMEXPR_', 'GGML_')):
                e.pop(k)
    return e

def job_key(job):
    return f"{job['variant']}/{job['model']}/{job['system']}/T{job['threads']:02d}"

def expected_affinity(job):
    if job['variant'] == 'taskset':
        return list(range(job['threads']))
    if job['variant'] == 'three_dataset':
        return list(range(64))
    return list(range(os.cpu_count()))

def thread_snapshot(pid):
    rows = []
    for p in sorted(Path(f'/proc/{pid}/task').glob('*/status')):
        try:
            fields = dict(line.split(':', 1) for line in p.read_text().splitlines() if ':' in line)
            cpus = sorted(os.sched_getaffinity(int(p.parent.name)))
            rows.append(dict(tid=int(p.parent.name), name=fields['Name'].strip(), cpus=cpus))
        except (OSError, ProcessLookupError): pass
    return rows

def validate_experts(rows, n):
    workers = [r for r in rows if r['name'].startswith('numa_')]
    assert len(workers) == n, f'Expected {n} expert workers, found {len(workers)}'
    assert all(len(r['cpus']) == 1 for r in workers), 'Expert workers must have native single-core affinity'
    cores = []
    for r in workers:
        p = Path(f"/sys/devices/system/cpu/cpu{r['cpus'][0]}/topology")
        cores.append((int((p/'physical_package_id').read_text()), int((p/'core_id').read_text())))
    assert len(set(cores)) == n, 'Expert workers collide on physical cores'
    return dict(expert_workers=n, distinct_physical_cores=len(set(cores)), expert_cpus=[r['cpus'][0] for r in workers], auxiliary_threads=len(rows)-n)

class Monitor:
    class Info(ctypes.Structure):
        _fields_ = [('total', ctypes.c_ulonglong), ('free', ctypes.c_ulonglong), ('used', ctypes.c_ulonglong)]
    def __init__(self, out):
        self.out = Path(out); self.phase = 'load'; self.peaks = {}; self.error = None
        self.lib = ctypes.CDLL('libnvidia-ml.so.1'); assert self.lib.nvmlInit_v2() == 0
        self.handle = ctypes.c_void_p(); assert self.lib.nvmlDeviceGetHandleByIndex_v2(GPU, ctypes.byref(self.handle)) == 0
        self.stop = threading.Event(); self.thread = threading.Thread(target=self.run, daemon=True); self.thread.start()
    def used(self):
        x = self.Info(); assert self.lib.nvmlDeviceGetMemoryInfo(self.handle, ctypes.byref(x)) == 0
        return x.used
    def run(self):
        try:
            with (self.out/'gpu_memory.jsonl').open('w') as f:
                while not self.stop.is_set():
                    phase = self.phase; used = self.used(); self.peaks[phase] = max(used, self.peaks.get(phase, 0))
                    f.write(json.dumps(dict(time=time.time(), phase=phase, used_bytes=used))+'\n'); f.flush()
                    self.stop.wait(.5)
        except Exception as exc: self.error = repr(exc)
    def finish(self):
        self.stop.set(); self.thread.join()
        write(self.out/'gpu_memory_summary.json', dict(peak_bytes=max(self.peaks.values(), default=0), phases=self.peaks, interval_seconds=.5, error=self.error))
        assert self.error is None, self.error
