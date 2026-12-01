import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HOME = Path('/home/linke')
MODEL = Path('/data1/models/Qwen3-30B-A3B')
DATA = Path('/data1/datasets/mt_bench/question.jsonl')
REPOS = {'CACHED': HOME/'nano-vllm-moe-dynamic-k-adaptive',
         'KTransformers': HOME/'ktransformers', 'MoE-SpAc': HOME/'mtbench_hbm_budget_20260915/MoE-SpAc'}
PYTHONS = {'CACHED': HOME/'miniconda3/envs/nano_moe/bin/python',
           'KTransformers': HOME/'miniconda3/envs/ktransformers/bin/python',
           'MoE-SpAc': HOME/'MoE-SpAc/.venv/bin/python'}
SEED = 20260719
CONTEXT = 8192
BUDGETS = [12,15,18,21,24]
EXPERT_BYTES = 9437184

def serial(value):
    if hasattr(value, 'to_dict'):
        return value.to_dict()
    if hasattr(value, 'item'):
        return value.item()
    return str(value)

def write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=serial)+'\n')
    tmp.replace(path)

def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=serial).encode()).hexdigest()

def file_hash(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8*1024*1024), b''):
            h.update(block)
    return h.hexdigest()

def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod

def environment():
    env = os.environ.copy()
    for k in list(env):
        if k.startswith('NANOVLLM_') or k.startswith('LLAMA_ARG_'):
            del env[k]
    env.update(CUDA_VISIBLE_DEVICES='1', PYTHONUNBUFFERED='1',
               TOKENIZERS_PARALLELISM='false', PYTHONDONTWRITEBYTECODE='1',
               HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        env[k] = '16'
    return env
