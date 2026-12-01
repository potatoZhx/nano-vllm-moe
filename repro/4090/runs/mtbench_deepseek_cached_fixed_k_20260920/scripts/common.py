import hashlib, importlib.util, json, os, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
HOME=Path('/home/linke')
MODEL=Path('/data1/models/DeepSeek-V2-Lite')
DATA=Path('/data1/datasets/mt_bench/question.jsonl')
LONG_DATA=Path('/data1/datasets/longbench_write_en_ge8000/requests.jsonl')
REPOS={'CACHED':ROOT/'cached-source','KTransformers':HOME/'ktransformers','MoE-SpAc':HOME/'MoE-SpAc'}
PYTHONS={'CACHED':HOME/'miniconda3/envs/nano_moe_refactor/bin/python','KTransformers':HOME/'miniconda3/envs/ktransformers/bin/python','MoE-SpAc':HOME/'MoE-SpAc/.venv/bin/python'}
BINARY=REPOS['MoE-SpAc']/'build-deepseek/bin/llama-speculative'
TARGET=Path('/data1/models/DeepSeek-V2-Lite-f16-cache4.gguf')
DRAFTER=Path('/data1/models/DeepSeek-V2-Lite-Q4_K_M.gguf')
SEED=20260719
EXPERT_BYTES=17301504
TOTAL_EXPERTS=1664
BUDGETS=[12,15,18,21,24]
LENGTHS=[1024,2048,4096,8192]
GIB=2**30
GUARD=256*2**20

def serial(v):
    if hasattr(v,'to_dict'):return v.to_dict()
    if hasattr(v,'item'):return v.item()
    return str(v)
def write(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=serial)+'\n');tmp.replace(path)
def digest(obj):return hashlib.sha256(json.dumps(obj,sort_keys=True,default=serial).encode()).hexdigest()
def file_hash(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
def environment():
    e=os.environ.copy()
    for k in list(e):
        if k.startswith(('NANOVLLM_','LLAMA_ARG_')):del e[k]
    e.update(LD_PRELOAD=str(ROOT/'affinity_guard.so'),CUDA_VISIBLE_DEVICES='1',PYTHONUNBUFFERED='1',TOKENIZERS_PARALLELISM='false',PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):e[k]='16'
    return e
