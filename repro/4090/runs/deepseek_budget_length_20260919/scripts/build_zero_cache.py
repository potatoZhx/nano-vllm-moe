"""Private CPU backend shim for absent optional prefetch tensors, preserving native weights."""
import shutil,subprocess
from common import *
source=ROOT/'spac-zero-source';source.mkdir(exist_ok=True)
repo=REPOS['MoE-SpAc']
files=subprocess.check_output(['git','-C',str(repo),'ls-files','-z']).decode().split('\0')
for name in files:
    if not name or not (repo/name).is_file():continue
    dest=source/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(repo/name,dest)
p=source/'ggml/src/ggml-cpu/ggml-cpu.c';old=p.read_text()
needle='''                } else {
                    not_used = true;
                }

                assert(i02 >= 0 && i02 < GGML_MAX_PREFETCH_NUM);'''
replacement='''                } else {
                    // Experiment-local zero-cache mode: without prefetch tensors the
                    // scheduler retains normal (nonnegative) expert IDs. Compute all
                    // CPU experts instead of treating them as GPU cache hits.
                    const char * zero_cache = getenv("MOE_SPAC_ZERO_CACHE");
                    not_used = !(zero_cache && strcmp(zero_cache, "1") == 0);
                }

                assert(i02 >= 0 && i02 < GGML_MAX_PREFETCH_NUM);'''
assert old.count(needle)==1;p.write_text(old.replace(needle,replacement))
write(ROOT/'metadata/zero_cache_patch.json',dict(file=str(p),before=file_hash(repo/'ggml/src/ggml-cpu/ggml-cpu.c'),after=file_hash(p),old=needle,new=replacement,scope='only zero-cache child process; positive-cache runs use original native libraries'))
subprocess.run(['cmake','-S',str(source),'-B',str(ROOT/'spac-zero-build'),'-DGGML_CUDA=OFF','-DCMAKE_BUILD_TYPE=Release','-DMOE_SPAC_NLAYERS=27','-DMOE_SPAC_NEXPERTS=64','-DLLAMA_CURL=OFF'],check=True)
subprocess.run(['cmake','--build',str(ROOT/'spac-zero-build'),'--target','ggml-cpu','-j','16'],check=True)
# Only override CPU library. Retain the original DeepSeek binary/base/CUDA/llama libraries.
lib=ROOT/'zero-cache-lib';lib.mkdir(exist_ok=True)
shutil.copy2(ROOT/'spac-zero-build/bin/libggml-cpu.so',lib/'libggml-cpu.so')
write(ROOT/'metadata/zero_cache_library.json',dict(path=str(lib/'libggml-cpu.so'),sha256=file_hash(lib/'libggml-cpu.so')))
