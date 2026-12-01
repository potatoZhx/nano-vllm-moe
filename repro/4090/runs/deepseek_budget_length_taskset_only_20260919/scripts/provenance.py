import subprocess
from common import *
info={}
for name,cmd in [('gpu',['nvidia-smi','-q']),('cpu',['lscpu']),('native_linkage',['ldd',str(BINARY)])]:
    info[name]=subprocess.check_output(cmd,text=True)
info['native_libraries']={str(p):file_hash(p) for p in BINARY.parent.glob('*.so*') if p.is_file()}
info['scripts']={p.name:file_hash(p) for p in (ROOT/'scripts').iterdir() if p.suffix in ('.py','.c','.cpp')}
info['private_libraries']={str(p):file_hash(p) for p in (ROOT/'affinity_guard.so',ROOT/'zero-cache-lib/libggml-cpu.so')}
info['python_versions']={s:subprocess.check_output([str(p),'--version'],text=True).strip() for s,p in PYTHONS.items()}
write(ROOT/'metadata/runtime_provenance.json',info)
# Resolve defaults with the same parser object library used by the native binary.
# This helper never loads a model; its output is parser configuration evidence.
env=environment();env['CUDA_VISIBLE_DEVICES']=''
helper=ROOT/'native_thread_defaults'
probe=subprocess.run(['taskset','-c','32-63',str(helper)],env=env,capture_output=True,text=True,check=True)
write(ROOT/'metadata/native_thread_defaults.json',dict(resolved=json.loads(probe.stdout.splitlines()[-1]),stdout=probe.stdout,stderr=probe.stderr,helper_sha256=file_hash(helper),common_library_sha256=file_hash(REPOS['MoE-SpAc']/'build-deepseek/common/libcommon.a'),method='same compiled libcommon.a parser as native executable, no thread flags, taskset 32-63; no model loaded'))
