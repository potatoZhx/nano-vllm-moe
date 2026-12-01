import subprocess
from common import *
info={}
for name,cmd in [('gpu',['nvidia-smi','-q']),('cpu',['lscpu']),('native_linkage',['ldd',str(BINARY)])]:
    info[name]=subprocess.check_output(cmd,text=True)
info['native_libraries']={str(p):file_hash(p) for p in BINARY.parent.glob('*.so*') if p.is_file()}
info['scripts']={p.name:file_hash(p) for p in (ROOT/'scripts').iterdir() if p.suffix in ('.py','.c','.cpp')}
info['private_libraries']={str(p):file_hash(p) for p in (ROOT/'affinity_guard.so',ROOT/'affinity_guard_kt_unique.so',ROOT/'zero-cache-lib/libggml-cpu.so')}
info['python_versions']={s:subprocess.check_output([str(p),'--version'],text=True).strip() for s,p in PYTHONS.items()}
write(ROOT/'metadata/runtime_provenance.json',info)
