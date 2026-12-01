import subprocess
from common import *
code='''import json,sys,site,glob,hashlib
import torch,transformers,numpy
libs={}
for root in site.getsitepackages():
 for pat in ('/kt_kernel/*.so','/cpuinfer_ext*.so','/ktransformers_ext*.so'):
  for p in glob.glob(root+pat):
   h=hashlib.sha256()
   with open(p,'rb') as f:
    for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
   libs[p]=h.hexdigest()
print(json.dumps(dict(python=sys.version,torch=torch.__version__,cuda=torch.version.cuda,transformers=transformers.__version__,numpy=numpy.__version__,cpu_extension_hashes=libs)))'''
for system,python in PYTHONS.items():
    e=os.environ.copy();e.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    p=subprocess.run(['taskset','-c','0-15',str(python),'-c',code],env=e,capture_output=True,text=True)
    write(ROOT/'metadata'/f'{system}_dependencies.json',dict(returncode=p.returncode,stdout=p.stdout,stderr=p.stderr))
    freeze=subprocess.check_output(['taskset','-c','0-15',str(python),'-m','pip','freeze'],env=e,text=True)
    (ROOT/'metadata'/f'{system}_pip_freeze.txt').write_text(freeze)
