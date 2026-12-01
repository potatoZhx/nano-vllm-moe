import os,time,json
from pathlib import Path
os.sched_setaffinity(0,set(range(32,64)))
from kt_kernel import kt_kernel_ext
c=kt_kernel_ext.WorkerPoolConfig();c.subpool_count=1;c.subpool_numa_map=[0];c.subpool_thread_count=[16]
pool=kt_kernel_ext.CPUInfer(c)
time.sleep(.2)
rows=[]
for f in Path('/proc/self/task').glob('*/status'):
    allowed=os.sched_getaffinity(int(f.parent.name));rows.append(dict(tid=f.parent.name,cpus=sorted(allowed)))
assert all(set(r['cpus'])<=set(range(32,64)) for r in rows),rows
single=[r for r in rows if len(r['cpus'])==1]
assert len(single)>=16,single
print('PASS: actual kt_kernel CPUInfer 16 workers all pinned within 32-63',json.dumps(single))
