import sys,os,json,time,importlib.util
from pathlib import Path
out=Path(sys.argv[1]);out.mkdir(exist_ok=True)
os.sched_setaffinity(0,set(range(32,64)))
sys.path.insert(0,'/home/linke/ktransformers')
p=Path('/home/linke/ktransformers/sosp25-ae/ktransformers-utils/bench_deepseek_v2_lite_cpu_experts_dataset_tpot.py')
spec=importlib.util.spec_from_file_location('adapter',p);b=importlib.util.module_from_spec(spec);spec.loader.exec_module(b)
sys.argv=['probe'];a=b.shared.parse_args();a.model_path=Path('/data1/models/DeepSeek-V2-Lite');a.rule_path=b.DEFAULT_RULE_PATH
a.max_new_tokens=64;a.max_context_length=4096;a.sample=True;a.temperature=.6;a.top_k=20;a.top_p=.95;a.seed=123;a.prompt_format='raw';a.cpu_affinity='32-63';a.threads_env=a.cpu_infer_threads=16
b.shared.configure_thread_env(16);r=b.DeepSeekV2LiteCpuExpertsRunner(a);r.load()
rows=[]
for x in Path('/proc/self/task').glob('*/status'):
 try:
  fields=dict(line.split(':',1) for line in x.read_text().splitlines() if ':' in line)
  rows.append(dict(tid=x.parent.name,name=fields['Name'].strip(),cpus=sorted(os.sched_getaffinity(int(x.parent.name)))))
 except ProcessLookupError:pass
(out/'affinity.json').write_text(json.dumps(rows,indent=2))
a.max_new_tokens=4;r.generate('Explain how a database index works.',123);a.max_new_tokens=64
req=json.loads(Path('/home/linke/deepseek_budget_length_20260919/metadata/hbm_requests.json').read_text())[0]
for i in range(2):
 result=r.generate(req['raw_prompt'],123);(out/f'result_{i}.json').write_text(json.dumps(result,indent=2));print('RESULT',i,result['generated_tokens'],result['decode_tpot_ms'],flush=True)
