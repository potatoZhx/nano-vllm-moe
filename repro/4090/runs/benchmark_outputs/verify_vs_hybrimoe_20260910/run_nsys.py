import os,sys,json,pathlib,subprocess,argparse
p=argparse.ArgumentParser();p.add_argument('name');p.add_argument('--backend',default='avx2_bf16');p.add_argument('--auto',action='store_true');p.add_argument('--execution-profile',action='store_true');p.add_argument('--samples',default='8');p.add_argument('--temperature',default='0');p.add_argument('--extra',nargs=argparse.REMAINDER,default=[]);a=p.parse_args()
root=pathlib.Path('/home/linke/nano-vllm-moe-unified');base=pathlib.Path(__file__).parent;out=base/a.name
if out.exists():raise RuntimeError('Output exists: '+str(out))
out.mkdir();env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES='2',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONPATH=str(root))
for key in list(env):
 if key.startswith('NANOVLLM_'):del env[key]
if a.execution_profile:env['NANOVLLM_VERIFY_COST_MODEL_PROFILE']='1'
env['NANOVLLM_VERIFY_OP_EVENT_TIMING']='0'
args=['--model-path','/data1/models/DeepSeek-V2-Lite','--engine-config','auto','--optimized-config','deepseek_v2_lite_model_free_k9' if a.auto else 'deepseek_v2_lite_fixed_k4','--dataset','mmlu_pro','--num-samples',a.samples,'--sample-offset','0','--max-input-tokens','447','--max-model-len','512','--max-num-batched-tokens','512','--output-lens','64','--cache-ratios','0.65625','--temperature',a.temperature,'--decode-driver','generate','--engine-profile','true','--engine-profile-cuda-sync','false','--collect-profile','true','--save-profile-json','true','--save-token-ids','true','--reset-seed-after-warmup','true','--warmup-verify-buckets','true','--reset-profile-before-request','true','--fail-on-output-validation-error','true','--skip-existing','false','--kt-num-threads','16','--kt-numa-nodes','0','--kt-direct-backend',a.backend,'--dist-port-base','37370','--output-dir',str(out)]
if not a.auto:args+=['--max-draft-tokens-values','8','--verify-cuda-graph-bucket-steps','9']
if a.backend.startswith('llamafile'):
 args+=['--kt-llamafile-extension-path','/home/linke/ktransformers/build/lib.linux-x86_64-cpython-312/cpuinfer_ext.cpython-312-x86_64-linux-gnu.so']
args+=['--mmlu-pro-path','/home/linke/benchmark_outputs/deepseek_full_parallel_20260909T105959Z/mmlu_pro_validation.jsonl']
if a.execution_profile:args+=['--verify-cost-model-profile','true']
args+=a.extra
# Set allocation policy before importing torch/model loader. CPUInfer binds its own worker pool.
bootstrap="import ctypes,runpy; lib=ctypes.CDLL('libnuma.so.1',use_errno=True); lib.set_mempolicy.argtypes=[ctypes.c_int,ctypes.POINTER(ctypes.c_ulong),ctypes.c_ulong]; mask=ctypes.c_ulong(1); assert lib.set_mempolicy(2,ctypes.byref(mask),64)==0; runpy.run_path('/home/linke/benchmark_outputs/verify_vs_hybrimoe_20260910/capture_nsys.py'); runpy.run_path('/home/linke/nano-vllm-moe-unified/scripts/bench_eval_workload_tpot.py',run_name='__main__')"
cmd=['/usr/local/cuda-13.0/bin/nsys','profile','--trace=cuda,osrt','--sample=none','--cpuctxsw=none','--cuda-graph-trace=node','--capture-range=cudaProfilerApi','--capture-range-end=stop','--output='+str(out/'trace'),'/home/linke/miniconda3/envs/nano_moe_refactor/bin/python','-c',bootstrap]+args
manifest={'command':cmd,'env':{k:env[k] for k in ['CUDA_VISIBLE_DEVICES','OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']},'revision':subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip(),'diff':subprocess.check_output(['git','diff'],cwd=root,text=True),'memory_node':0,'execution_profile':a.execution_profile}
(out/'invocation.json').write_text(json.dumps(manifest,indent=2))
with (out/'run.log').open('w') as f:r=subprocess.run(cmd,cwd=root,env=env,stdout=f,stderr=subprocess.STDOUT)
print(a.name,'exit',r.returncode,flush=True)
if (out/'summary.json').exists():
 d=json.load((out/'summary.json').open());print(json.dumps(d['summaries']),flush=True)
sys.exit(r.returncode)
