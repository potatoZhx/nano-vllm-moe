import json,pathlib,os,subprocess
root=pathlib.Path('/home/linke/nano-vllm-moe-unified');out=pathlib.Path('/home/linke/benchmark_outputs/deepseek_operator_comparison_20260910')
src=root/'results/model_free_dynamic_k_optimization_20260908/e143_deepseek_per_layer_capacity065625_k9_candidate/deepseek/slots_042_ratio_0p656250/repeat_00/fixed_k8/summary.json'
d=json.load(src.open()); cmd=['/home/linke/miniconda3/envs/nano_moe_refactor/bin/python']+d['metadata']['argv'];cmd[cmd.index('--output-dir')+1]=str(out/'full_model_verify_profile');cmd[cmd.index('--dist-port-base')+1]='36390'
env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']='0';env['PYTHONPATH']=str(root);env['NANOVLLM_DRAFT_OP_EVENT_TIMING']='0';env['NANOVLLM_VERIFY_OP_EVENT_TIMING']='1'
cmd += ['--preserve-optimized-env', 'true']
json.dump({'command':cmd,'extra_env':{k:env[k] for k in ['CUDA_VISIBLE_DEVICES','NANOVLLM_DRAFT_OP_EVENT_TIMING','NANOVLLM_VERIFY_OP_EVENT_TIMING']},'note':'Instrumented diagnostic on current checkout; explicit sync changes overlap, not a TPOT comparison'},open(out/'verify_profile_command.json','w'),indent=2)
with open(out/'full_model_verify_profile.log','w') as f:r=subprocess.run(cmd,cwd=root,env=env,stdout=f,stderr=subprocess.STDOUT)
print(r.returncode)
