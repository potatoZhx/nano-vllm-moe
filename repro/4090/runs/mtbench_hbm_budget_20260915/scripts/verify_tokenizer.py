import subprocess
from common import *
requests=json.loads((ROOT/'metadata/requests.json').read_text());out={}
env=environment();env['CUDA_VISIBLE_DEVICES']=''
for req in requests:
    p=subprocess.run([str(REPOS['MoE-SpAc']/'build/bin/llama-tokenize'),'-m',str(ROOT/'models/B12.gguf'),
        '--ids','--no-bos','--no-escape','--log-disable','-p',req['rendered_prompt']],capture_output=True,text=True,env=env,check=True)
    ids=json.loads(p.stdout);assert ids==req['prompt_token_ids'],req['request_id'];out[req['request_id']]=ids
write(ROOT/'metadata/spac_tokenizer_verification.json',out)
print('Verified',len(out),'canonical prompts',flush=True)
