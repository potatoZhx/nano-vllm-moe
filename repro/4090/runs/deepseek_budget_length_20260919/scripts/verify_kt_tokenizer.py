from common import *
from transformers import AutoTokenizer
tok=AutoTokenizer.from_pretrained(str(MODEL),trust_remote_code=True,local_files_only=True)
checks={}
for exp in ('hbm','length'):
    p=ROOT/'metadata'/f'{exp}_requests.json';rows=json.loads(p.read_text())
    for r in rows:
        ids=tok.encode(r['raw_prompt']);assert ids==[tok.bos_token_id]+r['raw_ids'],r['request_id']
        r['kt_ids']=ids;checks[r['request_id']]=ids
    write(p,rows)
write(ROOT/'metadata/kt_tokenizer_verification.json',dict(bos_token_id=tok.bos_token_id,add_bos_token=tok.add_bos_token,requests=checks))
print('Verified native KT BOS + all 84 base token sequences')
