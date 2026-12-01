import subprocess
from common import *
def hashes():
    return {str(p.relative_to(REPOS['CACHED'])):file_hash(p) for folder in ['nanovllm','configs','benchmarks/eval_tpot'] for p in (REPOS['CACHED']/folder).rglob('*') if p.is_file() and p.suffix in ['.py','.toml']}
def main():
    commit=subprocess.check_output(['git','-C',str(REPOS['CACHED']),'rev-parse','HEAD'],text=True).strip();assert commit.startswith('45bf1da')
    prior=HOME/'deepseek_budget_length_20260919/metadata'
    expected=json.loads((prior/'model_binary_hashes.json').read_text())
    actual={str(p):file_hash(p) for p in MODEL.iterdir() if p.is_file()}
    for p,h in actual.items():
        if p in expected:assert h==expected[p],p
    write(ROOT/'metadata/model_hashes.json',actual)
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(str(MODEL),trust_remote_code=True,local_files_only=True)
    reqs=json.loads((ROOT/'metadata/hbm_requests.json').read_text())
    for r in reqs:assert tok.encode(r['cached_prompt'],add_special_tokens=False)==r['cached_ids']
    write(ROOT/'metadata/source_hashes.json',hashes())
    write(ROOT/'metadata/prepared.json',dict(commit=commit,requests=[r['request_id'] for r in reqs],calibration_requests=['81',max(reqs,key=lambda r:len(r['cached_ids']))['request_id']],model_tokenizer_verified=True,source_dataset_sha256=file_hash(DATA)))
if __name__=='__main__':main()
