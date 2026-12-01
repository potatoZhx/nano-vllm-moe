"""Serial fixed-K experiment; refuses failed/partial groups rather than repeating them."""
import fcntl,subprocess,time,statistics
from common import *
PREVIOUS=HOME/'cached_latest_three_datasets_20260918'
KS=[2,3,4,6,8]
SLOTS={12:576,15:912,18:1296,21:1632,24:2016}

def hashes():
    return {str(p.relative_to(REPOS['CACHED'])):file_hash(p) for folder in ['nanovllm','configs','benchmarks/eval_tpot'] for p in (REPOS['CACHED']/folder).rglob('*') if p.is_file() and p.suffix in ['.py','.toml']}

def status(state,**kw):
    write(ROOT/'status.json',dict(state=state,updated_at=time.time(),**kw))

def ready():
    s=json.loads((PREVIOUS/'status.json').read_text())
    if s['state']=='needs_inspection':raise RuntimeError('Predecessor failed; inspect before proceeding')
    if s['state']!='complete':return False
    audit=json.loads((PREVIOUS/'audit.json').read_text())
    assert audit['recorded']==audit['expected']==314 and not audit['issues'] and audit['source_unchanged']
    summary=json.loads((PREVIOUS/'summary.json').read_text())
    assert {x['dataset']:x['count'] for x in summary}==dict(mmlu_pro=70,mt_bench=80,humaneval=164)
    rows=json.loads((PREVIOUS/'results.json').read_text());assert len(rows)==314
    for r in rows:
        if r['tpot_ms'] is not None:assert abs(r['tpot_ms']-r['decode_sec']*1000/(r['generated_tokens']-1))<1e-6
    used=int(subprocess.check_output(['nvidia-smi','-i','1','--query-gpu=memory.used','--format=csv,noheader,nounits']).decode().strip())
    if used>100:return False
    write(ROOT/'metadata/predecessor_check.json',dict(status=s,audit=audit,summary=summary,gpu_used_mib=used,checked_at=time.time()))
    return True

def run(b,k,startup=False):
    out=ROOT/('startup' if startup else 'main')/f'B{b}'/f'K{k}'
    done=out/'complete.json'
    if done.exists():
        assert json.loads(done.read_text())['ok'],f'Recorded failure: {out}'
        return
    assert not list(out.glob('*/result.json')),f'Partial group must not be repeated: {out}'
    out.mkdir(parents=True,exist_ok=True)
    cmd=[str(PYTHONS['CACHED']),str(ROOT/'scripts/worker.py'),'--hbm',str(b),'--slots',str(SLOTS[b]//48),'--util','.99','--k',str(k),'--out',str(out)]
    if startup:cmd+=['--startup-only']
    write(out/'launch_command.json',cmd)
    with (out/'worker.log').open('w') as f:
        p=subprocess.Popen(cmd,cwd=REPOS['CACHED'],env=environment(),stdout=f,stderr=subprocess.STDOUT)
        status('startup' if startup else 'running',budget=b,k=k,pid=p.pid,out=str(out))
        while p.poll() is None:time.sleep(5)
    assert p.returncode==0 and done.exists() and json.loads(done.read_text())['ok'],f'Worker failed: {out}; preserve failure and inspect measured non-cache overhead before changing slots'
    peak=json.loads((out/'gpu_memory_summary.json').read_text())['peak_bytes']
    physical=int(subprocess.check_output(['nvidia-smi','-i','1','--query-gpu=memory.total','--format=csv,noheader,nounits']).decode().strip())*2**20
    assert peak<=min(b*2**30,physical),f'Budget exceeded: {out}: {peak/2**30}'
    print(time.strftime('%F %T'),out.relative_to(ROOT),'complete',peak/2**30,flush=True)

def main():
    lock=(ROOT/'runner.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    try:
        frozen=ROOT/'metadata/source_hashes.json'
        if frozen.exists():assert hashes()==json.loads(frozen.read_text()),'Engine changed since preparation'
        else:write(frozen,hashes())
        status('waiting_for_predecessor')
        while not ready():time.sleep(30)
        run(24,8,True)
        for b in BUDGETS:
            for k in KS:
                run(b,k)
                subprocess.run([str(PYTHONS['CACHED']),str(ROOT/'scripts/report.py')],check=True)
        assert hashes()==json.loads(frozen.read_text()),'Engine source changed during run'
        subprocess.run([str(PYTHONS['CACHED']),str(ROOT/'scripts/report.py'),'--final'],check=True)
        subprocess.run([str(PYTHONS['MoE-SpAc']),str(ROOT/'scripts/plot.py')],check=True)
        status('complete',groups=25,requests=1000)
    except Exception as e:
        status('needs_inspection',error=str(e));raise

if __name__=='__main__':main()
