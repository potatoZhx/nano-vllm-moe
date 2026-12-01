"""Dynamic-K affinity comparison, separate from fixed-K measurements."""
import fcntl,math,subprocess,time,statistics,csv
from common import *
from run import run,PHYSICAL,status
MODES=['bound','native']
BASE='affinity_dynamic_24g'
def trial(mode,slots,phase,revision):
    return run(24,0,slots,'affinity_'+phase,f'{BASE}/{phase}/r{revision}_slots_{slots}/{mode}',requests=['81','105'] if phase=='calibration' else 'all',affinity=mode)
def report(batch,slots,limit):
    rows=[];summary=[]
    for mode,g in zip(MODES,batch):
        rs=[json.loads((Path(g['path'])/str(i)/'result.json').read_text()) for i in range(81,121)]
        for r in rs:
            assert r['fixed_k'] is None and r['k_policy']=='dynamic' and r['expert_cache_slots']==slots and r['max_new_tokens']==256
            if r['generated_tokens']>1:assert abs(r['tpot_ms']-r['decode_time_ms']/(r['generated_tokens']-1))<1e-6
        rows.extend(rs);vals=[r['tpot_ms'] for r in rs if r['tpot_ms'] is not None]
        cfg=json.loads((Path(g['path'])/'resolved_config.json').read_text())
        assert cfg['draft_stop_policy']=='tpot' and cfg['acceptance_predictor_enabled'] and cfg['kt_num_threads']==16
        summary.append(dict(affinity=mode,mean_tpot_ms=statistics.mean(vals),valid_samples=len(vals),slots=slots,peak_gib=g['peak_bytes']/GIB))
    out=ROOT/BASE
    write(out/'results.json',rows);write(out/'summary.json',summary)
    for filename,data in [('per_request.csv',rows),('summary.csv',summary)]:
        with (out/filename).open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    delta=(summary[0]['mean_tpot_ms']/summary[1]['mean_tpot_ms']-1)*100
    text='# 24 GiB 动态 K 绑核对照\n\nDeepSeek-V2-Lite，MT-Bench 前40条（81–120），输出预算256，原生EOS；每组单次测量。两组CPUInfer均16线程，verify buckets 2–10完整预热，缓存容量相同。bound将所有线程限制在32–63并保留专家独占物理核；native不额外限制进程affinity且不加载affinity interposer，CPUInfer仍使用原生绑核。\n\n|模式|平均 TPOT ms|有效请求|缓存槽数|显存峰值 GiB|\n|---|---|---|---|---|\n'
    for s in summary:text+=f"|{s['affinity']}|{s['mean_tpot_ms']:.3f}|{s['valid_samples']}|{s['slots']}|{s['peak_gib']:.3f}|\n"
    text+=f'\nbound相对native的平均TPOT变化：{delta:+.2f}%。单次测量不能量化重复实验误差；动态K路径和输出长度可能随计时反馈改变。此对照不计入固定K正式结果。\n'
    (out/'REPORT.md').write_text(text)
    write(out/'audit.json',dict(ok=True,groups=2,requests=len(rows),slots=slots,admission_limit_bytes=limit,bound_relative_tpot_percent=delta))
    print(text,flush=True)
def main():
    lock=(ROOT/'runner.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    limit=min(24*GIB,PHYSICAL)-GUARD;maximum=1092;overhead=0;observations=[]
    slots=maximum
    for rev in range(43):
        batch=[trial(m,slots,'calibration',rev) for m in MODES];observations.extend(batch)
        write(ROOT/BASE/'calibration_observations.json',observations)
        successful=[r for r in batch if r['ok']]
        overhead=max([overhead]+[r['peak_bytes']-slots*EXPERT_BYTES for r in successful])
        if len(successful)<2:maximum=min(maximum,slots-26)
        candidate=min(maximum,26*math.floor((limit-overhead)/(26*EXPERT_BYTES)))
        if candidate<26:raise RuntimeError('24 GiB comparison infeasible at minimum capacity')
        if len(successful)==2 and slots==candidate and all(r['peak_bytes']<=limit for r in successful):
            write(ROOT/BASE/'capacity.json',dict(slots=slots,noncache_bytes=overhead,limit_bytes=limit,guard_bytes=GUARD,evidence=batch))
            formal=[trial(m,slots,'formal',rev) for m in MODES]
            if all(r['ok'] and r['peak_bytes']<=limit for r in formal):
                report(formal,slots,limit);status(state='affinity_comparison_complete',report=str(ROOT/BASE/'REPORT.md'));return
            write(ROOT/BASE/f'rejected_r{rev}.json',formal);maximum=slots-26;candidate=maximum
        slots=candidate if candidate!=slots else slots-26
    raise RuntimeError('Comparison capacity did not converge')
if __name__=='__main__':
    try:main()
    except Exception as e:status(state='needs_inspection',error=str(e));raise
