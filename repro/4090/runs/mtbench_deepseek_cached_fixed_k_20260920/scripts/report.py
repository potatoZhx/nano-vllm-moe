import csv,statistics,sys
from common import *
from prepare import hashes
try:
    import matplotlib
except ModuleNotFoundError:
    os.execv(str(PYTHONS['KTransformers']),[str(PYTHONS['KTransformers']),__file__,*sys.argv[1:]])
KS=[1,2,3,4,6,8]
def csvwrite(path,rows):
    if not rows:return
    with path.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
    rows=[];summaries=[];failures=[];issues=[];groups=0
    for b in BUDGETS:
        p=ROOT/f'accepted/B{b}.json'
        if not p.exists():continue
        a=json.loads(p.read_text())
        if a['status']!='ok':failures.extend(dict(budget=b,k=k,evidence=a) for k in KS);continue
        assert len(a['groups'])==6
        for g in a['groups']:
            path=Path(g['path']);rs=[]
            assert g['peak_bytes']<=a['capacity']['limit_bytes']
            assert json.loads((path/'request_order.json').read_text())==list(map(str,range(81,121)))
            cfg=json.loads((path/'resolved_config.json').read_text())
            assert cfg['draft_stop_policy']=='none' and not cfg['acceptance_predictor_enabled'] and cfg['max_draft_tokens']==g['k']
            assert cfg['verify_cuda_graph_bucket_steps']==list(range(2,11)) and cfg['kt_num_threads']==16
            warm=json.loads((path/'warmup_profile.json').read_text())
            assert set(range(1,10))<=set(t['draft_steps_actual'] for t in warm['spec_step_traces'])
            cores=json.loads((path/'physical_cores_after_warmup.json').read_text());assert len(set(map(tuple,cores)))==16
            for rid in map(str,range(81,121)):
                d=path/rid;r=json.loads((d/'result.json').read_text());ids=json.loads((d/'output_token_ids.json').read_text());n=len(ids)
                assert r['generated_tokens']==n and r['max_new_tokens']==256 and r['kv_blocks']==25
                assert r['expert_cache_slots']==a['slots'] and r['fixed_k']==g['k']
                assert r['temperature']==.8 and r['top_k']==40 and r['top_p']==.95 and not r['ignore_eos']
                assert r['seed']==SEED+json.loads((ROOT/'metadata/hbm_requests.json').read_text())[int(rid)-81]['source_index']
                if n>1:assert abs(r['tpot_ms']-r['decode_time_ms']/(n-1))<1e-6
                else:assert r['tpot_ms'] is None
                for t in json.loads((d/'draft_lengths.json').read_text()):assert t['drafted']==min(g['k'],max(0,t['remaining']-1))
                rs.append(r)
            rows.extend(rs);groups+=1;valid=[r['tpot_ms'] for r in rs if r['tpot_ms'] is not None]
            summaries.append(dict(budget_gib=b,k=g['k'],slots=a['slots'],requests=len(rs),valid_samples=len(valid),mean_tpot_ms=statistics.mean(valid) if valid else None,peak_gib=g['peak_bytes']/GIB))
    write(ROOT/'results.json',rows);csvwrite(ROOT/'per_request.csv',rows);write(ROOT/'summary.json',summaries);csvwrite(ROOT/'summary.csv',summaries);write(ROOT/'failures.json',failures)
    best=[min([s for s in summaries if s['budget_gib']==b],key=lambda s:s['mean_tpot_ms']) for b in BUDGETS if any(s['budget_gib']==b for s in summaries)];write(ROOT/'best_k.json',best)
    audit=dict(expected_groups=30,expected_requests=1200,completed_groups=groups,recorded_requests=len(rows),failed_groups=len(failures),source_unchanged=hashes()==json.loads((ROOT/'metadata/source_hashes.json').read_text()),issues=issues)
    if '--final' in sys.argv:
        audit['model_unchanged']=all(file_hash(p)==h for p,h in json.loads((ROOT/'metadata/model_hashes.json').read_text()).items())
        assert audit['model_unchanged']
    write(ROOT/'audit.json',audit)
    text='# DeepSeek CACHED 固定 K 扫描\n\n仅 MT-Bench 原顺序前 40 条（ID 81–120），每组合单次测量；输出预算 256，保留原生 EOS 和尾轮行为。无重复测量误差，未混入 512-token 动态 K 数据。主指标：有效请求 decode/(N−1) 的算术平均；N≤1 排除，OOM 不计为零。\n\n'
    text+=f'完成 {groups}/30 组，{len(rows)}/1200 条正式请求；失败组 {len(failures)}。\n\n|预算 GiB|观测最优 K|平均 TPOT ms|共同槽数|有效样本|\n|---|---|---|---|---|\n'
    for s in best:text+=f"|{s['budget_gib']}|{s['k']}|{s['mean_tpot_ms']:.3f}|{s['slots']}|{s['valid_samples']}|\n"
    pending=[b for b in BUDGETS if not (ROOT/f'accepted/B{b}.json').exists()]
    if pending:text+='\n尚未完成的预算档：'+', '.join(map(str,pending))+' GiB。以下只纳入整档六组全部通过的结果。\n'
    text+='\n## 固定 K 完整对比\n\n单位：ms/token，越低越好；粗体为该档观测最优。\n\n|预算 GiB|K=1|K=2|K=3|K=4|K=6|K=8|\n|---|---|---|---|---|---|---|\n'
    for b in BUDGETS:
        by_k={x['k']:x for x in summaries if x['budget_gib']==b}
        cells=[]
        for k in KS:
            if k not in by_k:cells.append('待完成');continue
            value=f"{by_k[k]['mean_tpot_ms']:.3f}"
            if k==next(x['k'] for x in best if x['budget_gib']==b):value='**'+value+'**'
            cells.append(value)
        text+='|'+str(b)+'|'+'|'.join(cells)+'|\n'
    text+='\n## 独立动态 K 绑核对照（24 GiB）\n\n此对照不纳入上述固定 K 统计。两组均为 1092 槽、CPUInfer 16 线程、40 条有效请求。额外约束 CPU 32–63 时平均 TPOT 为 **16.860 ms/token**；保留原生放置时为 **17.014 ms/token**。额外绑核本次低 **0.91%**，未观察到性能下降，但单次测量不能证明这一小幅差异稳定存在。专家线程实际分别使用 CPU 32–47 和 0–15，均占 16 个不同物理核。\n\n详见 [绑核对照报告](affinity_dynamic_24g/REPORT.md)。\n'
    text+='\n## 数据与图\n\n- [逐请求 CSV](per_request.csv) / [JSON](results.json)\n- [汇总 CSV](summary.csv) / [JSON](summary.json)\n- TPOT 对预算：[PNG](hbm_tpot.png) / [PDF](hbm_tpot.pdf) / [SVG](hbm_tpot.svg)\n- TPOT 对 K：[PNG](k_tpot.png) / [PDF](k_tpot.pdf) / [SVG](k_tpot.svg)\n- [审计记录](audit.json)：核对请求顺序、固定 K 轨迹、KV blocks、采样参数、完整预热与物理核放置。\n'
    (ROOT/'REPORT.md').write_text(text)
    if summaries:
        import matplotlib;matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        for name,xkey,series,xlabel in [('hbm_tpot','budget_gib','k','Memory budget (GiB)'),('k_tpot','k','budget_gib','Fixed K')]:
            fig,ax=plt.subplots(figsize=(7,4.5))
            for value in sorted({s[series] for s in summaries}):
                ss=sorted([s for s in summaries if s[series]==value],key=lambda s:s[xkey]);ax.plot([s[xkey] for s in ss],[s['mean_tpot_ms'] for s in ss],marker='o',label=f'K={value}' if series=='k' else f'{value} GiB')
            ax.set(xlabel=xlabel,ylabel='Mean per-request decode/(N−1) (ms)',title=f'DeepSeek-V2-Lite · first 40 · 256 tokens · {groups}/30 groups');ax.set_xticks(BUDGETS if xkey=='budget_gib' else KS);ax.legend();ax.grid(alpha=.25);fig.tight_layout()
            for ext in ['png','pdf','svg']:fig.savefig(ROOT/f'{name}.{ext}',dpi=180)
            plt.close(fig)
    if '--final' in sys.argv:assert groups+len(failures)==30 and len(rows)==groups*40 and audit['source_unchanged']
if __name__=='__main__':main()
