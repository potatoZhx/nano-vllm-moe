import csv,statistics
from common import *

def csvwrite(path,rows):
    keys=sorted(set().union(*(r.keys() for r in rows))) if rows else []
    with path.open('w') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v for k,v in r.items()} for r in rows)

def main():
    rows=[];summaries=[]
    for p in sorted((ROOT/'accepted').glob('**/*.json')):
        conf=json.loads(p.read_text());system=conf['system'];exp=conf['experiment']
        budgets=BUDGETS if system=='KTransformers' and exp=='hbm' else [conf['budget']]
        for budget in budgets:
            records=[]
            if conf['status']=='ok':
                records=[json.loads(x.read_text()) for x in sorted(Path(conf['path']).glob('*/result.json'))]
                expected=80 if exp=='hbm' else 4
                assert len(records)==expected,(p,len(records),expected)
                if system=='KTransformers' and exp=='hbm' and conf['peak_bytes']>budget*GIB:
                    records=[]
                for r in records:r.update(hbm_budget_gib=budget,group_peak_bytes=conf['peak_bytes'],group_path=conf['path'],shared_kt_baseline=system=='KTransformers' and exp=='hbm')
            if not records:
                source=json.loads((ROOT/'metadata'/f'{exp}_requests.json').read_text())
                records=[dict(system=system,experiment=exp,hbm_budget_gib=budget,max_new_tokens=conf['output'],request_id=r['request_id'],status='oom',oom_kind=conf.get('oom_kind','baseline_exceeds_budget'),tpot_ms=None,expert_cache_slots=conf.get('slots'),expert_cache_ratio=conf.get('ratio'),evidence_path=str(p)) for r in source]
            if not (system=='KTransformers' and exp=='hbm') or budget==BUDGETS[0]:
                if system=='KTransformers' and exp=='hbm':
                    records=[dict(r,hbm_budget_gib=None,baseline_physical_limit_gib=24) for r in records]
                rows.extend(records)
            valid=[r for r in records if r['status']=='ok' and r.get('tpot_ms') is not None]
            summaries.append(dict(system=system,experiment=exp,budget=budget,output=conf['output'],status='ok' if valid else 'oom',valid_requests=len(valid),successful_requests=sum(r['status']=='ok' for r in records),requests=len(records),mean_tpot_ms=statistics.mean(r['tpot_ms'] for r in valid) if valid else None,mean_output_tokens=statistics.mean(r['generated_tokens'] for r in records if r['status']=='ok') if valid else None,slots=records[0].get('expert_cache_slots'),ratio=records[0].get('expert_cache_ratio'),peak_gib=(conf.get('peak_bytes') or (conf.get('zero_capacity_attempt') or {}).get('peak_bytes',0))/GIB if (conf.get('peak_bytes') or (conf.get('zero_capacity_attempt') or {}).get('peak_bytes')) else None,peak_kind='formal_group' if conf['status']=='ok' else 'capacity_floor_evidence'))
    write(ROOT/'results.json',rows);csvwrite(ROOT/'per_request.csv',rows)
    write(ROOT/'summary.json',summaries);csvwrite(ROOT/'summary.csv',summaries)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for exp,xlabel in [('hbm','HBM budget (GiB)'),('length','Requested output budget (tokens)')]:
        fig,ax=plt.subplots(figsize=(7.2,4.5));ooms=[]
        for system in REPOS:
            rs=sorted([r for r in summaries if r['experiment']==exp and r['system']==system],key=lambda r:r['budget'] if exp=='hbm' else r['output'])
            if not rs:continue
            xs=[r['budget'] if exp=='hbm' else r['output'] for r in rs];ys=[r['mean_tpot_ms'] if r['status']=='ok' else float('nan') for r in rs]
            ax.plot(xs,ys,marker='o',label=system)
            ooms.extend(f'{system}: {x}' for x,r in zip(xs,rs) if r['status']!='ok')
        baseline=Path('/home/linke/deepseek_budget_length_20260919/summary.json')
        prior=[r for r in json.loads(baseline.read_text()) if r['system']=='MoE-SpAc' and r['experiment']==exp]
        prior.sort(key=lambda r:r['budget'] if exp=='hbm' else r['output'])
        if ax.lines: ax.lines[0].set_label('MoE-SpAc: native defaults + taskset')
        ax.plot([r['budget'] if exp=='hbm' else r['output'] for r in prior],[r['mean_tpot_ms'] if r['status']=='ok' else float('nan') for r in prior],marker='s',linestyle='--',label='MoE-SpAc: four native thread flags = 16')
        ax.set(xlabel=xlabel,ylabel='Mean per-request TPOT (ms/token)',title='DeepSeek-V2-Lite');ax.grid(alpha=.25)
        ax.set_xticks(BUDGETS if exp=='hbm' else LENGTHS)
        if ax.lines:ax.legend()
        if ooms:fig.text(.02,.01,'OOM (no latency value): '+', '.join(ooms),fontsize=7,wrap=True)
        fig.tight_layout(rect=(0,.08,1,1))
        for ext in ('png','pdf','svg'):fig.savefig(ROOT/f'{exp}_tpot.{ext}',dpi=180)
        plt.close(fig)
    text='# DeepSeek-V2-Lite 显存预算与输出长度实验\n\n'
    text+='主指标是有效请求 TPOT 的算术平均；每组合一次，不绘制重复测量误差。OOM 不记为零延迟；OOM 行的显存峰值来自容量下限证据，不能当作80条请求的测量结果。校准和验证结果不纳入正式均值。\n\n'
    text+='|实验|框架|档位|有效数|TPOT ms|实际输出均值|槽位|ratio|峰值 GiB|\n|---|---|---:|---:|---:|---:|---:|---:|---:|\n'
    for r in summaries:
        fmt=lambda v:f'{v:.4f}' if isinstance(v,float) else str(v) if v is not None else '—'
        text+='|'+'|'.join(map(fmt,[r['experiment'],r['system'],r['budget'] if r['experiment']=='hbm' else r['output'],r['valid_requests'],r['mean_tpot_ms'] if r['status']=='ok' else 'OOM',r['mean_output_tokens'],r['slots'],r['ratio'],r['peak_gib']]))+'|\n'
    text+='\n这是首轮全部完成后的独立复测。MoE-SpAc 的四项原生线程参数 -t/-tb/-td/-tbd 均省略，使用 taskset -c 32-63 限制 CPU affinity；使用原二进制的同一已编译libcommon.a解析器单独核验默认线程数，见metadata/native_thread_defaults.json；进程线程快照和原生日志保存在逐请求目录。环境变量配置见 metadata/variant.json 和每组 environment.json。容量在本目录重新校准，首轮校准数据不混入本轮。曲线虚线为首轮显式16线程结果。\n'
    text+='\nHBM：80条MT-Bench首轮原文、512输出预算，target/drafter context均8192；temperature=.8/top-k=40/top-p=.95/min-p=.05/seed8。长输出：原始4条LongBench-Write请求，1024/2048/4096/8192预算、context8704、greedy、seed20260719，容量在8192档校准后冻结。保留原生EOS、提前结束和尾轮超预算，不补齐或裁剪。\n'
    text+='\nF16 target、GPU Q4_K_M drafter、draft8；每专家16.5MiB，ratio=slots/1664，容量上限256，预留256MiB。零缓存仍使用首轮验证的私有CPU兼容库；正常缓存使用原库。独立GGUF复用已完整校验的只读文件，新增容量文件在本目录构建并全量核对非缓存tensor字节。\n'
    text+='\n主指标逐请求原生decode/N的算术平均，单次实验无重复测量误差。显存每0.5秒采样加载、预热和推理；OOM不记为零延迟。token IDs及明确停止原因原生不可取得，已标注；原始日志完整保存。每请求独立原生进程，GPU1串行运行。配置、源码/模型哈希、校准及OOM证据均保留。\n'
    text+='\n![HBM](hbm_tpot.png)\n\n![Length](length_tpot.png)\n\n[HBM PDF](hbm_tpot.pdf) / [HBM SVG](hbm_tpot.svg) / [Length PDF](length_tpot.pdf) / [Length SVG](length_tpot.svg)\n'
    (ROOT/'REPORT.md').write_text(text)
if __name__=='__main__':main()
