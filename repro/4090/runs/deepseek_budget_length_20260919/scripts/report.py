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
    text+='\n绑核审计：CACHED 的 CPUInfer 原生绑定为0–15；KT 的双NUMA线程池原生绑定为0–7及64–71。CACHED实验私有兼容库将绑定约束在32–63；KT按用户2026-09-20指示恢复原生双NUMA放置，不加载绑核兼容库，并检查16线程各占一个不同核心；公共引擎源码不变。此前 CACHED 记录全部移至 rejected_affinity，不纳入结果。所有后续 CACHED/KT 进程在加载后与结束时逐线程校验。\n'
    text+='\n零缓存兼容：MoE-SpAc 原 CPU kernel 把非负 expert IDs 视为 GPU 命中；没有 prefetch tensors 时该行为会漏算专家。因此仅零缓存进程加载实验目录内的 CPU backend 修正，正常缓存仍加载原库。三个测试验证普通零缓存 IDs、原生有符号 miss IDs、原生 hit 跳过逻辑，共288个输出逐值精确匹配参考。补丁与库哈希在 metadata/zero_cache_*，测试见 zero_cache_test.log。\n'
    text+='\n协议差异：CACHED 冻结 45bf1da，BF16、direct-active、K=3–6、三个默认优化；HBM 原 MT-Bench formatter、8192 context、25 KV blocks，temperature=.8/top-k=40/top-p=.95，seed=20260719+i，decode/(N−1)。KT BF16 CPU-experts，HBM raw prompt/context4096/.6/20/.95/seed123，稳定态 TPOT（无 replay 时保留原生 including-capture fallback）；长输出 including-capture，同时保存两种计时。MoE-SpAc F16 target + GPU Q4_K_M drafter（原生28/28层offload），HBM target/drafter context 均8192，draft8/.8/40/.95/min-p.05/seed8，原生 decode/N。\n\n'
    text+='长输出均使用原四条请求的原始内容、context8704、greedy、seed20260719；容量在8192输出档校准后冻结，CACHED固定34 KV blocks。CACHED 环境的 HF Base tokenizer 默认不添加 BOS；KT 环境与 MoE-SpAc 原生添加 BOS 100000，其余输入 IDs 逐条核对一致。保留各自原生 EOS、提前结束及 speculative 尾轮超预算，不补齐或截断。CACHED 保存输出 IDs；KT 原适配器未返回 IDs；MoE-SpAc 原日志未提供输出 IDs/停止原因，明确记为不可取得。\n\n'
    text+='所有任务在 GPU1 串行。CACHED/MoE-SpAc CPU affinity32–63；KT按用户更正要求使用原生双NUMA专家线程放置（0–7及64–71），启动进程其余线程仍继承32–63。CPUInfer及四项MoE-SpAc原生线程参数16。显存每0.5秒采样，涵盖加载、预热和推理，峰值可能漏掉短于采样间隔的瞬态；256MiB余量用于容量选择。DeepSeek ratio=slots/1664，专家每个16.5MiB。KT显存基线只新测80条，满足预算时复用同次结果，CSV中的四档不是四次独立实验。GGUF完整非缓存tensor字节校验记录在models/*.capacity.json；配置、模型/源码哈希在metadata；各尝试的完整日志及显存轨迹保留在calibration、validation、main。\n'
    text+='\nKT 长上下文验证的合成输入超过原生 CPU 专家临时缓冲区的1024 token上限，原始崩溃已保留。仅验证进程将独立的专家计算按1024 token分批提交；全部正式输入低于该上限，仍使用原适配器路径。KT 的8704上下文是输入限制配置，KV按原生 prompt + output budget + 8 分配；原生 EOS 可能令实际输出远短于预算。\n'
    text+='\nCACHED 和 KT 在每组内复用已加载模型；MoE-SpAc 按原生单请求程序逐条启动。加载和单独预热不进入主 TPOT，但计入显存采样。\n\n![HBM budget](hbm_tpot.png)\n\n![Output length](length_tpot.png)\n\n可导出曲线：[HBM PDF](hbm_tpot.pdf)、[HBM SVG](hbm_tpot.svg)、[输出长度 PDF](length_tpot.pdf)、[输出长度 SVG](length_tpot.svg)。\n'
    text+='\nKT更正（2026-09-20）：此前通用affinity映射把两个NUMA池的16个专家线程挤到8核，导致约294ms的异常结果。旧KT数据已移至rejected_kt_affinity_collision_20260920并排除；按用户指示最终更正运行移除绑核兼容库，恢复原生双NUMA放置，逐线程检查16个不同CPU；严格32–63的无冲突映射只作为诊断/已被替代尝试保留，不纳入最终均值。详细对照见[诊断报告](../kt_tpot_diagnosis_20260920/REPORT.md)。\n'
    text+='\n12 GiB不可行仅限本轮固定GPU drafter与8192上下文协议；[3080可运行配置核查](../deepseek_3080_config_check_20260920/REPORT.md)。\n'
    (ROOT/'REPORT.md').write_text(text)
if __name__=='__main__':main()
