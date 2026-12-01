"""Describe ABBA replicates without treating warmed repeats as independent prompts."""
from collections import defaultdict
import json
from pathlib import Path
import statistics
from analyze import csv_write

HERE=Path(__file__).resolve().parent


def main():
    rows=[];configs=[];tokens=[]
    for index,mode in enumerate(('off','on','on','off')):
        folder=HERE/'latency'/f'{index}_{mode}'
        result=json.loads((folder/'result.json').read_text());configs.append(result['config'])
        assert result['mode']==mode and result['config']['num_kvcache_blocks']==25
        assert result['cpu_affinity']==list(range(64,97)) and result['physical_gpu']=='2'
        for request in result['requests']:
            steps=request['engine_step_traces']
            drafted=sum(x['sequences'][0]['drafted_tokens'] for x in steps)
            accepted=sum(x['sequences'][0]['accepted_draft_tokens'] for x in steps)
            rows.append(dict(process_index=index,mode=mode,request_index=request['request_index'],
                tpot_ms=request['tpot_ms'],rounds=len(steps),drafted_tokens=drafted,accepted_draft_tokens=accepted,
                acceptance_fraction=accepted/drafted,generated_tokens=request['generated_output_tokens']))
            tokens.append(request['generated_token_ids'])
    differences={k:sorted(set(str(c.get(k)) for c in configs)) for k in configs[0] if len({str(c.get(k)) for c in configs})>1}
    expected_differences={'spec_enable_prefetch','prefetch_staging_slots_per_layer','dist_port',
        'predictive_segment_fence','predictive_dynamic_budget',
        'predictive_verify_submit_after_replay','predictive_adaptive_verify_budget',
        'predictive_target_wait','draft_tpot_td_ms','draft_tpot_tv_ms'}
    assert set(differences)<=expected_differences,differences
    csv_write(HERE/'latency'/'requests.csv',rows)
    summary=dict(protocol='Fresh OFF / ON / ON / OFF processes; 3 sequential identical requests per process; cache persists inside process.',
        off_dependency_overrides=['predictive_segment_fence','predictive_dynamic_budget',
            'predictive_verify_submit_after_replay','predictive_adaptive_verify_budget'],
        config_differences=differences,all_final_token_sequences_identical=all(t==tokens[0] for t in tokens),modes={})
    for mode in ('off','on'):
        rr=[r for r in rows if r['mode']==mode]
        summary['modes'][mode]=dict(requests=len(rr),processes=2,
            all_requests_mean_ms=statistics.mean(r['tpot_ms'] for r in rr),
            first_request_mean_ms=statistics.mean(r['tpot_ms'] for r in rr if r['request_index']==0),
            warmed_requests_mean_ms=statistics.mean(r['tpot_ms'] for r in rr if r['request_index']>0),
            process_means_ms=[statistics.mean(r['tpot_ms'] for r in rr if r['process_index']==i) for i in sorted({r['process_index'] for r in rr})],
            per_request_position_mean_ms=[statistics.mean(r['tpot_ms'] for r in rr if r['request_index']==i) for i in range(3)])
    summary['on_reduction_percent']={k:100*(1-summary['modes']['on'][k]/summary['modes']['off'][k])
        for k in ('all_requests_mean_ms','first_request_mean_ms','warmed_requests_mean_ms')}
    off=summary['modes']['off']['process_means_ms']
    summary['off_control_drift_percent']=100*(off[1]/off[0]-1)
    summary['limitations']='One prompt, two fresh processes per mode; warmed requests correlated. No confidence/significance or cross-dataset claim. Historical timings are not a concurrent baseline.'
    (HERE/'latency'/'comparison.json').write_text(json.dumps(summary,indent=2)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(9,5.5))
    colors={'off':'#596d86','on':'#198e85'}
    for mode in ('off','on'):
        for i in sorted({r['process_index'] for r in rows if r['mode']==mode}):
            rr=[r for r in rows if r['process_index']==i]
            ax.plot([r['request_index']+1 for r in rr],[r['tpot_ms'] for r in rr],color=colors[mode],alpha=.35,marker='o')
        means=summary['modes'][mode]['per_request_position_mean_ms']
        ax.plot([1,2,3],means,color=colors[mode],lw=2.5,marker='o',label=mode.upper()+' mean of 2 processes')
        for x,y in enumerate(means,1):ax.annotate(f'{y:.2f}',(x,y),xytext=(0,9),textcoords='offset points',ha='center')
    ax.set_xticks([1,2,3],['First request','Repeated request 2','Repeated request 3'])
    ax.set_ylabel('Unprofiled TPOT (ms/token)');ax.set_ylim(0,55);ax.grid(axis='y',alpha=.18)
    ax.set_title('Qwen adaptive-budget profile | fixed K=4 | OFF / ON / ON / OFF')
    ax.legend(loc='lower left');fig.text(.02,.02,'Same 38-token prompt, 64 output tokens, temperature 0, seed 42. GPU2 / CPU64-96 / KT16 / KV25. Cache persists inside each process.',fontsize=8)
    fig.tight_layout(rect=(0,.05,1,1))
    for ext in ('png','pdf','svg'):fig.savefig(HERE/'latency'/f'comparison.{ext}',dpi=180)
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
