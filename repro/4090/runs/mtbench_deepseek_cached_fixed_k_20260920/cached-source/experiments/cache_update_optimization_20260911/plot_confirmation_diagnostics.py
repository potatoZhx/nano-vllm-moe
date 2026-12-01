"""Plot live memory and separate CUDA diagnostics for a confirmed configuration."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def read_source(path, sources):
    sources.append(dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--catalog', type=Path, required=True)
    parser.add_argument('--trace-batch', type=Path, required=True)
    parser.add_argument('--profile', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    sources = []
    catalog = read_source(args.catalog, sources)
    groups = [row for row in catalog['comparisons'] if row['profile'] == args.profile]
    if len(groups) != 1 or not groups[0]['eligible_for_performance_claim']:
        raise ValueError('Require exactly one eligible confirmation group for this profile')
    group = groups[0]
    profiles = [group['control'], args.profile]
    commands = read_source(args.trace_batch/'commands.json', sources)
    traces = {}
    for item in commands:
        if item['profile'] not in profiles:
            continue
        run = args.trace_batch / Path(item['output']).name
        invocation = read_source(run/'invocation.json', sources)
        if not invocation.get('diagnostic_only'):
            raise ValueError(f'Expected diagnostic-only invocation: {run}')
        if item['profile'] in traces:
            raise ValueError('Expected one diagnostic trace per profile')
        traces[item['profile']] = read_source(run/'trace.analysis.json', sources)
    if set(traces) != set(profiles):
        raise ValueError('Missing trace for control or selected profile')
    values = [
        ('Pinned host allocation after warmup', 'GiB', [
            group[side+'_summary']['mean_after_bucket_warmup_memory']['pinned_allocated_gib']
            for side in ('control', 'variant')]),
        ('Weight H2D overlap with other kernels', '% of H2D busy time', [
            traces[p]['expert_h2d_overlap_fraction']*100 for p in profiles]),
        ('Metadata D2H GPU busy time', 'ms / diagnostic request', [
            traces[p]['metadata_d2h_busy_ms'] for p in profiles]),
        ('Metadata API return to DMA start', 'mean ms / copy', [
            traces[p]['metadata_submit_return_to_dma_start']['mean_us']/1000 for p in profiles]),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    colors = ['#47738a', '#488568']
    for ax, (title, unit, measurements) in zip(axes.flat, values):
        bars = ax.bar(['Fresh control', 'Selected profile'], measurements, color=colors, width=.55)
        ax.bar_label(bars, labels=[f'{value:.2f}' for value in measurements], padding=4)
        ax.set_ylim(0, max(measurements)*1.22)
        ax.set_title(title, fontsize=11, loc='left', pad=12)
        ax.set_ylabel(unit)
        ax.spines[['top','right']].set_visible(False)
        ax.grid(axis='y', alpha=.15)
        ax.set_axisbelow(True)
    fig.suptitle('Qwen cache update: memory and transfer diagnostics', fontsize=15, x=.06, ha='left')
    fig.text(.06, .025,
             f'Memory: means from the {group["workload"]["samples"]}-prompt confirmation, measured while model storage is alive.\n'
             'CUDA: separate 1 x 64-token Nsight captures; trajectories may differ. No TPOT claim from these traces.\n'
             'Overlap is an interval intersection, not proof of meeting use deadlines; queue delays are not additive.',
             fontsize=9, color='#555555')
    fig.tight_layout(rect=(0,.12,1,.96))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for extension in ('png','pdf','svg'):
        output = args.output.with_suffix('.'+extension)
        fig.savefig(output, dpi=180, bbox_inches='tight')
        if extension == 'svg':
            output.write_text('\n'.join(line.rstrip() for line in output.read_text().splitlines())+'\n')
    args.output.with_suffix('.json').write_text(json.dumps(dict(profile=args.profile,
        control=group['control'], sources=sources, plotted_values=values), indent=2)+'\n')


if __name__ == '__main__':
    main()
