#!/usr/bin/env python3
"""Render schema-v1 pipeline JSON, or generate a synthetic example (provenance stays in JSON)."""
import argparse
import json
from pathlib import Path

PALETTE = {'draft': '#4E79A7', 'verify': '#76B7B2', 'expert_transfer': '#F28E2B', 'cpu_work': '#59A14F'}


def demo():
    cases = []
    for mode, duration, verify_end in [('off', 194., 191.), ('on', 166., 163.)]:
        events = []
        for i, (start, end) in enumerate([(0.5, 19.5), (21., 41.), (42.5, 62.5), (64., 84.)]):
            events.append(dict(lane='compute', kind='draft', round_id=2,
                               start_ms=start, end_ms=end, stream_id=1, clipped=False))
        events.append(dict(lane='compute', kind='verify', round_id=2,
                           start_ms=87., end_ms=verify_end, stream_id=1, clipped=False))
        for start, end in ([(90., 111.), (117., 139.), (145., 166.), (172., 187.)] if mode == 'off' else
                           [(8., 9.5), (24., 25.5), (47., 49.), (76., 78.), (91., 104.), (112., 125.), (137., 148.), (153., 160.)]):
            events.append(dict(lane='cpu', kind='cpu_work', round_id=2, start_ms=start,
                               end_ms=end, stream_id=0, clipped=False, timing_kind='host interval'))
        if mode == 'on':
            for i, (start, end) in enumerate([(10., 16.), (25., 32.), (37., 43.), (49., 57.),
                                             (65., 72.), (78., 85.), (97., 102.), (116., 121.)]):
                events.append(dict(lane='h2d', kind='expert_transfer', round_id=2,
                                   start_ms=start, end_ms=end, stream_id=2,
                                   layer_idx=i*4, expert_idx=7+i, clipped=False))
        cases.append(dict(mode=mode, schema_version=1, synthetic=True, round_index=2,
                          duration_ms=duration, events=events, collected_rounds=8,
                          raw_events=[], k=4, seed=42, model='illustrative', config='illustrative',
                          timing_kind='SYNTHETIC CUDA-event-style execution spans', overrides={},
                          resolved_config={}, outputs=[], git_commit='synthetic'))
    return dict(schema_version=1, synthetic=True, cases=cases)


def validate(data):
    if data.get('schema_version') != 1 or {c['mode'] for c in data['cases']} != {'off', 'on'} or len(data['cases']) != 2:
        raise ValueError('expected schema_version=1 and exactly one off/on case')
    for case in data['cases']:
        if case['duration_ms'] <= 0:
            raise ValueError('duration must be positive')
        for e in case['events']:
            if e['lane'] not in ('compute', 'h2d', 'cpu') or e['kind'] not in PALETTE:
                raise ValueError(f'unsupported event: {e}')
            if not 0 <= e['start_ms'] <= e['end_ms'] <= case['duration_ms'] + 1e-4:
                raise ValueError(f'event outside selected round: {e}')
        if not any(e['kind'] == 'verify' for e in case['events']):
            raise ValueError('selected round has no verification span')


def draw(data, output):
    validate(data)
    import math
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'DejaVu Serif'],
                         'font.size': 8, 'axes.linewidth': .65, 'hatch.linewidth': .3,
                         'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none'})
    longest = max(c['duration_ms'] for c in data['cases'])
    magnitude = 10 ** math.floor(math.log10(longest / 4))
    step = next(v*magnitude for v in (1, 2, 2.5, 5, 10) if v*magnitude >= longest/4)
    xmax = math.ceil(longest / step) * step
    for case in sorted(data['cases'], key=lambda c: c['mode']):
        fig, ax = plt.subplots(figsize=(3.5, 1.42))
        fig.subplots_adjust(left=.14, right=.95, bottom=.26, top=.75)
        centers = {'compute': 2, 'h2d': 1, 'cpu': 0}
        for y in centers.values():
            ax.barh(y, case['duration_ms'], height=.57, facecolor='#FAFAFA',
                    edgecolor='#CEC9C5', linewidth=.45, zorder=0)
        for lane, y in centers.items():
            entries = sorted((e for e in case['events'] if e['lane']==lane), key=lambda e:e['start_ms'])
            # Split simultaneous streams/threads into subtracks.
            streams = sorted({e['stream_id'] for e in entries})
            height = .57 / max(1, len(streams))
            for e in entries:
                cy = y-.285+height*(streams.index(e['stream_id'])+.5)
                ax.barh(cy, e['end_ms']-e['start_ms'], left=e['start_ms'], height=height,
                        color=PALETTE[e['kind']], edgecolor='white', linewidth=.35, zorder=3)
        ax.set_yticks([2, 1, 0], ['GPU', 'PCIe', 'CPU'])
        ax.tick_params(axis='y', length=0, pad=4)
        ax.tick_params(axis='x', length=2, pad=2, labelsize=7)
        ax.set_xlim(0, xmax)
        ax.set_ylim(-.55, 2.55)
        ax.set_xticks([i*step for i in range(round(xmax/step)+1)])
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(.65)
            spine.set_color('#444')
        ax.text(1, -.34, 'Time (ms)', transform=ax.transAxes, ha='right', va='top', fontsize=7.5)
        legend = [Patch(facecolor=PALETTE[k], label=l) for k,l in
                  [('draft','Draft'), ('verify','Verify'), ('expert_transfer','H2D'), ('cpu_work','CPU')]]
        fig.legend(handles=legend, loc='upper center', bbox_to_anchor=(.56, .985), ncol=4,
                   frameon=False, fontsize=7.2, handlelength=1.05, handleheight=.8,
                   handletextpad=.35, columnspacing=.8)
        output.parent.mkdir(parents=True, exist_ok=True)
        for extension in ('png','pdf','svg'):
            path = output.parent / f'{output.name}_{case["mode"]}.{extension}'
            fig.savefig(path, dpi=300)
        plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path)
    p.add_argument('--demo', action='store_true')
    p.add_argument('--output', type=Path, required=True, help='Output filename stem')
    a = p.parse_args()
    if a.demo == bool(a.input):
        p.error('choose exactly one of --demo and --input')
    data = demo() if a.demo else json.loads(a.input.read_text())
    a.output.parent.mkdir(parents=True, exist_ok=True)
    if a.demo:
        a.output.with_suffix('.json').write_text(json.dumps(data, indent=2)+'\n')
    draw(data, a.output)


if __name__ == '__main__':
    main()
