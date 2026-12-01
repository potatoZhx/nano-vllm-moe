"""Run independent trace and active-controller checks after timing completes."""
import json
import os
from pathlib import Path
import subprocess
import time

from sweep import CASES, HERE, PYTHON, ROOT


def run(command, log, env):
    with log.open('w') as handle:
        subprocess.run(command, cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT, check=True)


def main():
    finished = HERE / 'final_3_baseline/exit.json'
    while not finished.exists():
        time.sleep(5)
    assert json.loads(finished.read_text())['code'] == 0
    folder = HERE / 'profile'
    folder.mkdir()
    env = os.environ.copy()
    env['CUDA_VISIBLE_DEVICES'] = '2'
    selected = json.loads((HERE / 'selection.json').read_text())['case']
    env['PREFETCH_EXPERIMENT_OVERRIDES'] = json.dumps(CASES[selected])
    run(['taskset', '--cpu-list', '64-96', PYTHON, str(HERE / 'smoke_native.py')], folder / 'native_smoke.log', env)
    run(['nsys', 'profile', '--trace=cuda,nvtx', '--sample=none', '--cpuctxsw=none',
         '--cuda-graph-trace=node', '--capture-range=cudaProfilerApi', '--capture-range-end=stop',
         '--force-overwrite=false', f'--output={folder / "on"}',
         'taskset', '--cpu-list', '64-96', PYTHON, str(HERE / 'profile_run.py'),
         '--mode', 'on', '--output', str(folder)], folder / 'on.log', env)
    run(['nsys', 'export', '--type=sqlite', f'--output={folder / "on.sqlite"}',
         str(folder / 'on.nsys-rep')], folder / 'export.log', env)
    print('Nsight capture complete', flush=True)
    run([PYTHON, str(HERE / 'analyze_boundary.py')], folder / 'analyze.log', env)
    run([PYTHON, str(HERE / 'plot_boundary.py')], folder / 'plot.log', env)
    run([PYTHON, str(HERE / 'plot_adaptation.py')], folder / 'adaptation_plot.log', env)
    print('Boundary validation complete', flush=True)
    env['PREFETCH_EXPERIMENT_OVERRIDES'] = json.dumps(dict(CASES[selected], max_draft_tokens=9, draft_stop_policy='tpot',
        draft_tpot_stop_rule='model_free_boundary', acceptance_predictor_enabled=True,
        draft_tpot_model_free_route_cost_mode='active'))
    run(['taskset', '--cpu-list', '64-96', PYTHON, str(HERE / 'active_cost_smoke.py')],
         HERE / 'active_cost_smoke.log', env)
    print('Active cost model and cache checks complete', flush=True)


if __name__ == '__main__':
    main()
