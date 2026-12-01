"""Serial GPU2 trials with immutable per-process source/config snapshots."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PYTHON = '/home/linke/nano-vllm-moe-unified/experiments/prefetch_pipeline/runs/20260911_0218/.venv/bin/python'
BASE = dict(cost_auto_calibrate=True, predictive_segment_fence=True,
            predictive_dynamic_budget=True, draft_prefetch_max_per_boundary=3,
            prefetch_max_inflight=48)
CASES = {
    'warm_control4': dict(cost_auto_calibrate=True, draft_prefetch_max_per_boundary=3),
    'v4': dict(BASE, verify_prefetch_max_per_boundary=4),
    'v8': dict(BASE, verify_prefetch_max_per_boundary=8),
    'v12': dict(BASE, verify_prefetch_max_per_boundary=12),
    'v16': dict(BASE, verify_prefetch_max_per_boundary=16),
    'v16_post': dict(BASE, verify_prefetch_max_per_boundary=16, predictive_verify_submit_after_replay=True),
    'v16_post_d3': dict(BASE, verify_prefetch_max_per_boundary=16, predictive_verify_submit_after_replay=True,
                      predictive_draft_budget_ratio=.45),
    'baseline': {},
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('cases', nargs='+', help='case:unique_output_folder')
    args = parser.parse_args()
    for selection in args.cases:
        case, name = selection.split(':', 1)
        out = HERE / name
        out.mkdir()
        gpu = subprocess.check_output(['nvidia-smi', '--id=2',
            '--query-gpu=memory.used,utilization.gpu', '--format=csv,noheader,nounits'], text=True)
        assert int(gpu.split(',')[0]) < 100, f'GPU2 occupied: {gpu}'
        (out / 'gpu_before.txt').write_text(gpu)
        env = os.environ.copy()
        env['CUDA_VISIBLE_DEVICES'] = '2'
        env['PREFETCH_EXPERIMENT_OVERRIDES'] = json.dumps(CASES[case])
        command = ['taskset', '--cpu-list', '64-96', PYTHON, str(HERE / 'latency.py'),
                   '--mode', 'on', '--output', str(out)]
        (out / 'command.json').write_text(json.dumps(dict(argv=command, cwd=str(ROOT),
            overrides=CASES[case], gpu=2, cpu_affinity='64-96'), indent=2) + '\n')
        (out / 'implementation.patch').write_text(subprocess.check_output(['git', 'diff'], cwd=ROOT, text=True))
        sources = sorted([*ROOT.glob('nanovllm/**/*.py'), *ROOT.glob('configs/**/*.toml')])
        (out / 'source_hashes.json').write_text(json.dumps({str(p.relative_to(ROOT)):
            hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}, indent=2) + '\n')
        with zipfile.ZipFile(out / 'sources.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
            for path in sources:
                archive.write(path, str(path.relative_to(ROOT)))
        start = time.time()
        with (out / 'run.log').open('w') as log, (out / 'resources.jsonl').open('w') as monitor:
            process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            while process.poll() is None:
                sample = subprocess.check_output(['nvidia-smi', '--id=2',
                    '--query-gpu=memory.used,utilization.gpu', '--format=csv,noheader,nounits'], text=True)
                monitor.write(json.dumps(dict(time=time.time(), gpu=sample)) + '\n')
                monitor.flush()
                time.sleep(5)
        (out / 'exit.json').write_text(json.dumps(dict(code=process.returncode,
            wall_seconds=time.time() - start), indent=2) + '\n')
        if process.returncode:
            raise SystemExit(f'{name} failed: {out / "run.log"}')
        data = json.loads((out / 'result.json').read_text())
        print(name, [round(r['tpot_ms'], 3) for r in data['requests']], flush=True)


if __name__ == '__main__':
    main()
