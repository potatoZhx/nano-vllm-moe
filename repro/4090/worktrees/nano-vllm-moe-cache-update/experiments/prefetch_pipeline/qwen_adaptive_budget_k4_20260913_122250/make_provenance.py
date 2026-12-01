#!/usr/bin/env python3
"""Record source identity, tool versions and hashes for the completed run."""
from datetime import datetime,timezone
import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
PAPER=ROOT/'experiments/cache_update_optimization_20260911/plots/paper_plots/adaptive_budget_k4_20260913_122250'


def command(*args):
    return subprocess.check_output(args,cwd=ROOT,text=True).strip()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    source_paths=[ROOT/'configs/experiments/qwen_cache_update_adaptive_budget.toml',
        ROOT/'configs/options.toml',ROOT/'nanovllm/config/__init__.py',
        ROOT/'nanovllm/config/validation.py',ROOT/'nanovllm/engine/profiling.py',
        ROOT/'nanovllm/expert/prefetcher/base.py',
        ROOT/'nanovllm/expert/prefetcher/calibration.py',
        ROOT/'nanovllm/expert/prefetcher/predictive.py',
        ROOT/'nanovllm/expert/prefetcher/adaptive_budget.py']
    artifacts=[HERE/'latency/comparison.json',HERE/'latency/requests.csv',
        HERE/'profile/off.nsys-rep',HERE/'profile/on.nsys-rep',
        HERE/'profile/off.sqlite',HERE/'profile/on.sqlite',
        HERE/'profile/comparison.json',HERE/'profile/prefetch_dma.csv',
        HERE/'profile/weight_d2d.csv',HERE/'analysis_summary.json',
        HERE/'README.md',HERE/'validation.json',
        PAPER/'adaptive_budget_k4_pipeline.png',PAPER/'adaptive_budget_k4_pipeline.pdf',
        PAPER/'adaptive_budget_k4_pipeline.svg',PAPER/'pipeline_intervals.csv',
        PAPER/'pipeline_segments.csv',PAPER/'selection.json',PAPER/'validation.json',
        PAPER/'adaptive_budget_evolution.png',PAPER/'adaptive_budget_states.json',
        PAPER/'plot_adaptive_budget_pipeline.py',PAPER/'plot_adaptive_budget_evolution.py',
        PAPER/'round_acceptance.png',PAPER/'round_acceptance.pdf',
        PAPER/'round_acceptance.svg',PAPER/'round_acceptance.csv',
        PAPER/'acceptance_summary.json',PAPER/'plot_round_acceptance.py',
        PAPER/'README.md']
    packages={name:importlib.metadata.version(name) for name in
              ('torch','numpy','matplotlib','kt-kernel','transformers')}
    result=dict(finished_at=datetime.now(timezone.utc).isoformat(),repository=str(ROOT),
        git_commit=command('git','rev-parse','HEAD'),branch=command('git','branch','--show-current'),
        source_scope='HEAD plus preserved working-tree adaptive-budget implementation',
        tracked_diff_sha256=sha(HERE/'initial_tracked_changes.patch'),
        config_sha256=sha(ROOT/'configs/experiments/qwen_cache_update_adaptive_budget.toml'),
        python_executable=sys.executable,python_version=sys.version,platform=platform.platform(),
        packages=packages,nsys_version=command('nsys','--version'),
        gpu=command('nvidia-smi','--id=2','--query-gpu=name,uuid','--format=csv,noheader'),
        source_sha256={str(path.relative_to(ROOT)):sha(path) for path in source_paths},
        artifact_sha256={str(path.relative_to(ROOT)):sha(path) for path in artifacts},
        failed_attempt='latency_failed_off_validation: OFF needed four prefetch-only dependency overrides; no model was loaded and no sample was used.')
    (HERE/'provenance.json').write_text(json.dumps(result,indent=2)+'\n')
    (PAPER/'provenance.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
