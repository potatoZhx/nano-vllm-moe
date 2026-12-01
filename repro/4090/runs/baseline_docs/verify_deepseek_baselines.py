#!/usr/bin/env python3
"""Sequential single-request acceptance: output correctness and DeepSeek TPOT < Qwen."""
import argparse
import ast
import csv
import gzip
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
NAMES = ('hybrimoe', 'mixtral_offloading', 'moe_infinity')

def validate_output(record, problem):
    # Completion models can start another top-level statement at the token limit.
    # Extract just the requested function; preserve the full unedited output in results.jsonl.
    completion = record['output_text'].split('\nif __name__')[0]
    source = problem['prompt'].strip() + completion
    tree = ast.parse(source)
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == problem['entry_point'])
    imports = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
    program = ast.unparse(ast.Module(body=imports + [function], type_ignores=[]))
    program += '\n' + problem['test'] + '\ncheck(' + problem['entry_point'] + ')\n'
    result = subprocess.run([sys.executable, '-c', program], capture_output=True, text=True, timeout=10)
    if result.returncode:
        raise RuntimeError(result.stderr)
    return 'HumanEval/0 original tests passed (requested function extracted)'

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--baselines', nargs='+', choices=NAMES, default=list(NAMES))
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--hybrimoe-qwen-max-tpot-ms', type=float, default=100.0,
                        help='Reject a degraded HybriMoE Qwen comparator; documented reference is 50–70 ms.')
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with gzip.open('/data1/datasets/humaneval/HumanEval.jsonl.gz', 'rt') as handle:
        problem = json.loads(next(handle))
    rows = []
    for name in args.baselines:
        records = {}
        for model in ['deepseek', 'qwen']:
            run_dir = args.output_dir / f'{name}_{model}'
            suffix = '_deepseek_v2_lite' if model == 'deepseek' else ''
            command = [f'/home/linke/miniconda3/envs/baseline_{name}/bin/python', '-u', str(ROOT / f'bench_{name}{suffix}_tpot.py'),
                       '--dataset', 'humaneval', '--limit', '1', '--max-new-tokens', '64', '--no-sample', '--no-chat-template' if model == 'deepseek' else '--chat-template', '--output-dir', str(run_dir)]
            if not args.check_only:
                print('RUN', name, model, flush=True)
                started = time.time()
                with (args.output_dir / f'{name}_{model}.log').open('w') as log:
                    result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
                if result.returncode:
                    raise RuntimeError(f'{name}/{model} failed: see log')
                print('DONE', name, model, round(time.time() - started, 1), 'seconds', flush=True)
            record = json.loads((run_dir / 'results.jsonl').read_text().strip())
            assert record['ok'] and record['generated_tokens'] > 1, record
            if model == 'deepseek':
                validation = validate_output(record, problem)
                (run_dir / 'output_validation.json').write_text(json.dumps({'passed': True, 'detail': validation}, indent=2) + '\n')
            elif not record['output_text'].strip():
                raise RuntimeError(f'{name} Qwen comparator has empty output')
            records[model] = record
        deep, qwen = records['deepseek']['tpot_ms'], records['qwen']['tpot_ms']
        reference_ok = name != 'hybrimoe' or qwen <= args.hybrimoe_qwen_max_tpot_ms
        row = dict(baseline=name, deepseek_tpot_ms=deep, qwen_tpot_ms=qwen, reduction_pct=(1-deep/qwen)*100,
                   tpot_passed=deep < qwen and reference_ok, qwen_reference_range_passed=reference_ok,
                   deepseek_humaneval_passed=True)
        rows.append(row)
        (args.output_dir / 'acceptance.json').write_text(json.dumps(rows, indent=2) + '\n')
        with (args.output_dir / 'acceptance.csv').open('w') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(row)); writer.writeheader(); writer.writerows(rows)
        print(json.dumps(row), flush=True)
    return 0 if all(row['tpot_passed'] for row in rows) else 1

if __name__ == '__main__':
    raise SystemExit(main())
