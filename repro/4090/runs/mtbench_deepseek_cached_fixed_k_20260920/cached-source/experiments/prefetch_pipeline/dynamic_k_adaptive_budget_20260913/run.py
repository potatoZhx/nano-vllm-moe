"""Run an unprofiled fixed-K4/adaptive versus joint-Dynamic-K/adaptive ABBA."""
import argparse
from collections import Counter
import dataclasses
import hashlib
import json
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
MODEL = '/data1/models/Qwen3-30B-A3B'
JOINT = 'qwen_dynamic_k_cache_update_adaptive_budget'
FIXED = 'qwen_cache_update_adaptive_budget'
PROMPT = ('Explain how a database index speeds up queries. Compare a full table scan '
          'with a B-tree lookup, and give a concrete example of each. Then discuss '
          'when an index might not help.\n')


def save(path, value):
    path.write_text(json.dumps(value, indent=2, default=str) + '\n')


def check_weights(runner):
    """Untimed fixed-position samples of every resident slot after generation."""
    import torch
    runner._flush_pending_prefetch_metadata(block=True)
    runtime = runner.prefetch_runtime
    with runner._prefetch_runtime_lock:
        runtime.drain_direct_active_ready(step_id=runner._prefetch_step_id)
        runtime.poll_adaptive_verify_feedback(block=True)
    torch.cuda.synchronize()
    checked = 0
    for layer, cache in runner.layer_caches.items():
        for name, buffer in [('gate_up', cache.gate_up_buffer), ('down', cache.down_buffer)]:
            flat = buffer.reshape(buffer.shape[0], -1)
            indices = torch.linspace(0, flat.shape[1] - 1, 33).long()
            actual = flat[:, indices.to(flat.device)].cpu()
            for slot, expert in enumerate(cache.slot_to_expert):
                if expert >= 0:
                    expected = runner.cpu_expert_pool[layer][expert][name].reshape(-1)[indices]
                    assert torch.equal(actual[slot], expected), (layer, slot, expert, name)
                    checked += len(indices)
    assert not runtime.inflight and not runtime._adaptive_verify_pending
    return dict(layers=len(runner.layer_caches), checked_weight_values=checked,
                all_samples_equal=True, pending_transfers=0, pending_feedback=0)


def worker(case, out, count):
    os.chdir(ROOT)
    import torch
    import nanovllm
    from nanovllm import LLM
    from nanovllm.engine import model_runner
    from benchmarks.eval_tpot.metrics import run_prompt_generate
    assert Path(nanovllm.__file__).resolve().is_relative_to(ROOT)
    random.seed(42)
    torch.manual_seed(42)
    original = model_runner._kv_cache_block_budget

    def capped(*args, **kwargs):
        usable, raw, reserved = original(*args, **kwargs)
        assert usable >= 25, f'Available KV {usable} below common cap 25'
        return 25, raw, reserved

    model_runner._kv_cache_block_budget = capped
    overrides = dict(max_num_seqs=1, cpu_expert_execution_enabled=True, kt_num_threads=16)
    if case == 'fixed4':
        overrides.update(max_draft_tokens=4, draft_stop_policy='none',
                         acceptance_predictor_enabled=False,
                         draft_tpot_model_free_route_cost_mode='shadow',
                         draft_tpot_stop_rule='first_increase')
    llm = LLM(MODEL, config=JOINT if case == 'joint' else FIXED, **overrides)
    try:
        assert llm.config.num_kvcache_blocks == 25
        assert not any(getattr(llm.config, k) for k in
                       ('engine_profile', 'spec_profile', 'profile_nvtx_ranges'))
        assert llm.config.predictive_adaptive_verify_budget
        calibration = llm.cost_calibration
        assert calibration['draft_ms'] > 0
        if case == 'joint':
            assert llm.spec_engine.draft_stop_policy == 'tpot'
            assert calibration['buckets'] == list(range(2, 11))
            assert calibration['route_cost_observations'] > 0
            assert all(n >= 2 for n in calibration['verify_samples_by_bucket'].values())
        tokens = llm.tokenizer.encode(PROMPT)
        assert len(tokens) == 38
        result = dict(case=case, config=dataclasses.asdict(llm.config), overrides=overrides,
                      git_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                      source_root=str(ROOT), prompt=PROMPT, prompt_tokens=tokens,
                      cpu_affinity=sorted(os.sched_getaffinity(0)),
                      physical_gpu=os.getenv('CUDA_VISIBLE_DEVICES'), calibration=calibration,
                      requests=[])
        for i in range(count):
            before = len(llm.spec_engine._step_traces)
            random.seed(42)
            torch.manual_seed(42)
            row = run_prompt_generate(llm, tokens, temperature=0, max_tokens=64,
                                      ignore_eos=True, eos_token_id=llm.config.eos,
                                      max_model_len=llm.config.max_model_len)
            assert row['generated_output_tokens'] == 64 and not row['output_validation_error']
            steps = llm.spec_engine.get_profile()['step_traces'][before:]
            assert steps
            for step in steps:
                assert len(step['sequences']) == 1
                seq = step['sequences'][0]
                k = seq['drafted_tokens']
                assert k == step['draft_steps_actual']
                assert 0 <= seq['accepted_draft_tokens'] <= k <= min(
                    llm.config.max_draft_tokens, max(0, seq['remaining_before'] - 1))
                if case == 'fixed4':
                    assert k == min(4, max(0, seq['remaining_before'] - 1))
            assert sum(s['sequences'][0]['accepted_draft_tokens'] + 1 for s in steps) + 1 == 64
            row.update(request_index=i, engine_step_traces=steps,
                       chosen_k=dict(Counter(s['draft_steps_actual'] for s in steps)))
            runtime = llm.model_runner.prefetch_runtime
            row['adaptive_state'] = runtime.adaptive_verify_snapshot()
            row['prefetch_counters'] = runtime.get_profile()
            result['requests'].append(row)
            save(out / 'result.json', result)
            print(f'{case} request {i}: TPOT={row["tpot_ms"]:.3f} ms; K={row["chosen_k"]}', flush=True)
        result['weight_check'] = check_weights(llm.model_runner)
        result['online_costs'] = llm.model_runner.prefetch_runtime.calibrated_cost_snapshot()
        result['profile'] = llm.get_profile()
        save(out / 'result.json', result)
    finally:
        llm.exit()


def summarize(out):
    summary = {}
    for case in ('fixed4', 'joint'):
        runs = [json.loads(p.read_text()) for p in sorted(out.glob(f'*_{case}/result.json'))]
        assert len(runs) == 2
        rows = [r for run in runs for r in run['requests']]
        ks = Counter()
        for r in rows:
            ks.update(r['chosen_k'])
        summary[case] = dict(processes=len(runs), requests=len(rows),
            mean_tpot_ms=statistics.mean(r['tpot_ms'] for r in rows),
            first_request_ms=statistics.mean(run['requests'][0]['tpot_ms'] for run in runs),
            repeated_request_ms=statistics.mean(r['tpot_ms'] for run in runs for r in run['requests'][1:]),
            max_request_ms=max(r['tpot_ms'] for r in rows),
            process_means_ms=[statistics.mean(r['tpot_ms'] for r in run['requests']) for run in runs],
            chosen_k=dict(ks), all_weight_samples_equal=all(run['weight_check']['all_samples_equal'] for run in runs))
    baseline, joint = summary['fixed4'], summary['joint']
    summary['acceptance'] = dict(target_ms=25.0,
        mean_below_target=joint['mean_tpot_ms'] <= 25,
        all_requests_below_target=joint['max_request_ms'] <= 25,
        no_mean_regression=joint['mean_tpot_ms'] <= baseline['mean_tpot_ms'],
        no_repeated_request_regression=joint['repeated_request_ms'] <= baseline['repeated_request_ms'],
        reduction_percent=(1 - joint['mean_tpot_ms'] / baseline['mean_tpot_ms']) * 100,
        scope='One 38-token prompt, 64 output tokens, batch=1, two independent processes per group.')
    save(out / 'summary.json', summary)
    print(json.dumps(summary, indent=2), flush=True)


def suite(out, count, gpu, affinity):
    out.mkdir(parents=True, exist_ok=False)
    sources = sorted([*ROOT.glob('nanovllm/**/*.py'), *ROOT.glob('configs/**/*.toml'), Path(__file__)])
    save(out / 'source_hashes.json', {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                                    for p in sources})
    for i, case in enumerate(('fixed4', 'joint', 'joint', 'fixed4')):
        run = out / f'{i}_{case}'
        run.mkdir()
        gpu_state = subprocess.check_output(['nvidia-smi', f'--id={gpu}',
            '--query-gpu=memory.used,utilization.gpu', '--format=csv,noheader,nounits'], text=True)
        assert int(gpu_state.split(',')[0]) < 100, f'GPU occupied: {gpu_state}'
        command = ['taskset', '--cpu-list', affinity, sys.executable, str(Path(__file__).resolve()),
                   '--case', case, '--output', str(run), '--requests', str(count)]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONPATH=str(ROOT))
        save(run / 'command.json', dict(argv=command, cwd=str(ROOT), gpu=gpu, gpu_before=gpu_state))
        started = time.time()
        with (run / 'run.log').open('w') as log:
            process = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        save(run / 'exit.json', dict(code=process.returncode, wall_seconds=time.time() - started))
        if process.returncode:
            raise SystemExit(f'{case} failed: {run / "run.log"}')
        data = json.loads((run / 'result.json').read_text())
        print(run.name, [round(r['tpot_ms'], 3) for r in data['requests']], flush=True)
    summarize(out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', choices=('fixed4', 'joint'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--requests', type=int, default=6)
    parser.add_argument('--gpu', type=int, default=2)
    parser.add_argument('--cpu-affinity', default='64-96')
    args = parser.parse_args()
    output = args.output.resolve()
    if args.case:
        worker(args.case, output, args.requests)
    else:
        suite(output, args.requests, args.gpu, args.cpu_affinity)
