"""Fixed K=4 OFF/ON latency measurements followed by a separate CPU-route probe."""
import argparse
import dataclasses
import json
from pathlib import Path
import random
import subprocess
import sys
from time import perf_counter

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'nanovllm').is_dir())
sys.path.insert(0, str(ROOT))


def save(path, value):
    path.write_text(json.dumps(value, indent=2, default=str) + '\n')


def worker(args):
    import torch
    from nanovllm import LLM
    from benchmarks.eval_tpot.metrics import run_prompt_generate

    random.seed(42)
    torch.manual_seed(42)
    overrides = dict(max_num_seqs=1, cpu_expert_execution_enabled=True,
                     spec_enable_prefetch=args.mode == 'on', max_draft_tokens=4,
                     draft_stop_policy='none', acceptance_predictor_enabled=False,
                     draft_tpot_model_free_route_cost_mode='shadow',
                     draft_tpot_stop_rule='first_increase')
    llm = LLM('/data1/models/Qwen3-30B-A3B', config='auto', **overrides)
    prompt = (ROOT / 'experiments/prefetch_pipeline/files/scripts/prefetch_pipeline/prompt.txt').read_text()
    tokens = llm.tokenizer.encode(prompt)
    result = dict(mode=args.mode, overrides=overrides, config=dataclasses.asdict(llm.config),
                  git_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                  prompt=prompt, prompt_tokens=tokens, latency_requests=[])

    def request(index):
        random.seed(42)
        torch.manual_seed(42)
        before = dict(llm.spec_engine._profile)
        row = run_prompt_generate(llm, tokens, temperature=0, max_tokens=64,
                                  ignore_eos=True, eos_token_id=llm.config.eos,
                                  max_model_len=llm.config.max_model_len)
        assert row['generated_output_tokens'] == 64 and not row['output_validation_error']
        row.update(request_index=index, seed=42)
        row['spec_profile_delta'] = {key: value-before.get(key, 0)
                                    for key, value in llm.spec_engine._profile.items()}
        return row

    def runtime_profile():
        runner = llm.model_runner
        if runner.prefetch_runtime is None:
            return {}
        with runner._prefetch_runtime_lock:
            return runner.prefetch_runtime.get_profile(reset=False)

    result['prefetch_before'] = runtime_profile()
    for index in range(3):
        # No pipeline hooks, extra CUDA events, profile flag, or per-round sync.
        row = request(index)
        result['latency_requests'].append(row)
        save(args.output / f'{args.mode}.json', result)
        print(f'{args.mode} latency request {index}: TPOT={row["tpot_ms"]:.3f} ms, rounds={row["decode_steps"]}', flush=True)
    result['prefetch_after_latency'] = runtime_profile()

    # A fourth, explicitly diagnostic request reads the existing CUDA-graph
    # counters after verify. Its synchronization overhead excludes it from TPOT
    # comparisons. No policy, routing, cache resets, or graph capture changes.
    runner = llm.model_runner
    layers = [layer.mlp for layer in runner.model.model.layers]
    assert len(layers) == 48
    verify = runner.run_verify
    draft = runner.run_draft
    probe = []
    draft_count = 0

    def counted_draft(*a, **kw):
        nonlocal draft_count
        draft_count += 1
        return draft(*a, **kw)

    def probed_verify(seqs, verify_lengths, *a, **kw):
        nonlocal draft_count
        context = list(seqs[0].token_ids)
        begin = perf_counter()
        value = verify(seqs, verify_lengths, *a, **kw)
        forward_host_ms = (perf_counter() - begin) * 1000
        read_start = perf_counter()
        counts = torch.stack([
            torch.stack((layer._graph_kt_cpu_route_count, layer._graph_kt_active_route_count))
            for layer in layers]).cpu().tolist()
        cpu = sum(int(row[0]) for row in counts)
        active = sum(int(row[1]) for row in counts)
        n = sum(verify_lengths)
        bucket = runner._select_verify_bucket(n)
        # The normal engine clips the final round to the remaining output
        # budget. This is not dynamic K; full non-terminal rounds stay at 4.
        remaining_before = seqs[0].max_tokens - (len(context)-len(tokens)-draft_count)
        assert draft_count == min(4, max(0, remaining_before-1)), (draft_count, remaining_before)
        assert n == draft_count + 1, (n, draft_count)
        assert all(0 <= c <= total and total == bucket * 8 for c, total in counts), counts
        probe.append(dict(round_index=len(probe), draft_count=draft_count,
                          verify_tokens=n, bucket=bucket, context_token_ids=context,
                          output_budget_limited=draft_count < 4,
                          cpu_routes=cpu, active_routes=active, cpu_route_fraction=cpu/active,
                          layer_counts=counts, verify_host_ms=forward_host_ms,
                          counter_readback_ms=(perf_counter()-read_start)*1000))
        draft_count = 0
        return value

    runner.run_draft = counted_draft
    runner.run_verify = probed_verify
    try:
        result['route_probe_request'] = request(3)
    finally:
        runner.run_draft = draft
        runner.run_verify = verify
    result['route_probe'] = probe
    result['prefetch_after_probe'] = runtime_profile()
    result['route_probe_note'] = ('CPU token-expert route counts recorded in existing verify CUDA graphs; '
        'not CPU busy time. The fourth request includes counter readback synchronization and is excluded from latency conclusions.')
    save(args.output / f'{args.mode}.json', result)
    print(f'{args.mode} probe: {len(probe)} rounds, CPU fraction={sum(r["cpu_routes"] for r in probe)/sum(r["active_routes"] for r in probe):.3%}', flush=True)
    llm.exit()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--mode', choices=['off', 'on'])
    args = p.parse_args()
    if args.mode:
        worker(args)
        return
    args.output.mkdir(parents=True, exist_ok=False)
    commands = []
    for mode in ('off', 'on'):
        command = [sys.executable, str(Path(__file__).resolve()), '--output', str(args.output), '--mode', mode]
        commands.append(command)
        save(args.output / 'commands.json', commands)
        with (args.output / f'{mode}.log').open('w') as log:
            subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
    print('Completed', args.output)


if __name__ == '__main__':
    main()
