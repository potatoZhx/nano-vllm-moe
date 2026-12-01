"""Nsight Systems profile of one full fixed-K=4 request, OFF or ON."""
import argparse
import dataclasses
import json
import os
from pathlib import Path
import random
import subprocess
import sys
from time import perf_counter

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'nanovllm').is_dir())
sys.path.insert(0, str(ROOT))
sys.path.append(str(Path(__file__).resolve().parent.parent))
from instrument import NativeTrace, annotate_graphs
from audit_instrument import PrefetchAudit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['off', 'on'], required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    os.chdir(ROOT)  # Auto-profile artifact paths are repository-relative.
    # These options would add segment/layer synchronization. Refuse them.
    for name in ('NANOVLLM_VERIFY_OP_EVENT_TIMING', 'NANOVLLM_DRAFT_OP_EVENT_TIMING',
                 'NANOVLLM_LATENCY_BREAKDOWN'):
        assert os.getenv(name, '0').lower() in ('0', '', 'false'), name
    os.environ['NANOVLLM_NVTX_RANGES'] = '1'
    import torch
    from nanovllm import LLM
    from benchmarks.eval_tpot.metrics import run_prompt_generate
    random.seed(42)
    torch.manual_seed(42)
    trace = NativeTrace()
    trace.install()
    overrides = dict(max_num_seqs=1, cpu_expert_execution_enabled=True,
                     spec_enable_prefetch=args.mode == 'on', max_draft_tokens=4,
                     draft_stop_policy='none', acceptance_predictor_enabled=False,
                     draft_tpot_model_free_route_cost_mode='shadow',
                     draft_tpot_stop_rule='first_increase')
    llm = LLM('/data1/models/Qwen3-30B-A3B', config='auto', **overrides)
    runner = llm.model_runner
    bounds = annotate_graphs(runner)
    audit = PrefetchAudit(runner)
    prompt = (ROOT / 'experiments/prefetch_pipeline/files/scripts/prefetch_pipeline/prompt.txt').read_text()
    tokens = llm.tokenizer.encode(prompt)
    result = dict(mode=args.mode, overrides=overrides, config=dataclasses.asdict(llm.config),
        git_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        prompt=prompt, prompt_tokens=tokens, abi=trace.abi, segment_boundaries=bounds,
        requests=[], rounds=[], notes=[
            'Separate profiling run; CUPTI node tracing adds overhead. Do not substitute its TPOT for the unprofiled benchmark.',
            'Native expert forward wall latency includes its internal parallel worker dispatch/join; excludes input copies, outer queue wait, Python and prefetch metadata processing.',
            'Zero CPU-route forward bodies are dispatch/bookkeeping, not expert compute.',
            'CPU result sync is the original native TaskQueue::sync body in the CUDA host callback, including wait and synchronization overhead; it is not CPU expert computation.',
            'No additional CUDA events or per-segment synchronization. Only capture-window endpoints synchronize.',
            'Same first request and fixed K=4 setting as prior comparison; routes/tokens may diverge between OFF and ON.'])
    step = llm.step
    draft = runner.run_draft
    verify = runner.run_verify
    step_index, round_index, draft_count = 0, -1, 0
    capturing = False

    def draft_wrapper(*a, **kw):
        nonlocal draft_count
        draft_count += 1
        audit.context = dict(round=round_index, draft=draft_count, phase='draft')
        with torch.cuda.nvtx.range(f'phase:draft:R{round_index}:D{draft_count}'):
            return draft(*a, **kw)

    def verify_wrapper(seqs, lengths, *a, **kw):
        audit.context = dict(round=round_index, draft=0, phase='verify')
        n = sum(lengths)
        remaining = seqs[0].max_tokens - (len(seqs[0].token_ids) - len(tokens) - draft_count)
        assert draft_count == min(4, max(0, remaining-1)), (draft_count, remaining)
        assert n == draft_count+1
        result['rounds'].append(dict(round=round_index, draft_count=draft_count,
            verify_tokens=n, bucket=runner._select_verify_bucket(n),
            context_token_ids=list(seqs[0].token_ids), tail=draft_count < 4))
        with torch.cuda.nvtx.range(f'phase:verify:R{round_index}:B{runner._select_verify_bucket(n)}'):
            return verify(seqs, lengths, *a, **kw)

    def step_wrapper():
        nonlocal step_index, round_index, draft_count, capturing
        if step_index == 0:  # Prefill is outside the capture window.
            value = step()
        else:
            if not capturing:
                torch.cuda.synchronize()
                torch.cuda.cudart().cudaProfilerStart()
                trace.enable(True)
                audit.enabled = True
                capturing = True
            round_index += 1
            draft_count = 0
            with torch.cuda.nvtx.range(f'round:R{round_index}'):
                value = step()
        step_index += 1
        return value

    llm.step = step_wrapper
    runner.run_draft = draft_wrapper
    runner.run_verify = verify_wrapper
    try:
        begin = perf_counter()
        row = run_prompt_generate(llm, tokens, temperature=0, max_tokens=64,
                                  ignore_eos=True, eos_token_id=llm.config.eos,
                                  max_model_len=llm.config.max_model_len)
        assert row['generated_output_tokens'] == 64 and not row['output_validation_error']
        result['requests'].append(row)
        with torch.cuda.nvtx.range('profile:final_drain'):
            runner._flush_pending_prefetch_metadata(block=True)
            torch.cuda.synchronize()
        audit.enabled = False
        result['prefetch_audit'] = audit.records
        result['engine_step_traces'] = llm.spec_engine.get_profile()['step_traces']
        result['prefetch_profile'] = dict(audit.runtime._profile) if audit.runtime else {}
        result['runner_prefetch_counters'] = dict(runner._profile)
        result['notes'].append('Additional Python prefetch attribution probes can change scheduling and adaptive budgets; use this run to diagnose calls, not to replace unprofiled latency.')
        trace.enable(False)
        torch.cuda.cudart().cudaProfilerStop()
        result['profile_request_wall_sec'] = perf_counter()-begin
        (args.output / f'{args.mode}.json').write_text(json.dumps(result, indent=2, default=str)+'\n')
        print(f'PROFILE DONE {args.mode}: {len(result["rounds"])} rounds, {row["tpot_ms"]:.3f} ms profiled TPOT', flush=True)
    finally:
        llm.step, runner.run_draft, runner.run_verify = step, draft, verify
        llm.exit()


if __name__ == '__main__':
    main()
