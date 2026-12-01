"""Same-input A1/A2 repair verification, separate from the 8-rung report."""
import argparse
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.ablation_qwen_mt10_20260924 import common as c, runtime


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    import torch
    from nanovllm import LLM
    from benchmarks.eval_tpot.metrics import run_prompt_generate
    from benchmarks.eval_tpot.runtime import reset_runtime_seed
    c.v2.legacy.helper().bind_resources(False)
    c.v2.install_kv_budget(25)
    baseline = ROOT/'results/ablation_qwen_mt10_20260924_r1'
    plan = c.read(baseline/'plan.json')
    c.save(args.output/'source_hashes.json', c.source_hashes())
    counts = Counter()
    llm = None
    reset_runtime_seed(42)
    try:
        with ExitStack() as stack:
            stack.enter_context(runtime.matched_static_eager(True, counts))
            stack.enter_context(runtime.suppress_inactive_route_diagnostic())
            c.progress(args.output, 'loading')
            llm = LLM(str(c.MODEL), config='auto', **c.overrides('A2_draft_eager'))
            assert torch._GLOBAL_DEVICE_CONTEXT.device_context is None
            stack.enter_context(runtime.dispatch_counters(llm.model_runner, counts))
            c.save(args.output/'operator_check.json', runtime.control_check(llm.model_runner))
            initial = runtime.placements(llm.model_runner)
            for rung, mode in [('A1_static_cache','heter'), ('A2_draft_eager','spec')]:
                # No model/cache changes: only select the engine's ordinary or
                # speculative driver, with both graph switches still disabled.
                llm.config.inference_mode = mode
                c.progress(args.output, 'running', rung=rung)
                reset_runtime_seed(42)
                run_prompt_generate(llm, plan['prompts'][0]['tokens'], temperature=0, max_tokens=32,
                    ignore_eos=True, eos_token_id=llm.config.eos, max_model_len=4096)
                counts.clear()
                reset_runtime_seed(42)
                row = run_prompt_generate(llm, plan['prompts'][0]['tokens'], temperature=0, max_tokens=512,
                    ignore_eos=True, eos_token_id=llm.config.eos, max_model_len=4096)
                c.assert_paths(counts, rung)
                assert runtime.placements(llm.model_runner) == initial
                assert row['generated_output_tokens'] == 512 and not row['output_validation_error']
                old = c.read(baseline/'smoke'/rung/'request_000.json')
                row.update(paths=dict(counts), baseline_tpot_ms=old['tpot_ms'],
                    same_tokens_as_baseline=row['generated_token_ids'] == old['generated_token_ids'])
                c.save(args.output/f'{rung}.json', row)
                print(rung, row['tpot_ms'], 'old', old['tpot_ms'], 'same_tokens',row['same_tokens_as_baseline'],flush=True)
            c.progress(args.output, 'complete')
    finally:
        if llm is not None:
            llm.exit()


if __name__ == '__main__':
    main()
