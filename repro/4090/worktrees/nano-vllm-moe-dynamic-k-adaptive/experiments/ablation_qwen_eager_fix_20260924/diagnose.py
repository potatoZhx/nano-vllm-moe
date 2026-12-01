"""Short diagnostic probes only; never merged into the MT10 ablation rows."""
import argparse
from collections import Counter
from contextlib import ExitStack
import cProfile
import dataclasses
import io
import os
from pathlib import Path
import pstats
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.ablation_qwen_mt10_20260924 import common as c, runtime


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--rung', choices=c.RUNGS[:3], required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--candidate', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    import torch
    from nanovllm import LLM
    from benchmarks.eval_tpot.metrics import run_prompt_generate
    from benchmarks.eval_tpot.runtime import reset_runtime_seed
    from nanovllm.models.qwen3_moe import Qwen3MoeForCausalLM

    c.v2.legacy.helper().bind_resources(False)
    c.v2.install_kv_budget(25)
    reset_runtime_seed(42)
    prompt = c.read(ROOT/'results/ablation_qwen_mt10_20260924_r1/plan.json')['prompts'][0]['tokens']
    original_forward = Qwen3MoeForCausalLM.forward
    llm = None
    counts = Counter()
    with ExitStack() as stack:
        stack.enter_context(runtime.matched_static_eager(True, counts))
        stack.enter_context(runtime.suppress_inactive_route_diagnostic())
        try:
            c.progress(args.output, 'loading')
            llm = LLM(str(c.MODEL), config='auto', **c.overrides(args.rung))
            c.save(args.output/'config.json', dataclasses.asdict(llm.config))
            matched_forward = Qwen3MoeForCausalLM.forward
            def generate(tokens=32):
                reset_runtime_seed(42)
                return run_prompt_generate(llm, prompt, temperature=0, max_tokens=tokens,
                    ignore_eos=True, eos_token_id=llm.config.eos, max_model_len=4096)
            generate()
            modes = ('matched_device_cpu', 'matched_no_device', 'generic_no_device')
            if args.candidate:
                modes = ('matched_no_device', 'quiet_events', 'compiled_plans', 'compiled_gpu')
            for name in modes:
                c.progress(args.output, name)
                torch.set_default_device('cpu' if name == 'matched_device_cpu' else None)
                Qwen3MoeForCausalLM.forward = original_forward if name == 'generic_no_device' else matched_forward
                if args.candidate:
                    from experiments.ablation_qwen_eager_fix_20260924 import candidate
                    if name == 'quiet_events':
                        candidate.install_quiet_events()
                    if name == 'compiled_plans':
                        candidate.install_plans()
                    if name == 'compiled_gpu':
                        candidate.install_gpu_core()
                    c.save(args.output/f'{name}_check.json', runtime.control_check(llm.model_runner))
                # Same seed/input, warmed operator shapes, no online cache changes.
                generate()
                rows = [generate() for _ in range(2)]
                c.save(args.output/f'{name}.json', rows)
                print(name, [r['tpot_ms'] for r in rows], flush=True)
                profiler = cProfile.Profile()
                profiler.enable()
                generate(16)
                profiler.disable()
                profiler.dump_stats(str(args.output/f'{name}.pstats'))
                stream = io.StringIO()
                pstats.Stats(profiler, stream=stream).strip_dirs().sort_stats('cumtime').print_stats(65)
                (args.output/f'{name}.txt').write_text(stream.getvalue())
            c.progress(args.output, 'complete')
        finally:
            if llm is not None:
                llm.exit()


if __name__ == '__main__':
    main()
