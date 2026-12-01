#!/usr/bin/env python3
"""Run independent prefetch off/on requests and collect one round from each."""
import argparse
import dataclasses
import json
from pathlib import Path
import random
import subprocess
import sys

# Works both after git apply and from experiments/prefetch_pipeline/files/.
ROOT = next((p for p in Path(__file__).resolve().parents if (p / 'nanovllm').is_dir()),
            Path(__file__).resolve().parents[2])
sys.path.insert(0, str(ROOT))


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', required=True)
    p.add_argument('--config', default='auto')
    p.add_argument('--overrides', type=Path, help='JSON object passed as LLM keyword overrides')
    p.add_argument('--prompt-file', type=Path, required=True, help='UTF-8 plain text, no implicit chat template')
    p.add_argument('--output', type=Path, required=True, help='New directory; existing results are never overwritten')
    p.add_argument('--round-index', type=int, default=2, help='Zero-based decode round, after initialization/prefill')
    p.add_argument('--output-tokens', type=int, default=64)
    p.add_argument('--k', type=int, default=4)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--mode', choices=['off', 'on'], help=argparse.SUPPRESS)
    return p


def worker(args):
    import torch
    from nanovllm import LLM, SamplingParams
    from collect import Collector
    overrides = json.loads(args.overrides.read_text()) if args.overrides else {}
    overrides.update(inference_mode='spec', tensor_parallel_size=1,
                     max_draft_tokens=args.k, draft_stop_policy='none', acceptance_predictor_enabled=False,
                     draft_tpot_model_free_route_cost_mode='shadow', draft_tpot_stop_rule='first_increase',
                     spec_enable_prefetch=args.mode == 'on',
                     engine_profile=False, engine_profile_cuda_sync=False,
                     profile_nvtx_ranges=False, draft_torch_profile_dir='',
                     verify_torch_profile_dir='', transfer_aware_profile=False)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    llm = LLM(args.model, config=args.config, **overrides)
    collector = Collector()
    collector.install()  # Graph capture / model initialization already completed.
    try:
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        collector.start()
        outputs = llm.generate([args.prompt_file.read_text(encoding='utf-8')],
                               SamplingParams(temperature=0, max_tokens=args.output_tokens, ignore_eos=True))
        result = collector.finish(args.round_index)
        result.update(mode=args.mode, schema_version=1, synthetic=False, k=args.k,
                      seed=args.seed, model=args.model, config=args.config,
                      timing_kind='CUDA-event execution spans; includes dependency and host-enqueue gaps',
                      overrides=overrides, outputs=outputs,
                      resolved_config=dataclasses.asdict(llm.config),
                      git_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip())
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / f'{args.mode}.json').write_text(json.dumps(result, indent=2, default=str)+'\n')
    finally:
        collector.restore()


def main():
    args = parser().parse_args()
    if args.k < 1 or args.round_index < 0 or args.output_tokens < 1:
        raise SystemExit('k/output-tokens must be positive; round-index must be nonnegative')
    if args.mode:
        worker(args)
        return
    args.output.mkdir(parents=True, exist_ok=False)
    commands = []
    for mode in ('off', 'on'):
        command = [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:], '--mode', mode]
        commands.append(command)
        (args.output / 'commands.json').write_text(json.dumps(commands, indent=2)+'\n')
        with (args.output / f'{mode}.log').open('w') as log:
            subprocess.run(command, cwd=Path.cwd(), stdout=log, stderr=subprocess.STDOUT, check=True)
    cases = [json.loads((args.output / f'{mode}.json').read_text()) for mode in ('off', 'on')]
    payload = dict(schema_version=1, synthetic=False, cases=cases)
    (args.output / 'pipeline.json').write_text(json.dumps(payload, indent=2)+'\n')
    print(args.output / 'pipeline.json')


if __name__ == '__main__':
    main()
