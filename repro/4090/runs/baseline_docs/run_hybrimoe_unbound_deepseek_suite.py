#!/usr/bin/env python3
from pathlib import Path
from dataclasses import replace
import run_baseline_tpot_suite_common as suite
original=suite.benchmark_command

def command(*args,**kwargs):
    result=original(*args,**kwargs)
    assert result[:2]==['taskset','--cpu-list']
    return result[3:]
suite.benchmark_command=command
config=replace(suite.BASELINES['hybrimoe'],benchmark_script=Path(__file__).with_name('bench_hybrimoe_unbound_deepseek.py'),cpu_affinity='',cuda_visible_devices='2')
parser=suite.build_parser(config)
parser.set_defaults(mmlu_split='validation',limit=-1,max_new_tokens=512,sample=False,chat_template=False)
args=parser.parse_args()
args.extra_benchmark_arg += ['--model-path','/data1/models/DeepSeek-V2-Lite']
if not args.mmlu_jsonl:raise SystemExit('Pass existing validation JSONL to avoid the taskset-based converter')
raise SystemExit(suite.run_suite(config,args))
