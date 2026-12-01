#!/usr/bin/env python3
"""Full-data entry, separate process per dataset, original three dataset formats."""
import sys
import os
from dataclasses import replace
from pathlib import Path
sys.path.insert(0,'/home/linke/baseline_docs')
from run_baseline_tpot_suite_common import BASELINES,build_parser,run_suite
cfg=replace(BASELINES['hybrimoe'],name='hybrimoe_paper_qwen3',benchmark_script=Path(__file__).with_name('bench_qwen3_paper.py'),cuda_visible_devices='2',cpu_affinity='64-95')
p=build_parser(cfg)
p.set_defaults(mmlu_split='validation',limit=-1,max_new_tokens=512,sample=False,chat_template=True)
p.add_argument('--cache-size',type=int,default=48)
p.add_argument('--prefetch-size',type=int,default=0)
a=p.parse_args()
os.environ['PYTORCH_ALLOC_CONF']='expandable_segments:True'
a.extra_benchmark_arg += ['--cache-size',str(a.cache_size),'--prefetch-size',str(a.prefetch_size),'--no-cuda-graph']
raise SystemExit(run_suite(cfg,a))
