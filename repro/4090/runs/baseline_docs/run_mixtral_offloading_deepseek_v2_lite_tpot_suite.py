#!/usr/bin/env python3
"""Run the three DeepSeek-V2-Lite dataset benchmarks in isolated processes."""
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from run_baseline_tpot_suite_common import BASELINES, build_parser, run_suite

if __name__ == "__main__":
    config = replace(BASELINES["mixtral_offloading"], benchmark_script=Path(__file__).with_name("bench_mixtral_offloading_deepseek_v2_lite_tpot.py"))
    parser = build_parser(config)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    parser.set_defaults(chat_template=False, output_dir=Path("/home/linke/benchmark_outputs") / f"mixtral_offloading_deepseek_v2_lite_suite_{stamp}")
    args = parser.parse_args()
    raise SystemExit(run_suite(config, args))
