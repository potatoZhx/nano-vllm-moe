#!/usr/bin/env python3
"""Run the DeepSeek-V2-Lite TPOT suite through the same path as Qwen3."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any


SCRIPT_DIR = Path(__file__).resolve().parent
SHARED_SUITE = SCRIPT_DIR / "run_qwen3_cpu_experts_dataset_tpot_suite.py"


def load_shared_suite() -> Any:
    spec = importlib.util.spec_from_file_location("_dataset_tpot_suite", SHARED_SUITE)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"could not load shared benchmark suite: {SHARED_SUITE}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def main() -> int:
    suite = load_shared_suite()
    suite.DEFAULT_WORKER = SCRIPT_DIR / "bench_deepseek_v2_lite_cpu_experts_dataset_tpot.py"
    suite.BENCHMARK_MODEL_NAME = "DeepSeek-V2-Lite"
    suite.DEFAULT_MODEL_PATH = Path("/data1/models/DeepSeek-V2-Lite")
    suite.DEFAULT_RULE_PATH = SCRIPT_DIR / "DeepSeek-V2-Lite-serve-bf16-cpu-experts.yaml"
    suite.DEFAULT_OUTPUT_PREFIX = "ktransformers_deepseek_v2_lite_cpu_experts_tpot_suite"
    suite.DEFAULT_PROMPT_FORMAT = "raw"
    suite.__file__ = __file__
    return suite.main()


if __name__ == "__main__":
    raise SystemExit(main())
