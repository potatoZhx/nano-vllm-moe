"""DeepSeek adapter for the unchanged serial eight-rung smoke supervisor."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.ablation_deepseek_mt10_20260924 import common as c, runtime

shared = c.load_module("deepseek_mt10_serial_supervisor",
                      c.ROOT / "experiments/ablation_qwen_mt10_20260924/run.py")
shared.c = c
shared.runtime = runtime
assert_effective_config = shared.assert_effective_config

if __name__ == "__main__":
    shared.main()
