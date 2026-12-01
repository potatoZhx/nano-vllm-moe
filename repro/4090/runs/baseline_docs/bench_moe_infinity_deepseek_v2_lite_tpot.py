#!/usr/bin/env python3
"""DeepSeek-V2-Lite base-model defaults for the shared moe_infinity benchmark."""
import sys
from bench_moe_infinity_tpot import main

if __name__ == "__main__":
    sys.argv[1:1] = ["--model-path", "/data1/models/DeepSeek-V2-Lite", "--no-chat-template", "--offload-path", "/tmp/moe-infinity-deepseek-v2-lite-offload", ]
    raise SystemExit(main())
