#!/usr/bin/env python3
"""DeepSeek-V2-Lite base-model defaults for the shared mixtral_offloading benchmark."""
import sys
from bench_mixtral_offloading_tpot import main

if __name__ == "__main__":
    sys.argv[1:1] = ["--model-path", "/data1/models/DeepSeek-V2-Lite", "--no-chat-template", "--main-size", "208", "--offload-size", "1456", "--offload-per-layer", "56", ]
    raise SystemExit(main())
