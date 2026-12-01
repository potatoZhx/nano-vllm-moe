#!/usr/bin/env python3
"""DeepSeek-V2-Lite base-model defaults for the shared hybrimoe benchmark."""
import sys
from bench_hybrimoe_tpot import main

if __name__ == "__main__":
    sys.argv[1:1] = ["--model-path", "/data1/models/DeepSeek-V2-Lite", "--no-chat-template", ]
    raise SystemExit(main())
