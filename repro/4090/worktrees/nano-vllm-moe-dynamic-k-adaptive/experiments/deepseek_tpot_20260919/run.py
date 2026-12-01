#!/usr/bin/env python3
"""Reproduce the fixed-output DeepSeek protocol with explicit kernel ablations."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = Path("/home/linke/benchmark_outputs/deepseek_dynamic_k_direct_default_20260915_full/suite_status.json")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True)
    parser.add_argument("--dataset", choices=("mt_bench", "mmlu_pro", "humaneval"), default="mt_bench")
    parser.add_argument("--samples", default="8")
    parser.add_argument("--output-tokens", type=int, default=512)
    parser.add_argument("--gpu", default="1")
    parser.add_argument("--port", type=int, default=39411)
    parser.add_argument("--flags-json", default="{}")
    parser.add_argument("--env-json", default="{}")
    args = parser.parse_args()
    destination = Path(__file__).resolve().parent / args.tag
    destination.mkdir(exist_ok=False)
    protocol = json.loads(PROTOCOL.read_text())
    command = list(next(run["command"] for run in protocol["runs"] if run["dataset"] == args.dataset))
    overrides = {
        "--num-samples": args.samples,
        "--output-dir": str(destination / "results"),
        "--output-lens": str(args.output_tokens),
        "--dist-port-base": str(args.port),
        **json.loads(args.flags_json),
    }
    for key, value in overrides.items():
        if key in command:
            command[command.index(key) + 1] = str(value)
        else:
            command.extend([key, str(value)])
    environment = {
        "CUDA_VISIBLE_DEVICES": args.gpu,
        "PYTHONPATH": str(ROOT),
        "PYTHONUNBUFFERED": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        **json.loads(args.env_json),
    }
    source_hashes = {
        str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
        for directory in ("nanovllm", "configs", "benchmarks/eval_tpot")
        for path in sorted((ROOT / directory).rglob("*"))
        if path.suffix in (".py", ".toml")
    }
    invocation = {
        "command": command, "environment": environment,
        "protocol_source": str(PROTOCOL), "source_sha256": source_hashes,
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (destination / "invocation.json").write_text(json.dumps(invocation, indent=2) + "\n")
    (destination / "source.patch").write_text(subprocess.check_output(["git", "diff"], cwd=ROOT, text=True))
    with (destination / "run.log").open("w") as log:
        process = subprocess.run(command, cwd=ROOT, env={**os.environ, **environment}, stdout=log, stderr=subprocess.STDOUT)
    invocation["return_code"] = process.returncode
    invocation["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    (destination / "invocation.json").write_text(json.dumps(invocation, indent=2) + "\n")
    print(json.dumps({"tag": args.tag, "return_code": process.returncode, "directory": str(destination)}), flush=True)
    raise SystemExit(process.returncode)


if __name__ == "__main__":
    main()
