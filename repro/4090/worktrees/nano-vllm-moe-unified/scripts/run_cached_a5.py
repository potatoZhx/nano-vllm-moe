#!/usr/bin/env python3
"""Explicit CACHED E1/A5 entry for all three paper workloads."""

from __future__ import annotations

import sys

from run_ablation_ladder import main


if __name__ == "__main__":
    raise SystemExit(
        main(
            [
                *sys.argv[1:],
                "--only",
                "A5_cached",
                "--datasets",
                "mmlu_pro,mt_bench,humaneval",
            ]
        )
    )
