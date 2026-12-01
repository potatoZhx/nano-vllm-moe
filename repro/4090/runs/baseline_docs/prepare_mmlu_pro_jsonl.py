#!/usr/bin/env python3
"""Convert one MMLU-Pro parquet shard to a portable JSONL cache."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def convert(source: Path, output: Path) -> None:
    import pyarrow.parquet as pq

    if not source.is_file():
        raise FileNotFoundError(source)
    rows = pq.read_table(source).to_pylist()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(output)
    print(f"converted_rows={len(rows)}")
    print(f"mmlu_jsonl={output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    convert(args.source.expanduser().resolve(), args.output.expanduser().resolve())


if __name__ == "__main__":
    main()
