#!/usr/bin/env python3
"""Download a pinned LongBench-Write snapshot and prepare the outlen experiment.

Standard library only; does not run inference. --verify works offline.
"""
import argparse
import csv
import hashlib
import io
import json
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import Request, urlopen

REVISION = "447539b356a8b09760b51eca876e19b6fc1f2dd7"
UPSTREAM = "evaluation/longbench_write_en.jsonl"
URL = f"https://raw.githubusercontent.com/THUDM/LongWriter/{REVISION}/{UPSTREAM}"
DEFAULT_OUT = Path(__file__).resolve().parents[1] / "datasets/longbench_write_en_ge8000"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def jsonl(rows):
    return ("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)).encode()


def csv_bytes(rows):
    out = io.StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue().encode()


def derived(raw):
    rows = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
    if len(rows) != 60:
        raise ValueError(f"Expected 60 English samples; got {len(rows)}")
    selected, requests = [], []
    for line, row in enumerate(rows, 1):
        if row["length"] < 8000:
            continue
        selected.append(row)
        requests.append({"request_id": f"lbw_en_{line:04d}", "source_line_1based": line,
                         "required_words": row["length"], "category": row["type"],
                         "prompt_sha256": sha(row["prompt"].encode()),
                         "messages": [{"role": "user", "content": row["prompt"]}]})
    if [r["source_line_1based"] for r in requests] != [57, 58, 59, 60]:
        raise ValueError("Unexpected selected rows in pinned snapshot")
    systems = ["CACHED", "KTransformers", "MoE-SpAc"]
    matrix = []
    for repeat in range(3):
        lengths = [1024, 2048, 4096, 8192]
        if repeat == 1:
            lengths.reverse()
        elif repeat == 2:
            lengths = [4096, 8192, 1024, 2048]
        order = systems[repeat:] + systems[:repeat]
        for length in lengths:
            for system in order:
                for request in requests:
                    matrix.append({"run_order": len(matrix) + 1, "phase": "main",
                                   "system": system, "repeat": repeat,
                                   "request_id": request["request_id"],
                                   "max_new_tokens": length, "seed": 20260719,
                                   "ignore_eos": "false"})
    pilot = [{"run_order": i + 1, "phase": "pilot", "system": s, "repeat": 0,
              "request_id": r["request_id"], "max_new_tokens": 8192,
              "seed": 20260719, "ignore_eos": "false"}
             for i, (s, r) in enumerate((s, r) for s in systems for r in requests)]
    return {"selected.original.jsonl": jsonl(selected), "requests.jsonl": jsonl(requests),
            "run_matrix.csv": csv_bytes(matrix), "pilot_matrix.csv": csv_bytes(pilot)}


def verify(out):
    manifest = json.loads((out / "manifest.json").read_text())
    if manifest["upstream_commit"] != REVISION or manifest["source_url"] != URL:
        raise ValueError("Manifest revision/source differs from pinned script")
    for name, metadata in manifest["files"].items():
        data = (out / name).read_bytes()
        if sha(data) != metadata["sha256"] or len(data) != metadata["bytes"]:
            raise ValueError(f"Checksum/size mismatch: {name}")
    expected = derived((out / "longbench_write_en.jsonl").read_bytes())
    for name, data in expected.items():
        if (out / name).read_bytes() != data:
            raise ValueError(f"Derivation mismatch: {name}")
    print(f"Verified: 60 source rows, 4 selected requests, 12 pilot + 144 main runs. {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify or (args.out / "manifest.json").exists():
        verify(args.out)
        return
    raw = urlopen(Request(URL, headers={"User-Agent": "LongBench-Write-experiment"}), timeout=60).read()
    files = {"longbench_write_en.jsonl": raw, **derived(raw)}
    args.out.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        destination = args.out / name
        if destination.exists() and destination.read_bytes() != data:
            raise ValueError(f"Refusing to replace different existing file: {destination}")
        destination.write_bytes(data)
    manifest = {"dataset": "LongBench-Write English subset", "upstream_commit": REVISION,
                "source_url": URL, "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
                "selection": "source length >= 8000 (English words; not generated tokens)",
                "source_rows": 60, "selected_rows": 4, "source_lines_1based": [57, 58, 59, 60],
                "files": {n: {"sha256": sha(d), "bytes": len(d)} for n, d in files.items()}}
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    verify(args.out)


if __name__ == "__main__":
    main()
