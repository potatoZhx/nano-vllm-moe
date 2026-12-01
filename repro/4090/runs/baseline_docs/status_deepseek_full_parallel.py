#!/usr/bin/env python3
"""Read live full-suite progress without interacting with worker processes."""
import argparse,json
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('--output-dir',type=Path)
a=p.parse_args()
root=a.output_dir or Path(Path('/home/linke/benchmark_outputs/deepseek_full_parallel_latest.txt').read_text().strip())
print(root)
for name in ['hybrimoe','mixtral_offloading','moe_infinity']:
 for dataset,n in [('mt_bench',80),('humaneval',164),('mmlu_pro',70)]:
  path=root/name/'datasets'/dataset/'results.jsonl'
  rows=[]
  if path.exists():
   for line in path.open():
    try:rows.append(json.loads(line))
    except json.JSONDecodeError:pass
  ok=sum(bool(x.get('ok')) for x in rows)
  print(f'{name:20} {dataset:12} {len(rows):5}/{n:<5} ok={ok} failed={len(rows)-ok}')
