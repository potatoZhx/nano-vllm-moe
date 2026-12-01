# Baseline dataset TPOT benchmarks

DeepSeek-V2-Lite 的适配、三数据集入口与单请求验收见 [运行说明](README_deepseek_v2_lite_tpot.md)。

The three entry points benchmark Qwen3-30B-A3B on MMLU-Pro, MT-Bench, and
HumanEval. Each process loads its model once and executes requests serially
with `batch_size=1`.

## Metric

For a request that generates `N` tokens, decode TPOT is measured over the
`N - 1` decode intervals after the first output token. TTFT is reported
separately. HybriMoE follows the KTransformers reference script and reports
steady-state CUDA Graph replay TPOT when graph replay samples are available;
the result JSONL also contains the value including graph capture.

All entry points use the same defaults:

- dataset root: `/data1/datasets`
- MMLU-Pro split: `validation` (select `test` with `--mmlu-split test`)
- maximum new tokens: 512
- Qwen3 thinking: disabled
- sampling: enabled, temperature 0.6, top-k 20, top-p 0.95
- prompt truncation: left, within a 4096-token context budget

Use `--no-sample` for a greedy comparison. Use the same decoding flags for
all three systems.

## Recommended failure-isolated suites

Each framework has a suite runner. It starts one independent subprocess per
dataset, so a model-load error, crash, or non-zero return code on one dataset
does not prevent the remaining datasets from running:

```bash
python /home/linke/baseline_docs/run_hybrimoe_tpot_suite.py
python /home/linke/baseline_docs/run_mixtral_offloading_tpot_suite.py
python /home/linke/baseline_docs/run_moe_infinity_tpot_suite.py
```

Their fixed default resource assignments are:

| Framework | GPU | CPU affinity | CPU inference threads |
| --- | ---: | --- | ---: |
| HybriMoE | 0 | 0-31 | 16 |
| Mixtral-Offloading | 1 | 32-63 | 16 |
| MoE-Infinity | 3 | 96-127 | 16 |

Run all three suites concurrently on those disjoint resources and produce one
combined CSV with:

```bash
python /home/linke/baseline_docs/run_all_baselines_tpot.py \
  --output-dir /home/linke/benchmark_outputs/all_baselines_tpot
```

The default matches the reference benchmark: 16 prompts per dataset and 512
maximum generated tokens. Add `--limit -1` for every prompt, or
`--sequential` to run frameworks one at a time. `--benchmark-dry-run` validates
all nine framework/dataset combinations without loading models.

MMLU-Pro is stored as Parquet, but HybriMoE and Mixtral-Offloading do not have
to install `pyarrow`. The suite runners automatically invoke
`prepare_mmlu_pro_jsonl.py` with the local MoE-Infinity Python environment and
pass the resulting cache through `--mmlu-jsonl`. A failed conversion is
recorded as an MMLU-Pro failure and the suite continues with MT-Bench and
HumanEval.

## Dry run

The dry run validates dataset paths and selection without loading a model:

```bash
/home/linke/miniconda3/envs/baseline_moe_infinity/bin/python \
  /home/linke/baseline_docs/bench_moe_infinity_tpot.py \
  --dataset all --limit 2 --dry-run --cpu-affinity ''
```

## Full commands

HybriMoE:

```bash
CUDA_VISIBLE_DEVICES=0 \
/home/linke/miniconda3/envs/baseline_hybrimoe/bin/python \
  /home/linke/baseline_docs/bench_hybrimoe_tpot.py \
  --dataset mmlu_pro --dataset mt_bench --dataset humaneval \
  --limit -1 --cpu-infer-threads 16 --cpu-affinity 0-31
```

Mixtral-Offloading:

```bash
CUDA_VISIBLE_DEVICES=1 \
/home/linke/miniconda3/envs/baseline_mixtral_offloading/bin/python \
  /home/linke/baseline_docs/bench_mixtral_offloading_tpot.py \
  --dataset mmlu_pro --dataset mt_bench --dataset humaneval \
  --limit -1 --cpu-infer-threads 16 --cpu-affinity 32-63
```

MoE-Infinity:

```bash
CUDA_VISIBLE_DEVICES=3 \
/home/linke/miniconda3/envs/baseline_moe_infinity/bin/python \
  /home/linke/baseline_docs/bench_moe_infinity_tpot.py \
  --dataset mmlu_pro --dataset mt_bench --dataset humaneval \
  --limit -1 --cpu-infer-threads 16 --cpu-affinity 96-127
```

To run only one workload, replace the three `--dataset` arguments with, for
example, `--dataset humaneval`. `--limit 16` is useful for a short smoke run.

## Outputs

Unless `--output-dir` is supplied, results are written under
`/home/linke/benchmark_outputs/<baseline>_tpot_<timestamp>/`:

- `run_config.json`: resolved arguments and command line
- `results.jsonl`: per-request timing, token counts, generated text, and errors
- `summary.csv`: per-dataset mean, median, P90, P95, and P99 TPOT
- `logs/`: captured backend output or traceback for each request

Each per-framework suite additionally writes:

- `datasets/<dataset>/`: the complete benchmark outputs for that dataset
- `logs/<dataset>.log`: full subprocess stdout/stderr
- `suite_status.json`: commands, exit codes, elapsed times, and failed datasets
- `tpot_summary.csv`: one aggregate row per dataset
- `tpot_records.csv`: combined per-request TPOT rows

The all-framework runner writes `all_baselines_tpot.csv` with nine rows (three
frameworks by three datasets), `all_baselines_status.json`, and one suite log
per framework. These aggregate files are rewritten atomically after each
completed dataset, so partial results remain usable if a later experiment
fails.
