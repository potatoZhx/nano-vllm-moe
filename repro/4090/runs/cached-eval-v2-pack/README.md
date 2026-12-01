# CACHED 评估实验归档（exp/cached-eval-v2）

与 `nano-vllm-moe` **同级** 的独立复制，不替代原仓库。原 run 仍在
`/home/linke/nano-vllm-moe/results/`。本目录只收录报告
`docs/experiment_report_cached_eval.md` 中记录的实验产物、画图脚本和文档。

快照见 `SNAPSHOT.txt`（引擎分支 `exp/cached-eval-v2`）。

## 目录

```
docs/
  experiment_report_cached_eval.md   # 本轮实验报告（含图）
  experiment_design_v2.md            # 论文侧 E1–E7 设计
  figures/                           # 报告用 PNG/PDF
results/
  ablation_ladder/                   # E5 A0–A5 + A5 三 workload（含 per-sample profile）
  sensitivity_cache/                 # E6 cache 轴（0.125–0.3125 完成；0.375 空目录=OOM）
  sensitivity_k/                     # E6 K 轴 k2..k12 六点 + collected.csv
  mechanism_analysis/                # E2/E3/E4/E7 聚合 CSV
  figures/                           # 与 docs/figures 相同的出图
  baselines/                         # E1 官方 7/19 CSV（early-stop / kt / MoE-SpAc / hybrimoe）
  inputs/mmlu_pro_validation.jsonl   # MMLU-Pro 70 样本输入
  logs/                              # exp_driver / e6_recovery / e6_k_axis
scripts/
  plot_eval_figs.py                  # E2–E6 出图
  plot_tpot_bar.py                   # E1 TPOT 条形图
  collect_eval_runs.py / analyze_*.py
  run_ablation_ladder.py / run_sensitivity.py / ...
```

## 未复制

- E6 cache 0.375/0.4375 的成功 run（4090 OOM / 未跑）
- 引擎源码、模型权重、无关历史 `results/*`

## 重画出图

聚合 CSV 已在 `results/{ablation_ladder,sensitivity_cache,mechanism_analysis}/`。
出图脚本读取 `--repo` 下的这些相对路径：

```bash
# 若在本归档内出图，先把目录布局当成 repo 根：
python scripts/plot_eval_figs.py --repo /home/linke/cached-eval-v2-pack \
    --only spec,cache,ablation,breakdown,sens
```

注意：当前 `plot_eval_figs.py` 的默认 `FIG_DIR` 是脚本所在目录；在本归档中
即写出到 `scripts/`。报告用图以 `docs/figures/` 与 `results/figures/` 为准。
