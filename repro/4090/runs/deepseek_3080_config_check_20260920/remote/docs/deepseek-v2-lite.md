# DeepSeek-V2-Lite 本地适配

输入模型：`~/models/DeepSeek-V2-Lite`。本配置在单张 RTX 3080 10 GiB 上运行，
复用仓库的 DeepSeek MLA/MoE 实现与 HF→GGUF 转换脚本。

## 论文配置及本机选择

来源：[MoE-SpAc §4.1、§4.2 / Table 3](https://arxiv.org/html/2603.09983v1)、
[DeepSeek 官方模型说明](https://huggingface.co/deepseek-ai/DeepSeek-V2-Lite)。

| 项目 | 论文 / 官方模型 | 本机配置 |
|---|---|---|
| target / draft | DeepSeek-V2-Lite / 同模型 INT4 版 | 同一本地 checkpoint 转 F16 / Q4_0 |
| INT4 格式 | 未指定具体 GGUF 量化格式 | Q4_0；不是声称论文使用 Q4_0 |
| 模型结构 | 27 层，首层 dense；26 个 MoE 层，每层 64 routed + 2 shared experts，top-6 | 从权重推导调度维度；shared experts 保持普通 FFN |
| hidden / expert intermediate | 2048 / 1408 | 使用本地 config.json |
| draft 长度 / K | 通用实验配置 8 / 4 | 8 / 4（`SPAC_UTILITY_LEVELS=4`） |
| 输出长度 / batch size | 512 / 1 | 512 / 单请求 |
| GPU 专家缓存 | §4.1 的 Qwen 主实验为 17%，未单独指定 DeepSeek 比例 | 128 / (26×64) = 7.69%，约 2112 MiB |
| draft GPU 放置 | 未给出本机适用配置 | 最后 8 层在 GPU，其余 CPU |
| context | 本地配置允许更长上下文 | target、draft 均显式限制到 4096 |

**实现与论文的差异**：论文写 λ=0.1，并描述频率差的自适应边界和在线 workload
balancer。当前仓库的 `StateMachine::update` 使用 activation−state、固定边界，
prefetch threshold 初值为 1，未实现论文完整的 λ 更新/在线优化。本次保留这套现有
算法，只增加可设置的 K 和模型适配；这些结果属于仓库实现的可运行验证，不能称为
论文性能的严格复现。Qwen 未设置环境变量时仍使用原有 K=5。

## 转换与运行

在仓库根目录执行：

```bash
cmake -S . -B build-cuda126 -DGGML_CUDA=ON \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.6/bin/nvcc \
  -DCUDAToolkit_ROOT=/usr/local/cuda-12.6 \
  -DCMAKE_CUDA_ARCHITECTURES=86 -DCMAKE_BUILD_TYPE=Release
cmake --build build-cuda126 --target llama-speculative llama-cli -j 16

# 本次已生成权重；已有文件会复用。
scripts/deepseek_v2_lite.sh prepare
scripts/deepseek_v2_lite.sh run -p 'The capital of France is' -n 32
```

默认产物：

- `~/models/DeepSeek-V2-Lite-SpAc128-F16.gguf`：407 tensors，33,638,628,352 bytes。
- `~/models/DeepSeek-V2-Lite-Draft-Q4_0.gguf`：404 tensors，8,851,045,152 bytes；无预取 tensor。
- `~/models/DeepSeek-V2-Lite-F16.gguf`：本次额外生成的无预取 F16 对照模型，404 tensors。

可以通过 `MODEL_DIR`、`TARGET_MODEL`、`DRAFT_MODEL`、`BUILD_DIR`、`PYTHON_BIN`、
`CUDA_VISIBLE_DEVICES`、`DRAFT_GPU_LAYERS`、`OMP_NUM_THREADS` 覆盖路径/设备。
`run` 后的参数直接传给 `llama-speculative`；默认 greedy sampling、seed=8。

转换器也可独立使用：

```bash
.venv/bin/python convert_hf_to_gguf.py ~/models/DeepSeek-V2-Lite \
  --outtype f16 --spac-prefetch-experts 128 --outfile /path/target.gguf
.venv/bin/python convert_hf_to_gguf.py ~/models/DeepSeek-V2-Lite \
  --outtype q4_0 --spac-prefetch-experts 0 --outfile /path/draft.gguf
```

本地运行时的 cache 上限是 `GGML_MAX_PREFETCH_NUM=128`。DeepSeek-V2-Lite 的
非零 cache 槽数须为 64–128；0 导出普通模型。旧版固定 512 槽的 target 需要重新转换。
不要把带 F16 预取缓存的 target 直接量化成 draft；draft 应使用 `--spac-prefetch-experts 0`。

## 修改与验证

- 调度维度由实际专家 tensors 推导，保留物理层索引；DeepSeek MoE 循环为 1→…→26→1。
- 模型加载从 GGUF 读取 cache 维度，转换时仅在首个 MoE 层生成一次 cache。
- `MUL_MAT_ID` 的 SpAc 图节点显式标记，普通 CPU MoE draft 不再错误跳过正数专家 ID。
- 数值回归覆盖 F32/Q4_0 普通 CPU 专家，以及 SpAc signed-ID 分支。
- 转换回归覆盖无 cache draft、非整层大小 cache、dense prefix 和专家权重保留。

```bash
cmake --build build-cuda126 --target test-spac-mul-mat-id -j 8
ctest --test-dir build-cuda126 -R '^test-spac-mul-mat-id$' --output-on-failure
.venv/bin/python tests/test-deepseek-spac-conversion.py
```

2026-09-11 的双模型 smoke：普通文本实际生成 41 tokens，draft 接受率 70.833%；
Fibonacci 代码补全实际生成 136 tokens，接受率 81.250%，decode 6.362 tokens/s。
现有 speculative 示例按整轮生成，`-n 32` / `-n 128` 可能超出少量 tokens。
这些是短请求功能测试，不是完整数据集吞吐/精度评测。

无预取 F16 与 SpAc F16 的同提示词 32-token 贪心输出完全一致，记录在
`reference-comparison.json`；这不等同于全量 logits/精度验证。
Qwen 回归在 context=1024、batch/ubatch=512 下完成，仍报告 48 层/128 专家和 K=5。
其首次 context=4096、默认较大 batch 的尝试因 draft context 显存不足退出，未纳入通过结果。

日志及权重元数据：`bench-results/deepseek-v2-lite-adaptation/`。

## 三数据集 TPOT benchmark

`scripts/bench_deepseek_tpot.py` 复用 Qwen 的 `run_tpot_benchmarks.py` 和
`bench_speculative_tpot.py`，保留相同的数据加载、提示词、逐请求运行及指标解析。
默认依次运行 MMLU-Pro validation、MT-Bench 首轮和 HumanEval，每个数据集各 1 条；
每个数据集使用独立进程，单个数据集失败后仍继续剩余数据集。

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/bench_deepseek_tpot.py \
  --limit 1 --output-dir bench-results/deepseek-three-dataset-one-request-20260911
```

默认使用前述 F16 target/Q4_0 draft、128 cache slots、K=4、draft=8、context=4096、
16 个计算线程、greedy sampling、seed=8、`-n 512`，不绑定 CPU 核。
`--taskset` 可指定 CPU 范围；`--limit -1` 跑全部请求；`--dataset` 可选择或重复指定
数据集。`--dry-run` 只验证数据加载和最终命令。其他共享 benchmark 参数可透传，
例如 `--offset 1`、`--mmlu-split test`。

主要指标是原脚本的 `decode_tpot_ms = decode_seconds × 1000 / decoded_tokens`，
包含 draft、target 验证及 decode 期间的调度耗时，不包含模型加载和初始 prefill。
不要以 target 单独的 `eval time / runs` 作为 speculative 总体 TPOT。
生成长度使用实际 token 数；原 speculative 示例可能在最后一轮超过 `-n` 的设置，
也可能遇到 EOS 提前结束。

输出目录包含 `deepseek_profile.json`（模型配置和环境）、`suite_config.json`、
`tpot_summary.csv`，以及各数据集的 `results.jsonl`、`summary.csv`、`logs/`。
单条请求是功能与延迟抽样，不代表数据集总体平均性能。

### 全量 test split 与显存利用率

2026-09-11 使用三数据集内最长提示词（MMLU-Pro test 约 1516 tokens）检查显存：
8 层 GPU draft 峰值 8677/10240 MiB（84.7%）；11 层峰值 9647/10240 MiB（94.2%），
剩余 593 MiB。两次 context=4096、batch=2048、ubatch=512、输出设置 64 tokens 均成功。
详见 `bench-results/deepseek-memory-20260911/README.md`。原默认仍为 8 层。

全量推荐命令（显式使用 MMLU-Pro **test**，默认 validation 只有 70 条）：

```bash
nohup env CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 .venv/bin/python \
  scripts/bench_deepseek_tpot.py \
  --limit -1 --mmlu-split test \
  --draft-gpu-layers 11 --ctx-size 4096 \
  --batch-size 2048 --ubatch-size 512 --n-predict 512 \
  --output-dir bench-results/deepseek-full-test-ngld11 \
  > bench-results/deepseek-full-test-ngld11.log 2>&1 &
```

此命令依次选取 MMLU-Pro test 12032 条、MT-Bench 首轮 80 条、HumanEval 164 条。
`--batch-size 2048` 用于容纳长提示词，`--ubatch-size 512` 保持实际计算块大小。
汇总保存在输出目录的 `tpot_summary.csv`，可用 `tail -f` 查看同名 `.log` 文件。
