# §5.2.3 Output Length：LongBench-Write 英文长输出实验

版本：2026-09-09。状态：**数据已下载并校验；实验矩阵已生成；GPU 推理尚未执行。**

本文替代旧 runbook 第 4 章的实验方案。目标系统为 CACHED、KTransformers、MoE-SpAc；输出上限为 1024、2048、4096、8192 tokens。采用用户指定的 LongBench-Write 英文子集，按源数据 `length >= 8000` 选出全部 4 条请求。本文中的下载和校验命令可直接执行；服务器引擎适配须完成第 5 节的检查，不能把尚未确认的参数当作已有 CLI。

## 1. 实验问题与边界

问题：同一组长写作请求持续生成时，CACHED 相比两个 baseline 的 decode TPOT 如何随输出长度变化？变化是否对应 attention/KV 开销、专家访问模式或投机接受率的变化？

- 平台：RTX 4090 24 GB + EPYC 9554 主机；batch size = 1，单请求顺序执行，CPU 专家计算 16 线程。
- 目标模型：Qwen3-30B-A3B；权重版本、精度、tokenizer 必须记录并对齐。
- 工作负载：4 条原始英文 prompt，所有系统和长度共用，不重新抽样、不改写、不拼接多次响应。
- 每配置 3 次重复，固定 seed=20260719。重复用于观测运行波动，不增加独立 prompt 数量。
- 主实验使用自然 EOS，长度上限是上限，不是强制最小输出量。
- 本节是 4 条请求的受控长度敏感性实验，不声称覆盖一般流量，不报告有代表性的 P90/P99，也不评价完整 benchmark 的写作能力。

## 2. 数据来源与本地文件

上游：[THUDM/LongWriter](https://github.com/THUDM/LongWriter)。论文：[LongWriter, ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/file/59f278de1619bdb6b53fd04e8e0976e0-Paper-Conference.pdf)。

固定仓库 commit：`447539b356a8b09760b51eca876e19b6fc1f2dd7`。

源文件：`evaluation/longbench_write_en.jsonl`，共 60 条。固定版本下载地址：

<https://raw.githubusercontent.com/THUDM/LongWriter/447539b356a8b09760b51eca876e19b6fc1f2dd7/evaluation/longbench_write_en.jsonl>

**筛选依据是元数据中的要求词数，不是参考答案长度，也不是 Qwen tokenizer 的 token 数。** 此文件只有 prompt/type/length，没有参考长答案。不要把 `length=10000` 写成“已有 10000-token 输出”。

| request_id | 源文件行号（1-based） | length（要求英文词数） | 原始类别 | 主题摘要 |
|---|---:|---:|---|---|
| lbw_en_0057 | 57 | 10000 | Academic and Monograph | 相控阵天线的数学基础 |
| lbw_en_0058 | 58 | 10000 | Literature and Creative Writing | 1916 年维也纳画家 Sony Wang 的反战小说 |
| lbw_en_0059 | 59 | 10000 | Literature and Creative Writing | Kintu 追寻人生意义的小说 |
| lbw_en_0060 | 60 | 12000 | Popular Science | 贝宁共和国十大商业机会 |

第三条 prompt 本身要求 50 页小说，`length=10000` 是源数据标注；保留该差异，不能为统一格式而改 prompt。第四条类别也保留上游的 Popular Science 标注。

本地目录（论文仓库下）：

```text
figs/cached-eval-v2-pack/
  datasets/longbench_write_en_ge8000/
    longbench_write_en.jsonl    # 上游原文件，字节不变，60 条
    selected.original.jsonl    # 4 条原始记录，字段值不变
    requests.jsonl             # 4 条统一 messages 请求，附来源和 prompt SHA256
    manifest.json              # commit、URL、UTC 下载时间、文件 SHA256/大小
    pilot_matrix.csv           # 12 条预检运行任务
    run_matrix.csv             # 144 条正式运行任务
  scripts/prepare_longbench_write.py
  docs/experiment_output_length_longbench_write.md
```

`requests.jsonl` 是实验交换格式，并不表示当前三个引擎已支持直接读取。每条包含 `request_id`、`source_line_1based`、`required_words`、`category`、`prompt_sha256`、`messages`。

## 3. 下载、重建与离线校验

### 3.1 服务器实验包入口

服务器实验包目录：`/home/linke/nano-vllm-moe-unified/experiments/output_length_longbench_write_20260909_v2/`。
包内有本文、数据副本、校验脚本、实验矩阵和历史接口参考。进入该目录后可直接执行：

```bash
sha256sum -c SHA256SUMS
python3 scripts/prepare_longbench_write.py --verify
python3 scripts/prepare_longbench_write.py \
  --out /data1/datasets/longbench_write_en_ge8000 --verify
```

三个系统正式读取 `/data1/datasets/longbench_write_en_ge8000/requests.jsonl`，实验包内数据用于归档核验。先阅读包内 `README.md`，再按本文第 5–11 节执行。包中的 `reference/` 是历史接口参考，不是当前 unified 引擎的安装文件，不能覆盖服务器引擎源码。

### 3.2 从本地论文仓库下载和同步

在本地终端执行；只需要 Python 3 标准库。脚本首次运行从固定 commit 下载，生成筛选集和矩阵。已存在 manifest 时只校验，不覆盖已有数据。重下请使用另一个 `--out` 目录。

```bash
cd /Users/zhangxuan/Desktop/MoE_Sd/6a0d76217a2c2568739eda21
python3 figs/cached-eval-v2-pack/scripts/prepare_longbench_write.py
python3 figs/cached-eval-v2-pack/scripts/prepare_longbench_write.py --verify
```

期望输出：`60 source rows, 4 selected requests, 12 pilot + 144 main runs`。校验同时检查文件 SHA256/大小，并从原始文件重新推导筛选结果和矩阵；不仅检查行数。

在新目录复现下载：

```bash
python3 figs/cached-eval-v2-pack/scripts/prepare_longbench_write.py \
  --out /tmp/longbench_write_en_ge8000_reproduction
```

传输到用户指定的 4090 数据集目录（在本地终端执行；不会启动 GPU）：

```bash
ssh -o ClearAllForwardings=yes 4090 'mkdir -p /data1/datasets/longbench_write_en_ge8000'
rsync -av -e 'ssh -o ClearAllForwardings=yes' \
  figs/cached-eval-v2-pack/datasets/longbench_write_en_ge8000/ \
  4090:/data1/datasets/longbench_write_en_ge8000/
ssh -o ClearAllForwardings=yes 4090 \
  'python3 - --out /data1/datasets/longbench_write_en_ge8000 --verify' \
  < figs/cached-eval-v2-pack/scripts/prepare_longbench_write.py
```

服务器数据目录固定为 `/data1/datasets/longbench_write_en_ge8000/`，三个系统均从这里读取同一份 `requests.jsonl`。文件 URL 和源码 commit 固定；不要在服务器上重新从 main 筛选另一份数据。保留来源信息；本实验未核定上游数据的单独再分发许可，不据此赋予额外许可。

## 4. 冻结配置与显存策略

每个系统保存一份 `resolved_config.json`，至少包括：

| 配置组 | 必须记录的内容 |
|---|---|
| 环境 | GPU UUID/显存、CPU/NUMA、CPU affinity、线程数、驱动、CUDA、PyTorch、引擎 commit 和未提交 diff |
| 目标模型 | 路径/模型 revision、权重清单或哈希、dtype/量化方式、tokenizer revision、chat template 哈希 |
| 解码 | temperature=0、采样截断关闭、seed、所有 stop IDs/strings、自然 EOS、上限 L |
| 缓存 | 专家槽位/字节、KV dtype/容量、是否预分配、最大上下文、是否存在动态缓存调整 |
| 投机 | CACHED 控制器 preset/完整展开参数/预测器版本；MoE-SpAc drafter 型号、精度、版本和参数 |
| 工程设置 | kernel/CPU 后端、CUDA graph 配置、warmup、graph capture 计时口径、profiling 开关 |

最大上下文至少能容纳最长输入 token 数 + 8192 + 引擎要求的投机暂存余量。`max_new_tokens` 不包含输入 token。

采用以下显存方案：先确认各系统 8192 上限可运行；随后在整个长度扫描内固定各系统自己的专家缓存容量和 KV 预留策略，不因长度点临时调参。总 GPU 容量相同，但不要求三个系统的专家缓存字节完全相同，因为 MoE-SpAc 还有独立 drafter 的内存开销。公开各自实际分配。

若 CACHED 原 0.3125 缓存比例在最长长度 OOM，可以在正式运行前选择可行配置，并对所有长度统一重跑；不能只降低 8192 点的缓存然后称为纯长度效应。若坚持保留原配置，OOM 就是该配置的结果，不能补投影值。

采用预留最大长度 KV + 固定专家缓存时，本实验研究长 decode 的耗时变化，**不能声称测到了 KV 动态挤压专家缓存**。必须区分 KV 有效占用和分配/预留占用。

## 5. 服务器引擎适配：正式运行前必做

### 5.1 本地已核实的接口限制

本地快照 `scripts/bench_eval_workload_tpot.py` 是薄入口，依赖完整引擎中的 `nanovllm.benchmarks.eval_tpot.*`；快照不包含这些模块。其文件头明确说明：**`--output-lens N`（N>0）进入旧兼容路径，会忽略 EOS**，不能直接照旧 runbook 设置成 8192。

本地 KTransformers/MoE-SpAc 只有旧结果 CSV，没有完整 benchmark 驱动源码。因此本节不提供臆造的 `--dataset longbench_write` 或 baseline 参数。服务器上需要实现/核对下列输入、停止和计时契约；实现后才能把矩阵作为运行任务。

### 5.2 检查现有入口

在服务器执行（只读检查）：

```bash
cd /home/linke/nano-vllm-moe-unified
/home/linke/miniconda3/envs/nano_moe/bin/python scripts/bench_eval_workload_tpot.py --help
rg -n 'ignore_eos|output_lens|max_new_tokens|load_dataset_samples|prepare_prompt_tokens|TPOT_DEFINITION' nanovllm/benchmarks/eval_tpot
rg --files /home/linke/ktransformers /home/linke/MoE-SpAc | rg '(benchmark|bench|tpot|suite).*\.py$'
```

定位两个 baseline 驱动后检查其 `--help` 和 decode loop，并保存实际完整启动命令为 `command.txt`。不要把路径相似的旧结果目录当作可执行程序。

### 5.3 必须满足的适配契约

1. 从 `requests.jsonl` 读取 user content，只应用一次共同的 Qwen chat template；不加入额外 system prompt、few-shot 或任务专属后缀。保存 tokenized prompt，验证三个系统目标输入 token IDs 相同。
2. CACHED 的 dataset loader 增加对应数据读取路径，或使用已有通用 JSONL loader；读取 4 条，不走 MMLU-Pro 格式化分支。长度和 EOS 参数必须解耦，在解析后的 config 中验证自然 EOS 生效。
3. 三个系统设置 **max_new_tokens=L、ignore_eos=false、无强制最小长度**。使用模型原生停止 token 集合；不要把普通标点或章节分隔符设为 stop string。
4. 目标模型 greedy 解码。CACHED/MoE-SpAc 保留各自既定且已核对版本的投机算法。旧快照的 `k12_transfer_step`、Kmax=12、segment=12、verify prefetch boundary=4、16-thread `avx2_bf16` 只作为历史配置参照，不能未经确认当作当前控制器版本。
5. 投机一轮中遇到有效 EOS 后停止提交；尾轮只提交剩余预算允许的 token。保留完整尾轮耗时，但分母只计真正提交的 token，不能计被拒绝草稿或截断后未交付 token。
6. 保存每请求文本、所有提交 token IDs、first/last token 时间、实际生成数、停止原因、错误信息；诊断运行另保存投机轮 trace。
7. 结果不以终端打印时间或 HTTP 缓冲 flush 时间作为 token 时间。按引擎完成提交的边界记录单调时钟；必要的 GPU 完成同步纳入统一计时边界，不能仅计 kernel enqueue 时间。
8. 新实验输出写独立目录，不覆盖旧 MMLU-Pro 结果。adapter 与引擎修改保存 commit/diff。

这些步骤是服务器实现要求，**当前交付没有完成这三个引擎的适配，也没有启动远程推理**。

### 5.4 冒烟测试

正式预检前，各系统用第一条请求跑 max_new_tokens=32；检查输入 IDs、输出长度上限、文本/token 对应、停止原因、计时字段和 GPU 资源释放。32 token 到达上限不能证明 EOS 路径正确；另外用一个短回答 smoke prompt（不进入正式数据）让其自然结束，确认三个系统确实尊重原生停止 token。验证投机尾轮不会超交付预算。

## 6. 长输出预检（12 条任务）

按 `pilot_matrix.csv`，3 系统 × 4 请求 × 8192 上限 × 1 次运行。预检不是强制输出到 8192。使用正式配置、自然 EOS，保存所有生成文本与诊断指标；预检结果单独保留，不充当正式三次重复之一。

每条请求记录：

- 实际生成 tokens、停止原因、是否到达 1024/2048/4096/8192 各点。
- 检查全文及后半段是否正常推进内容；记录明显逐字/逐段循环的开始位置和片段证据。
- 每 1024 token 左右的局部 TPOT、接受率/MAL、CPU 路由、KV/显存占用。详细 trace 若干扰性能，只用于本阶段诊断，不混入主结果。
- 重复 n-gram 比例可作辅助，不设一个未经验证的阈值直接删请求；数学公式和代码合法重复不自动等同退化。

预检后的处理规则：

| 结果 | 后续处理 |
|---|---|
| 4 条在三个系统上均能正常达到 8192 | 进入完整矩阵，比较实际截断长度；继续检查正式重复中的提前停止 |
| 部分提前 EOS，但文本正常 | 保留全部 4 条；可以运行上限敏感性实验，但横轴只能称 Maximum output budget；每点报告到达率和实际长度，不能把它写成全是 L-token 输出 |
| 部分进入明显重复循环 | 保留原始记录和标记，检查配置；若确实是模型退化，则对应结果不能无条件支撑有效长生成优势，不通过屏蔽 EOS 或临时改采样参数修饰曲线 |
| OOM/引擎错误 | 如实保存状态；排查配置或实现，修复后按统一版本重跑相关矩阵；不得默默跳过失败请求 |

**所选 4 条是全部符合用户筛选条件的请求，不按 CACHED 加速比再次筛选，也不临时替换成长得更好的其他数据。** 若要修改工作负载或降低最高长度，作为后续方案变更单独记录。不能将各长度“能到达的不同请求子集”直接画成同一条无说明的长度曲线。

## 7. 正式执行矩阵（144 条请求）

`run_matrix.csv` 已生成：3 系统 × 4 长度 × 4 请求 × 3 重复 = **144 条推理请求**，对应 36 个 system/length/repeat 配置组，每组 4 条。独立 prompt 数始终为 4。

运行顺序已轮换：repeat=0/1/2 使用不同系统先后和长度先后，减少与时间顺序相关的偏差；每组保持相同的 4 条请求顺序。不同系统在同一张 GPU 上串行运行，不能为省时并行争抢同一 GPU/CPU 核组。

每个配置组执行：

1. 检查资源空闲、GPU UUID、CPU affinity/NUMA 和 16 专家线程设置；保存 `nvidia-smi` 等环境快照。
2. 加载系统并用独立、固定、短 warmup prompt 完成预热和可以预先完成的 graph capture；预热不计入结果，不用正式 4 条请求作 warmup。
3. 建立可复现的“新请求”初始状态。每条清空 KV、请求级状态、统计计数器及请求学习状态；专家缓存恢复该系统声明的初始化规则，再由本条 prefill 形成缓存状态。不得携带上一条正式请求的专家热度/自适应状态。若引擎没有可靠 reset，则为每请求启动新实例并同样预热，接受其启动时间成本。
4. 预热和 reset 后重置 seed。对每条以 L 上限自然生成，保存原始输出及规范结果。
5. 关闭该配置组，确认后台 prefetch/updater 任务结束；开始下一组。

不要在服务进程仍有异步工作时测下一条请求。记录预热、模型加载和 prefill 时间供排错，但不加入 decode TPOT。若有无法预热、仅在正式 decode 遇到的 graph capture，其时间应保留在主 wall-clock TPOT 内并单独记录；不能对一个 baseline 使用 replay-only，而对另一个使用包含 capture 的数字。

执行器逻辑（**伪代码，不是已实现的 CLI**）：

```python
for group in groups_in_csv_order(run_matrix, keys=("system", "max_new_tokens", "repeat")):
    adapter = load_verified_adapter(group.system, frozen_config[group.system])
    adapter.prepare_and_warmup()
    for row in group:
        adapter.reset_request_state()
        adapter.reset_seed(row.seed)
        result = adapter.generate(requests[row.request_id],
                                  max_new_tokens=row.max_new_tokens,
                                  ignore_eos=False)
        write_raw_and_normalized_result(result, row)
    adapter.close_and_join_workers()
```

建议每个请求目录：`results/output_length_lbw/main/<system>/L<L>/r<repeat>/<request_id>/`；pilot 放相邻的 `pilot/` 目录。避免直接用此伪代码名称尝试运行缺失程序。

## 8. 计时、日志与统一结果格式

### 8.1 主指标定义

设总提交输出 token 数为 N，第一个输出 token 交付时间为 t1，最后一个为 tN：

```text
decode_time_ms = 1000 × (tN - t1)
decode_token_count = N - 1
TPOT_ms = decode_time_ms / decode_token_count
```

该定义排除初始 prefill/首 token，对齐本地 CACHED benchmark 文件头的 `generated_output_tokens - 1` 定义。若 N≤1，TPOT 记 null，不能记 0。token 计数包括推理循环实际提交的特殊 token；原生终止 token 若已提交则计一次，并对三系统统一。禁止把原始输出 token 数、tokenizer 去特殊符号后的文本长度和循环迭代数混用。

投机轮一次提交多个 token 时共用该次提交边界；不能把 verify 耗时伪装成多个精确的逐 token 延迟。主实验使用独立 L 配置的完整运行结果，不从一次 8192 运行切片冒充四个独立配置。

### 8.2 必须保存的记录

每条请求一条规范 JSONL 记录（字段契约，不代表已经有实测值）：

```json
{
  "phase": "main", "system": "CACHED", "request_id": "lbw_en_0057",
  "repeat": 0, "seed": 20260719, "max_new_tokens": 1024,
  "dataset_sha256": "manifest中的requests.jsonl哈希",
  "config_sha256": "resolved_config的哈希",
  "input_tokens": null, "generated_tokens": null,
  "decode_token_count": null, "decode_time_ms": null, "tpot_ms": null,
  "finish_reason": null, "status": "pending", "reached_cap": null,
  "degeneration_flag": null, "degeneration_note": null,
  "raw_output_path": null, "token_ids_path": null, "error": null
}
```

`status` 使用 ok/error/oom；pending 仅用于模板，正式已执行记录不能保留 pending。`finish_reason` 区分 length/eos/stop/error；即使恰在 L 遇到 EOS，也同时保留真实停止原因与 `reached_cap=(N==L)`。

同目录保存 `command.txt`、`resolved_config.json`、原始引擎 JSON/日志、UTF-8 输出文本、输出 token ID 列表和 prompt token ID 列表。机制字段可另存：drafted/accepted/committed/rounds、verify CPU route numerator/denominator、传输字节、KV 有效/分配字节、峰值 GPU 内存、capture 时间。无法获取的字段为 null，不能用 0 代替。

长 trace 建议每轮记录累计提交数与累计 wall time。1024-token 诊断窗以真实提交边界为准，并显示实际起止 token 数；跨界轮整体归入一个窗口，不能伪造精确切分。CPU 路由比例从真实分子分母聚合，不能直接把 graph 下不更新的 miss counter 当作命中率。

### 8.3 主结果的 profiling 口径

性能测量只启用低开销的必要计时和结果落盘；文本写盘放到结束后。详细 trace、强制每算子同步和重型 profiler 用于独立诊断运行。若不得不启用 trace，在三个系统中核对开销并明示，不能把 pilot 的 profiler 运行与正式轻量运行混算。

## 9. 聚合、图表与有效性检查

先验证主矩阵中每个 `(system,L,repeat,request_id)` 恰有一条最终记录，共 144 个唯一键；重试记录另存并标识，不能把重试当新增样本。不得静默丢弃失败请求。

对每个 system/L/repeat，在 4 条都成功、且 decode_token_count>0 时计算：

```text
group_TPOT = sum(decode_time_ms_i) / sum(decode_token_count_i)
```

这是 token 加权 TPOT。对于真实到达同一个 L 的请求，各分母相等，等价于四请求平均；若有提前 EOS，则要报告实际总 token 数并明确为上限实验。失败组不生成完整组均值，保留可诊断的部分结果但不伪装成完整对比。

每个 system/L 的正式点为 3 个有效 group_TPOT 的均值，误差条报告三次重复的样本标准差（n=3）。另外必须展示四条请求各自的 TPOT/加速比，例如补充表或小图；运行重复的误差条不代表请求多样性的置信区间。

每个长度还应输出：`n_requests=4`、`n_repeats=3`、成功数/失败数、各 repeat 到达上限的请求数、实际长度 min/median/max、提前 EOS 数、退化标记数。加速比用相同统计口径的 baseline TPOT / CACHED TPOT；不先求每请求倒数再平均。

画图建议：

- 三条曲线：CACHED（#E15759）、KTransformers（#4E79A7）、MoE-SpAc（#59A14F）；x={1024,2048,4096,8192}，y=decode TPOT(ms/token)。
- 全部实际到达 L 时，轴名可写 Output length (tokens)；存在提前 EOS 时使用 Maximum output budget (tokens)，并配到达率/实际长度表。
- 若某点被明显退化支配，不隐藏实测值，标注并在正文限制解释；不能把它作为正常长文本加速的证据。
- 不报告四请求的 P90/P99；不把 12 次运行称为 12 条独立请求；不把低 TPOT 自动解释成缓存更有效。

正式交付验收：数据和配置哈希一致；三个系统 prompt token IDs 一致；生成数与 token 文件一致；N≤L；EOS 生效；计时定义相同；144 条状态齐全；所有异常有原始证据；在真实长度与退化诊断通过前，不写“8192 下优势稳定”。

## 10. GPU 时间估算与失败处理

若所有请求都到达上限，正式阶段每系统生成：

```text
4 requests × 3 repeats × (1024+2048+4096+8192) = 184320 tokens
3 systems total = 552960 tokens
pilot = 3 systems × 4 requests × 8192 = 98304 tokens
```

只作容量规划：若三个系统 TPOT 暂按旧短任务的约 31/67/55 ms 估算，则正式纯 decode 约 7.8 GPU 小时、pilot 约 1.4 小时，合计约 9.2 小时。长请求速度、prefill、加载、预热和资源等待会改变实际时间，不能沿用旧 runbook “3 小时完成”的预算承诺。

日志缺失、OOM、提前 EOS、长尾和退化分别记录，不能统一变成缺失数据后过滤。修复导致模型/解码/控制器/显存配置变化时生成新 config hash，重跑相应可比较矩阵。

## 11. 回填论文与旧图迁移

目前正文和图仍是旧 MMLU-Pro 128–1024 方案，本次文档不将其替换成未测结论。新结果验收后统一修改：

1. `sections/evaluation.tex` 的 §5.2.3：workload 改为上述 4 条英文请求；比较系统改为 CACHED/KT/MoE-SpAc；长度改为 1024–8192；声明自然 EOS、实际长度和重复方式，作为 §5.1 默认忽略 EOS 设置的显式例外。
2. `figs/data/output_length.csv`：迁移为新实验数据，旧值先归档；禁止复用原 512-token MMLU-Pro 锚点，禁止填投影值。
3. `figs/scripts/plot_outlen.py`：原脚本硬编码 Offload、128/256/512/1024、512 点加速标注和 y 轴上限；需要同步改系统、长度、误差条/异常表示和 y 轴范围，不能只换 CSV。
4. 图注、Description、正文须与实测相符；移除未经验证的“TPOT 平坦”“KV 已挤压专家缓存”和与 MoE-Lightning 的确定性机制对比。

可用的方法段模板（仅在该协议已执行且全部点到达长度时）：

> We evaluate output-length sensitivity using all four English LongBench-Write prompts whose annotated length requirement is at least 8,000 words. We preserve the original prompts and compare CACHED, KTransformers, and MoE-SpAc on Qwen3-30B-A3B with an RTX 4090. Each request is decoded independently with output caps of 1,024, 2,048, 4,096, and 8,192 tokens, using greedy decoding and respecting native stopping tokens. All requests reach the specified caps without post-EOS continuation. We report token-weighted decode TPOT, excluding the first-token latency, over three repetitions. This controlled four-prompt study measures length sensitivity rather than population-level workload performance.

如果未全部到达，必须将 “All requests reach…” 替换为真实到达情况，并写为 maximum-budget sensitivity，附实际长度表。关于性能趋势和加速倍数的句子留待真实数据。

## 12. 相关证据

- LongWriter 的 Appendix E.3 用 GLM-4-9B-chat 实验观察到，屏蔽 EOS 强制续写可能导致重复原文/词语/emoji。它支持本实验尊重 EOS 的选择，不直接证明本系统 TPOT 的变化方向。[原论文](https://proceedings.iclr.cc/paper_files/paper/2025/file/59f278de1619bdb6b53fd04e8e0976e0-Paper-Conference.pdf)
- LongDPO 实际采用 LongBench-Write 英文版进行评测，说明其作为长生成工作负载已有独立采用。[§4](https://arxiv.org/html/2502.02095v1)
- 本地 `scripts/bench_eval_workload_tpot.py` 文件头说明 `--output-lens` 的强制长度旧语义和 N−1 TPOT 定义；`scripts/run_ablation_ladder.py` 为历史 CACHED 参数参考；`SNAPSHOT.txt` 记录服务器引擎路径与快照版本。

当前完成清单：原始英文数据已下载；4 条筛选集、统一请求、SHA256 manifest、12 条 pilot 和 144 条 main 矩阵已生成并校验。服务器适配、长输出预检、正式 GPU 运行、聚合及论文回填尚未执行。
