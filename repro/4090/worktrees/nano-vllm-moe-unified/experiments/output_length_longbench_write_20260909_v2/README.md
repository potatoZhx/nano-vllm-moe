# LongBench-Write 输出长度实验包

版本：2026-09-09 v2。数据和实验矩阵已准备，GPU 实验尚未执行。

## 入口

完整流程见 [实验文档](docs/experiment_output_length_longbench_write.md)。

服务器解压目录：`/home/linke/nano-vllm-moe-unified/experiments/output_length_longbench_write_20260909_v2/`。
正式数据目录：`/data1/datasets/longbench_write_en_ge8000/`。
引擎目录：`/home/linke/nano-vllm-moe-unified/`。

```bash
cd /home/linke/nano-vllm-moe-unified/experiments/output_length_longbench_write_20260909_v2
sha256sum -c SHA256SUMS
python3 scripts/prepare_longbench_write.py --verify
python3 scripts/prepare_longbench_write.py --out /data1/datasets/longbench_write_en_ge8000 --verify
```

## 内容

- `docs/`：完整运行协议，含接口适配、预检、运行顺序、计时、聚合和论文回填。
- `datasets/longbench_write_en_ge8000/`：60 条英文原数据、符合 length≥8000 的全部 4 条请求、来源与哈希 manifest、12 条 pilot 和 144 条 main 矩阵。
- `scripts/prepare_longbench_write.py`：固定上游 commit 的下载、筛选和离线校验工具；仅依赖 Python 标准库。
- `reference/`：本地历史 benchmark 入口、参数参考和快照来源。仅供阅读，不能覆盖 unified 引擎；这些不是即装即用的完整驱动。
- `SHA256SUMS`：包内文件校验清单；压缩包旁另有 `.sha256` 校验文件。

## 执行顺序

1. 完成本页校验，读取文档第 4–5 节，核对当前引擎接口和基线入口。
2. 接入公共 requests.jsonl、自然 EOS、相同输入及统一 TPOT 计时。旧 CACHED --output-lens 的兼容路径可能忽略 EOS，必须检查解析后的配置。
3. 完成 32-token 冒烟测试和自然停止测试。
4. 按 pilot_matrix.csv 执行 12 条预检；保留全部 4 条请求，检查真实输出长度和重复退化。
5. 按 run_matrix.csv 执行 144 条正式请求；三个系统串行使用 GPU。
6. 按文档第 8–11 节聚合、验收、出图和回填正文。

本包未包含当前三个引擎的已验证适配器，不会自行启动 GPU。文档中的适配伪代码不是可执行 CLI。
