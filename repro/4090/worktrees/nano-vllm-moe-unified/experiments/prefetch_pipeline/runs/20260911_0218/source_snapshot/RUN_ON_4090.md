# 4090 运行入口

本目录可直接运行，无需先应用 patch。run.py 会向上定位现有 nanovllm 仓库。
所有实验/采集/绘图源码、默认 prompt、patch、文档及填充 JSON/PDF/PNG/SVG 均已包含。
依赖现有 nano_moe_refactor 环境、模型权重和仓库 artifacts，不重复打包这些大文件。

```bash
cd /home/linke/nano-vllm-moe-unified
# 当前模型环境缺少 matplotlib 时安装；启动脚本会先检查依赖。
/home/linke/miniconda3/envs/nano_moe_refactor/bin/python -m pip install -r experiments/prefetch_pipeline/requirements-plot.txt
GPU=0 OUTPUT_DIR=results/prefetch_pipeline_run01 bash experiments/prefetch_pipeline/run_experiment.sh
```

可通过环境变量设置 PYTHON、GPU、MODEL、CONFIG、PROMPT_FILE、K、ROUND_INDEX、
OUTPUT_TOKENS、OVERRIDES_JSON、OUTPUT_DIR。输出目录必须不存在。
脚本先顺序运行 OFF/ON，再绘制 figure_off 和 figure_on（PNG/PDF/SVG）。
不自动安装依赖，不自动应用 patch。本次交付没有启动完整模型实验。

检查或仅重画填充数据：

```bash
python experiments/prefetch_pipeline/files/scripts/prefetch_pipeline/test_collect.py
python experiments/prefetch_pipeline/files/scripts/prefetch_pipeline/plot.py --input experiments/prefetch_pipeline/demo/pipeline.json --output /tmp/prefetch_demo/figure
```

详细计时口径及 CPU graph callback 限制见 files/docs/experiments/prefetch_pipeline.md。
图例中的数据是填充数据，JSON 标有 synthetic；图片本身按要求不加说明文字。
