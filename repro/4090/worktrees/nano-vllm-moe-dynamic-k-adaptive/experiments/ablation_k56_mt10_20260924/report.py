"""Audit actual K traces and produce one eight-rung figure per model/K suite."""
import argparse
import csv
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.ablation_k56_mt10_20260924 import protocol as p


def audit(output):
    plan = json.loads((output / "plan.json").read_text())
    c, _ = p.build(plan["model_key"], plan["fixed_k"])
    helper = p.load_module("k56_model_specific_auditor", p.base_directory(c.MODEL_KEY) / "report.py")
    helper.c = c
    result = helper.audit(output)
    assert plan["dynamic_k_range"] == [c.DYNAMIC_MIN, c.DYNAMIC_MAX]
    for i, rung in enumerate(c.RUNGS):
        cfg = plan["configs"][rung]
        assert cfg["max_draft_tokens"] == (4 if i < 2 else c.FIXED_K if i < 7 else c.DYNAMIC_MAX)
        if i < 3:
            check = c.read(output / "smoke" / rung / "operator_check.json")
            assert [x["tokens"] for x in check["checks"]] == [1, c.FIXED_K+1]
    return c, result


def write_csv(path, rows):
    fields = ["model", "fixed_k", "rung", "label", "samples", "tpot_ms", "p50_ms", "p90_ms",
              "previous_speedup", "speedup_vs_A0", "mean_k", "mal", "acceptance_rate",
              "slots", "routed_gpu_weight_bytes", "cuda_max_allocated", "prefetch_submits", "warning_requests"]
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_report(output):
    c, (plan, rows, quality, outputs, hashes) = audit(output)
    c.verify_frozen(plan)
    for row in rows:
        row.update(model=c.MODEL_KEY, fixed_k=c.FIXED_K)
    c.save(output / "summary.json", rows)
    c.save(output / "quality_flags.json", quality)
    c.save(output / "outputs.json", outputs)
    c.save(output / "audit.json", dict(integrity_passed=True, configurations=8, requests=80,
        audited_at=c.stamp(), token_identity_required=False, quality_judged=False,
        source_frozen=True, fixed_k=c.FIXED_K, raw_hashes=hashes))
    write_csv(output / "summary.csv", rows)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 4.2))
    bars = ax.bar(range(8), [s["tpot_ms"] for s in rows],
        color=["#8c96a0", "#778ca3", "#617b96", "#507baf", "#368eaf", "#30a190", "#69ab78", "#b5ac52"])
    ax.set_xticks(range(8), [f"A{i}\n{label}" for i, label in enumerate(c.LABELS)], fontsize=8)
    ax.set_ylabel("Decode TPOT (ms/token)")
    ax.set_title(f"{c.MODEL.name} — fixed K={c.FIXED_K} in A2–A6, native Dynamic K in A7\nMT10 smoke, one run", fontsize=10)
    ax.set_ylim(0, max(s["tpot_ms"] for s in rows)*1.17)
    for bar, row in zip(bars, rows):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.5,
                f"{row['tpot_ms']:.2f}", ha="center", fontsize=9)
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    fig.tight_layout()
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(output / f"ablation.{suffix}", dpi=180)
    plt.close(fig)

    def fmt(value):
        return "—" if value is None else f"{value:.3f}"

    lines = [f"# {c.MODEL.name}：固定 K={c.FIXED_K} 累加消融冒烟", "",
        "8/8 配置、80/80 计时请求完成；路径、权重、配置及逐轮 K 审计通过。", "",
        "| 档位 | TPOT ms/token | 相邻加速 | vs A0 | 平均 K | MAL | 接受率 | 告警请求 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in rows:
        rate = "—" if row["acceptance_rate"] is None else f"{row['acceptance_rate']:.2%}"
        lines.append(f"| {row['rung']} | {row['tpot_ms']:.3f} | {fmt(row['previous_speedup'])} | "
                     f"{row['speedup_vs_A0']:.3f} | {fmt(row['mean_k'])} | {fmt(row['mal'])} | {rate} | {row['warning_requests']}/10 |")
    lines += ["", "![累加图](ablation.png)", "", "## 口径", "",
        f"A2–A6 固定 K={c.FIXED_K}；A7 保留原生 Dynamic K={c.DYNAMIC_MIN}–{c.DYNAMIC_MAX}，"
        "不将 Dynamic K 上限改成该套固定 K。末尾剩余输出不足时允许较短 K。",
        "A0/A1 不使用 draft，A7 策略在两套之间相同；三档均独立重跑，不复用计时结果。", "",
        "A0 零 routed cache → A1 均匀静态 cache → A2 eager draft → A3 CUDA Graph → "
        "A4 rerouting → A5 updater → A6 profile 分层 slots → A7 Dynamic K。",
        f"A1–A5 每个 MoE 层 42 slots；A6/A7 总预算仍为 {sum(c.expected_slots(c.RUNGS[6]).values())}。"
        "DeepSeek 的 dense 第0层和 shared experts 始终在 GPU；A4 使用 DeepSeek round_robin / Qwen entropy_cache_bias。", "",
        "除 A2–A6 的固定 K 外，配置沿用上一轮；A0/A1 decode 和 A2 verify 仍采用相同算子 eager 执行，"
        f"没有 Graph capture/replay。计时前数值检查覆盖 1 和 {c.FIXED_K+1} token。", "",
        "GPU1 / CPU0–63 / NUMA0 / KT16 / BS1 / context4096 / KV25×256。"
        "MT40 索引0,4,8,12,16,20,24,28,32,36；greedy；seed42+原索引；512输出；ignore_eos；32-token预热。",
        "TPOT=1000×总decode秒数/总511间隔，不含加载、校准、Graph capture、预热、prefill。"
        "每档独立进程；档内缓存连续；在线组校准/预热可更新缓存，实际状态留档。", "",
        "## 限制", "", "每档10条单次冒烟，不构成统计显著性或质量无损结论。"
        "不要求跨档逐token相同；告警是重复/乱码轻量检查，未调用正式judge。"
        "上轮 DeepSeek 包括 A0 在内已有重复输出告警，本轮保持相同生成口径，不隐式修剪输出。", "",
        "配置、来源冻结见 plan.json；原始请求与trace见 smoke/；完整输出见 outputs.json。"]
    (output / "report.md").write_text("\n".join(lines)+"\n")


def write_batch_report(output):
    batch = json.loads((output / "batch_plan.json").read_text())
    rows, columns, hashes = [], {}, {}
    for job in batch["jobs"]:
        folder = output / job["name"]
        c, (plan, summaries, _, _, raw_hashes) = audit(folder)
        c.verify_frozen(plan)
        assert c.read(folder / "status.json")["state"] == "complete"
        assert c.read(folder / "audit.json")["raw_hashes"] == raw_hashes
        columns[job["name"]] = summaries
        hashes[job["name"]] = dict(plan_sha256=c.sha(folder / "plan.json"),
                                   audit_sha256=c.sha(folder / "audit.json"))
        rows.extend(dict(**row, model=c.MODEL_KEY, fixed_k=c.FIXED_K) for row in summaries)
    assert len(rows) == 32 and sum(row["samples"] for row in rows) == 320
    write_csv(output / "summary.csv", rows)
    c.save(output / "summary.json", rows)
    c.save(output / "audit.json", dict(integrity_passed=True, configurations=32, requests=320,
        audited_at=c.stamp(), token_identity_required=False, quality_judged=False, suites=hashes))
    names = list(columns)
    lines = ["# DeepSeek / Qwen：K=5、K=6 累加消融冒烟汇总", "",
             "4套、32档、320条请求全部完成。下表为 TPOT ms/token，越低越好。", "",
             "| 档位 | " + " | ".join(names) + " |", "| --- | " + " | ".join(["---:"]*4)+" |"]
    for i, rung in enumerate(c.RUNGS):
        lines.append("| "+rung+" | "+" | ".join(f"{columns[name][i]['tpot_ms']:.3f}" for name in names)+" |")
    lines += ["", "K=5/6 仅用于 A2–A6；A0/A1 不使用 draft，A7 仍为模型原生 Dynamic K。"
              "同配置重复档位独立重跑。单次MT10，不据小差异判断稳定收益；输出质量需单独评估。", ""]
    lines.extend(f"- [{name} 详细报告]({name}/report.md)" for name in names)
    (output / "report.md").write_text("\n".join(lines)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--batch", action="store_true")
    args = parser.parse_args()
    (write_batch_report if args.batch else write_report)(args.output)
