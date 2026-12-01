"""Audit exactly 80 smoke requests and render one cumulative figure."""
from __future__ import annotations
import argparse
from collections import Counter
import csv
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.ablation_deepseek_mt10_20260924 import common as c
from experiments.ablation_deepseek_mt10_20260924.run import assert_effective_config


def audit(output):
    plan = c.read(output / "plan.json")
    summaries, quality, outputs, hashes = [], [], [], {}
    initials = []
    for i, rung in enumerate(c.RUNGS):
        folder = output / "smoke" / rung
        assert c.read(folder / "status.json")["state"] == "complete", rung
        saved = c.read(folder / "summary.json")
        cfg = c.read(folder / "resolved_config.json")
        assert_effective_config(cfg, plan["configs"][rung])
        assert saved["complete"] and cfg["enforce_eager"] == (i < 3)
        assert cfg["enable_speculative"] == (i >= 2)
        assert cfg["spec_enable_prefetch"] == (i >= 5)
        assert cfg["heterogeneous_gpu_cache_enabled"] == (i >= 1)
        assert cfg["heterogeneous_slot_allocation"] == ("profile_weighted" if i >= 6 else "uniform")
        assert cfg["num_kvcache_blocks"] == 25
        assert saved["memory"]["slots"] == plan["slots"][rung]
        assert saved["memory"]["active_expert_slots"] == (1092 if i else 0)
        assert saved["memory"]["shared_expert_parameter_bytes"] > 0
        assert set(saved["memory"]["slots"]) == {str(n) for n in range(1, 27)}
        if i == 0:
            assert saved["memory"]["routed_gpu_weight_bytes"] == 0
            assert saved["weight_check"]["no_routed_gpu_weights"]
        else:
            assert saved["weight_check"]["all_samples_equal"]
        c.assert_paths(saved["paths"], rung)
        c.assert_paths(c.read(folder / "warmup_paths.json"), rung)
        if i < 3:
            assert c.read(folder / "operator_check.json")["passed"]
        initial = c.read(folder / "initial_slots.json")
        initials.append(initial)
        if i:
            baseline_memory = c.read(output / "smoke" / c.RUNGS[0] / "summary.json")["memory"]
            assert saved["memory"]["shared_expert_parameter_bytes"] == baseline_memory["shared_expert_parameter_bytes"]
        if i < 5:
            assert initial == c.read(folder / "measured_start_slots.json")
            assert not saved["prefetch"]
        else:
            assert saved["prefetch"].get("prefetch_submit_count", 0) > 0
        assert len(list(folder.glob("request_*.json"))) == len(list(folder.glob("trace_*.json"))) == 10
        rows, flags = [], []
        for n, prompt in enumerate(plan["prompts"]):
            row = c.read(folder / f"request_{n:03d}.json")
            traces = c.read(folder / f"trace_{n:03d}.json")
            assert row["sample_id"] == prompt["id"] and row["source_index"] == prompt["source_index"]
            assert row["prompt_tokens"] == len(prompt["tokens"])
            assert len(row["generated_token_ids"]) == row["generated_output_tokens"] == 512
            assert row["decode_token_intervals"] == 511 and not row["output_validation_error"]
            assert math.isfinite(row["decode_sec"]) and row["decode_sec"] > 0
            assert math.isclose(row["tpot_ms"], 1000*row["decode_sec"]/511, rel_tol=1e-10)
            counts = c.trace_counts(traces, rung)
            assert all(row[k] == v for k, v in counts.items())
            text = row["generated_text"]
            repeated = {line: count for line, count in Counter(
                line.strip() for line in text.splitlines() if len(line.strip()) >= 20).items() if count >= 3}
            if repeated or "\ufffd" in text or row["max_repeated_token_run"] >= 16:
                flags.append(dict(sample_id=prompt["id"], repeated_lines=repeated,
                                  replacement_character="\ufffd" in text, max_token_run=row["max_repeated_token_run"]))
            outputs.append(dict(rung=rung, sample_id=prompt["id"], prompt=prompt["text"], output=text))
            rows.append(row)
        computed = c.summarize(rows)
        for k in ("tpot_ms", "decode_seconds", "drafted", "accepted", "rounds"):
            assert math.isclose(computed[k], saved[k], rel_tol=1e-10), (rung, k)
        summaries.append(dict(**computed, rung=rung, label=c.LABELS[i].replace("\n", " "),
            slots=saved["memory"]["active_expert_slots"],
            routed_gpu_weight_bytes=saved["memory"]["routed_gpu_weight_bytes"],
            cuda_max_allocated=saved["memory"]["cuda_max_allocated"],
            prefetch_submits=saved["prefetch"].get("prefetch_submit_count", 0), warning_requests=len(flags)))
        quality.append(dict(rung=rung, flags=flags))
        hashes.update({str(f.relative_to(output)): c.sha(f) for f in folder.glob("*.json")})
    assert all(p == initials[1] for p in initials[2:6]), "uniform initial placement differs"
    assert initials[6] == initials[7], "profiled initial placement differs"
    for layer in initials[1]:
        left, right = initials[1][layer]["experts"], initials[6][layer]["experts"]
        assert left[:min(len(left), len(right))] == right[:min(len(left), len(right))]
    assert len({s["routed_gpu_weight_bytes"] for s in summaries[1:]}) == 1
    for i, s in enumerate(summaries):
        s["speedup_vs_A0"] = summaries[0]["tpot_ms"]/s["tpot_ms"]
        s["previous_speedup"] = summaries[i-1]["tpot_ms"]/s["tpot_ms"] if i else None
    return plan, summaries, quality, outputs, hashes


def write_report(output):
    c.verify_frozen(c.read(output / "plan.json"))
    plan, summaries, quality, outputs, hashes = audit(output)
    c.save(output / "summary.json", summaries)
    c.save(output / "quality_flags.json", quality)
    c.save(output / "outputs.json", outputs)
    c.save(output / "audit.json", dict(integrity_passed=True, configurations=8, requests=80,
        audited_at=c.stamp(), token_identity_required=False, quality_judged=False,
        source_frozen=True, raw_hashes=hashes))
    fields = ["rung", "label", "samples", "tpot_ms", "p50_ms", "p90_ms", "previous_speedup",
              "speedup_vs_A0", "mean_k", "mal", "acceptance_rate", "slots", "routed_gpu_weight_bytes",
              "cuda_max_allocated", "prefetch_submits", "warning_requests"]
    with (output / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(summaries)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 4.2))
    bars = ax.bar(range(8), [s["tpot_ms"] for s in summaries],
                  color=["#8c96a0", "#778ca3", "#617b96", "#507baf", "#368eaf", "#30a190", "#69ab78", "#b5ac52"])
    ax.set_xticks(range(8), [f"A{i}\n{label}" for i, label in enumerate(c.LABELS)], fontsize=8)
    ax.set_ylabel("Decode TPOT (ms/token)")
    ax.set_title("DeepSeek-V2-Lite cumulative ablation — 10-request smoke, one run", fontsize=11)
    ax.set_ylim(0, max(s["tpot_ms"] for s in summaries)*1.17)
    for bar, s in zip(bars, summaries):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.5, f"{s['tpot_ms']:.2f}", ha="center", fontsize=9)
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    fig.tight_layout()
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(output / f"ablation.{suffix}", dpi=180)
    plt.close(fig)
    lines = ["# DeepSeek 八档累加消融：MT10 冒烟", "", "8/8 配置、80/80 条计时请求完成，完整性审计通过。",
        "本轮用于检查设计与执行路径；10条、单次、greedy，不构成统计显著性或质量无损结论。", "",
        "| 档位 | TPOT ms/token | 相邻加速 | vs A0 | 平均 K | MAL | 接受率 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    def fmt(value, digits=3):
        return "—" if value is None else f"{value:.{digits}f}"
    for s in summaries:
        rate = "—" if s["acceptance_rate"] is None else f"{s['acceptance_rate']:.2%}"
        lines.append(f"| {s['rung']} | {s['tpot_ms']:.3f} | {fmt(s['previous_speedup'])} | {s['speedup_vs_A0']:.3f} | {fmt(s['mean_k'])} | {fmt(s['mal'])} | {rate} |")
    lines += ["", "![唯一累加图](ablation.png)", "", "## 设计与执行口径", "",
        "A0 零缓存 → A1 均匀静态缓存 → A2 eager draft → A3 Graph → A4 rerouting → A5 updater → A6 分层slots → A7 Dynamic K。",
        "A1–A5 的26个MoE层各42 slots；A6–A7 分层分配，总量仍为1092。A2–A6 固定K4，A7为K3–6。Updater内部机制不单独归因。", "",
        "dense第0层及全部shared experts始终驻留GPU；A0仅将routed experts全部交给CPU。"
        "A4使用DeepSeek原生round-robin，不使用Qwen的entropy-cache-bias，也不混用近期去掉rerouting的三数据集版本。", "",
        "A0/A1 decode、A2 verify 在不capture/replay Graph的情况下调用同一套graph-compatible hybrid算子及KT submit/sync接口。"
        "所有档位关闭未启用profiling时仍执行的unique(expert_ids)诊断；部署默认未改变。Graph差值包含Python执行与replay调度差异，不等同于单个kernel的加速。", "",
        "共同实现修复：初始化后移除默认设备拦截，未启用的算子计时钩子直接返回，"
        "DeepSeek原有MLA融合、6路draft布局与路由GEMM优化在全部档位保持一致。"
        "这些修复应用于所有档位，保留原有专家GEMM算术和KT接口；A1/A2仍不capture/replay Graph。"
        "本轮不复用修复前的计时结果。", "",
        "GPU1 RTX4090 / CPU0–63 / NUMA0 / KT16 / BS1 / context4096 / KV25×256；"
        "旧MT40中的索引0,4,8,12,16,20,24,28,32,36，greedy，seed42+原索引，固定512输出，ignore_eos=True。"
        "各组独立进程，组内缓存连续；TPOT=1000×总decode秒数/总511间隔，不含加载、校准、Graph capture、32-token预热和prefill。", "",
        "静态组逐请求检查缓存未变；updater组采用相同初始化规则，启动校准和预热会按该组配置更新缓存，实际状态均保存。"
        "不把不同启动校准下的微小差异解释为稳定收益；P50/P90仅是请求间分布。", "",
        "## 输出检查", "", "不要求跨配置逐token相同。固定长度、路由/权重检查不等于任务质量；未调用外部judge。",
        "| 档位 | 重复/乱码轻量告警请求数 |", "| --- | ---: |"]
    for s in summaries:
        lines.append(f"| {s['rung']} | {s['warning_requests']} / 10 |")
    lines += ["", "完整输出见 outputs.json；配置差异见 plan.json；逐请求结果、trace、路径证据与权重抽查见 smoke/。"]
    (output / "report.md").write_text("\n".join(lines)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    write_report(parser.parse_args().output)
