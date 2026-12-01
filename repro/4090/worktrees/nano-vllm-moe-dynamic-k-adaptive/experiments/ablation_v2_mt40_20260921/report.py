"""CPU-only audit and report; performance integrity is not a quality score."""
import argparse
from collections import Counter
import csv
import math
from pathlib import Path

from common import *


def audit(output):
    plan = read(output / "plan.json")
    summaries, quality, outputs, hashes = [], [], [], {}
    for model in MODELS:
        group = []
        for i, rung in enumerate(RUNGS):
            folder = output / "formal" / model / rung
            assert read(folder / "status.json")["state"] == "complete", folder
            saved = read(folder / "summary.json")
            cfg = read(folder / "resolved_config.json")
            assert saved["complete"] and cfg["heterogeneous_gpu_cache_enabled"] == (i >= 2)
            assert cfg["heterogeneous_slot_allocation"] == ("profile_weighted" if i >= 4 else "uniform")
            assert cfg["spec_enable_prefetch"] == (i >= 4) and cfg["enforce_eager"] == (i == 0)
            assert cfg["num_kvcache_blocks"] == 25 and cfg["kt_num_threads"] == 16
            assert saved["memory"]["slots"] == plan["slots"][model][rung]
            if i < 2:
                assert saved["memory"]["routed_gpu_weight_bytes"] == saved["memory"]["fallback_staging_bytes"] == 0
                assert saved["weight_check"]["no_routed_gpu_weights"]
            else:
                assert saved["weight_check"]["all_samples_equal"]
            evidence = saved["graph_evidence"]
            if i == 0:
                assert not sum(evidence.values())
            elif i == 1:
                assert evidence["_replay_standard_graph"] > 0
            else:
                assert evidence["_replay_draft_graph"] > 0
                # Counter serialization omits paths with zero calls. Either
                # verify graph family is sufficient, but a real replay is required.
                assert evidence.get("_run_verify_with_kt_hybrid_graph", 0) + evidence.get("_run_verify_with_kt_hybrid_segment_graph", 0) > 0
            assert len(list(folder.glob("request_*.json"))) == len(list(folder.glob("trace_*.json"))) == 40
            rows, flags = [], []
            for index, prompt in enumerate(plan["prompts"][model]):
                row = read(folder / f"request_{index:03d}.json")
                traces = read(folder / f"trace_{index:03d}.json")
                assert row["sample_id"] == prompt["id"] and row["prompt_tokens"] == len(prompt["tokens"])
                assert row["generated_output_tokens"] == len(row["generated_token_ids"]) == 512
                assert row["decode_token_intervals"] == 511 and not row["output_validation_error"]
                assert math.isclose(row["tpot_ms"], 1000 * row["decode_sec"] / 511, rel_tol=1e-10)
                hist, drafted, accepted = Counter(), 0, 0
                for step in traces:
                    assert len(step["sequences"]) == 1
                    seq = step["sequences"][0]
                    k, a = int(seq["drafted_tokens"]), int(seq["accepted_draft_tokens"])
                    assert 0 <= a <= k <= cfg["max_draft_tokens"]
                    if i < 5:
                        assert k == min(4, max(0, int(seq["remaining_before"])-1))
                    hist[str(k)] += 1
                    drafted += k
                    accepted += a
                assert dict(hist) == row["chosen_k"] and drafted == row["drafted"] and accepted == row["accepted"]
                assert len(traces) == row["rounds"]
                assert (accepted + len(traces) + 1 == 512) if i >= 2 else not traces
                text = row["generated_text"]
                lines = Counter(line.strip() for line in text.splitlines() if len(line.strip()) >= 16)
                repeated = {line: count for line, count in lines.items() if count >= 3}
                if repeated or "\ufffd" in text or row["max_repeated_token_run"] >= 16:
                    flags.append(dict(id=prompt["id"], repeated_lines=repeated, replacement_character="\ufffd" in text,
                                      max_repeated_token_run=row["max_repeated_token_run"]))
                outputs.append(dict(model=model, rung=rung, id=prompt["id"], prompt=prompt["text"], output=text))
                rows.append(row)
            computed = legacy.summarize_rows(rows)
            for key in ("tpot_ms", "decode_seconds", "drafted", "accepted", "rounds"):
                assert math.isclose(computed[key], saved[key], rel_tol=1e-10)
            summary = dict(model=model, rung=rung, label=LABELS[i], **computed,
                           active_slots=saved["memory"]["active_expert_slots"],
                           routed_gpu_weight_bytes=saved["memory"]["routed_gpu_weight_bytes"])
            group.append(summary)
            quality.append(dict(model=model, rung=rung, warning_requests=len(flags), flags=flags))
            hashes.update({str(p.relative_to(output)): sha(p) for p in folder.glob("*.json")})
        assert len({s["routed_gpu_weight_bytes"] for s in group[2:]}) == 1
        for index, s in enumerate(group):
            s.update(speedup_vs_A0=group[0]["tpot_ms"] / s["tpot_ms"],
                     speedup_vs_A1=group[1]["tpot_ms"] / s["tpot_ms"],
                     previous_speedup=group[index-1]["tpot_ms"] / s["tpot_ms"] if index else None)
        summaries.extend(group)
    return plan, summaries, quality, outputs, hashes


def write_report(output):
    plan, summaries, quality, outputs, hashes = audit(output)
    save(output / "summary.json", summaries)
    save(output / "quality_flags.json", quality)
    save(output / "outputs.json", outputs)
    save(output / "audit.json", dict(integrity_passed=True, requests=480, audited_at=stamp(),
         token_identity_required=False, quality_judged=False, input_hashes=hashes))
    fields = ["model", "rung", "label", "samples", "tpot_ms", "p50_ms", "p90_ms", "previous_speedup",
              "speedup_vs_A0", "speedup_vs_A1", "mean_k", "mal", "acceptance_rate", "active_slots", "routed_gpu_weight_bytes"]
    with (output / "summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(summaries)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, model in zip(axes, MODELS):
        group = [s for s in summaries if s["model"] == model]
        bars = ax.bar(range(6), [s["tpot_ms"] for s in group], color=["#8B95A3", "#4C78A8", "#E6A04B", "#69A5AA", "#5E9D72", "#26704B"])
        ax.bar_label(bars, fmt="%.2f", padding=4)
        ax.set_xticks(range(6), ["A0\nOffload", "A1\nGraph", "A2\nCache+draft", "A3\nReroute", "A4\nUpdater+slots", "A5\nDynamic K"], fontsize=8)
        ax.set_ylim(0, max(s["tpot_ms"] for s in group)*1.15)
        ax.set_ylabel("Decode TPOT (ms/token)")
        ax.set_title(MODELS[model].name)
    fig.suptitle("V2 cumulative ablation | MT-Bench 40 | one run per stage")
    fig.tight_layout()
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(output / f"ablation.{suffix}", dpi=200)
    plt.close(fig)
    lines = ["# V2 累加消融结果", "", "两模型共 12 档、480 次请求已完成，原始请求和 trace 完整性检查通过。", ""]
    if (output / "interpretation.md").exists():
        lines += ["[结果解读与人工质量抽查](interpretation.md)：包含增量收益、实际slots及首答错误/截断案例；不能仅据运行完整性认定质量无损。", ""]
    lines += [
        "A0/A1 的 routed-expert GPU 权重存储为 0；非 routed 参数留 GPU，DeepSeek 包括 shared experts。"
        "A2/A3 每层42 slots；A4/A5 根据 profile 分层分配，活跃专家槽位总预算不变。", "",
        "| 模型 | 档位 | TPOT ms/token | 相邻加速 | vs A0 | vs A1 | MAL | 接受率 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for s in summaries:
        prev = "—" if s["previous_speedup"] is None else f"{s['previous_speedup']:.3f}×"
        mal = "—" if s["mal"] is None else f"{s['mal']:.3f}"
        rate = "—" if s["acceptance_rate"] is None else f"{s['acceptance_rate']:.2%}"
        lines.append(f"| {s['model']} | {s['label']} | {s['tpot_ms']:.3f} | {prev} | {s['speedup_vs_A0']:.3f}× | {s['speedup_vs_A1']:.3f}× | {mal} | {rate} |")
    lines += ["", "![累加消融](ablation.png)", "", "## 归因与测量口径", "",
        "A1→A2 同时引入 uniform cache 和 cache-only draft；A3→A4 同时引入 updater 和 profile 分层容量，"
        "这两步是联合增益，不能分别归因。CUDA Graph 在 A0→A1 引入。", "",
        "Qwen 活跃预算2016、DeepSeek1092；相同模型 A2–A5 活跃权重字节一致。Updater 的额外存储和运行时预留另见各档 memory_initial/final.json。"
        " Qwen 复用原 profile；DeepSeek 用独立 ShareGPT64条、每条128输出、只记录127个 decode 步生成 profile，排除 MT-Bench 精确重合文本。"
        " 初始专家选择策略保持不变：Qwen 原频率排序、DeepSeek 专家ID排序；只在 A4 改变每层容量。", "",
        "同框架、同硬件：GPU1 RTX4090，NUMA0，CPU0–63，KT16，context4096，KV25×256，BS1；各档独立进程、串行一次。"
        " MT-Bench前40条first-turn，greedy，seed42+i，ignore_eos=True，512输出；DeepSeek保留BOS。"
        " TPOT=1000×Σdecode_sec/Σ(output_tokens−1)，排除加载、校准、graph capture、warmup与prefill。"
        " 固定K4；A5 Qwen K1–9、DeepSeek K3–6，尾部轮次可能截短。所有模型现有kernel优化保持启用。", "",
        "不把旧版 cached Offload 结果混入新版。单次测量没有复测误差条，不能声称统计显著；P50/P90是请求间分布。", "",
        "## 输出质量", "",
        "逐 token 一致不是通过条件。长度/trace/权重完整性不等于质量正常；本报告未调用外部 judge，也未自动判定数学正确性。"
        " 重复行、乱码、连续重复token等轻量告警见 quality_flags.json；全部文本见 outputs.json，需结合首个回答而非强制512token的后续续写人工审查。", "",
        "| 模型 | 档位 | 轻量告警请求数 |", "| --- | --- | ---: |"]
    for q in quality:
        lines.append(f"| {q['model']} | {q['rung']} | {q['warning_requests']} |")
    (output / "report.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    write_report(parser.parse_args().output)
