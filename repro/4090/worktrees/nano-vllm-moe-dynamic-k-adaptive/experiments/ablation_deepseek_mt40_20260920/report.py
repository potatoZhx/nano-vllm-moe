"""Audit saved DeepSeek results and produce CPU-only plots/report."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

from run import RUNGS, LABELS, read, save, stamp


def require(ok, message):
    if not ok:
        raise ValueError(message)


def close(a, b, message):
    require(math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-10), message)


def audit(output):
    plan, summaries = read(output / "plan.json"), read(output / "summary.json")
    require([s["rung"] for s in summaries] == list(RUNGS), "Not all six stages completed")
    checks, qualities, decoded, rows_by_rung, digests = {}, {}, [], {}, {}
    for stage, s in enumerate(summaries):
        rung, n = s["rung"], plan["samples"]
        folder = output / rung
        status, cfg = read(folder / "status.json"), read(folder / "resolved_config.json")
        require(status["state"] == "complete" and status["completed"] == n and s["complete"], f"{rung}: incomplete")
        require(s["source_hashes_match"] and s["weight_check"]["all_samples_equal"], f"{rung}: source/weight check")
        require(s["weight_check"]["pending_transfers"] == s["weight_check"]["pending_feedback"] == 0,
                f"{rung}: pending work")
        require(cfg["num_kvcache_blocks"] == plan["kv_blocks"] and cfg["kt_num_threads"] == 16
                and cfg["cpu_expert_execution_enabled"], f"{rung}: fixed resources")
        slots = sum(v["count"] for v in read(folder / "resident_slots.json").values())
        require(slots == plan["active_expert_slots"], f"{rung}: expert slots")
        require(cfg["spec_enable_prefetch"] == (stage >= 4), f"{rung}: updater")
        require(cfg["enforce_eager"] == (stage == 0), f"{rung}: eager")
        require(cfg["inference_mode"] == ("heter" if stage < 2 else "spec"), f"{rung}: mode")
        require(cfg["draft_stop_policy"] == ("tpot" if stage == 5 else "none"), f"{rung}: stop policy")
        require(cfg["max_draft_tokens"] == (6 if stage == 5 else plan["fixed_k"]), f"{rung}: max K")
        require(cfg["draft_reroute_policy"] == ("drop_miss" if stage == 2 else "round_robin"), f"{rung}: reroute")
        environment = read(folder / "environment.json")["variables"]
        require(all(environment.get(k) == v for k, v in plan["kernel_environment"].items()), f"{rung}: kernel flags")
        evidence = read(folder / "warmup_graph_evidence.json")
        if stage == 0:
            require(not sum(evidence.values()), f"{rung}: unwanted graph replay")
        elif stage == 1:
            require(evidence.get("_replay_standard_graph", 0) > 0, f"{rung}: no standard replay")
        else:
            require(evidence.get("_replay_draft_graph", 0) > 0 and
                evidence.get("_run_verify_with_kt_hybrid_segment_graph", 0) +
                evidence.get("_run_verify_with_kt_hybrid_graph", 0) > 0, f"{rung}: no spec graph replay")
        require(len(list(folder.glob("request_*.json"))) == len(list(folder.glob("trace_*.json"))) == n,
                f"{rung}: wrong file count")
        rows, hist, repetition_flags, quality = [], Counter(), [], Counter()
        max_run = 0
        for i, prompt in enumerate(plan["prompts"]):
            row = read(folder / f"request_{i:03d}.json")
            traces = read(folder / f"trace_{i:03d}.json")
            require(row["sample_id"] == prompt["id"] and row["sample_index"] == i, f"{rung}/{i}: wrong sample")
            require(row["prompt_tokens"] == len(prompt["tokens"]), f"{rung}/{i}: prompt length")
            require(row["generated_output_tokens"] == len(row["generated_token_ids"]) == plan["output_tokens"],
                    f"{rung}/{i}: output length")
            require(not row["output_validation_error"] and row["output_fixed_length_ok"], f"{rung}/{i}: validation")
            require(row["decode_token_intervals"] == plan["output_tokens"] - 1, f"{rung}/{i}: intervals")
            close(row["tpot_ms"], 1000 * row["decode_sec"] / row["decode_token_intervals"], f"{rung}/{i}: TPOT")
            require(len(traces) == row["rounds"], f"{rung}/{i}: rounds")
            ks, drafted, accepted = Counter(), 0, 0
            for step in traces:
                require(len(step["sequences"]) == 1, f"{rung}/{i}: batch size")
                seq = step["sequences"][0]
                k, a = seq["drafted_tokens"], seq["accepted_draft_tokens"]
                require(0 <= a <= k <= cfg["max_draft_tokens"], f"{rung}/{i}: acceptance bounds")
                if stage < 5:
                    require(k == min(plan["fixed_k"], max(0, seq["remaining_before"] - 1)), f"{rung}/{i}: fixed K")
                ks[str(k)] += 1
                drafted += k
                accepted += a
            require(dict(ks) == row["chosen_k"] and drafted == row["drafted"] and accepted == row["accepted"],
                    f"{rung}/{i}: draft accounting")
            if stage >= 2:
                require(accepted + len(traces) + 1 == plan["output_tokens"], f"{rung}/{i}: output accounting")
            else:
                require(not traces, f"{rung}/{i}: unexpected spec traces")
            hist.update(ks)
            rows.append(row)
            text = row["generated_text"]
            lines = Counter(line.strip() for line in text.splitlines() if len(line.strip()) >= 16)
            repeats = {line: count for line, count in lines.items() if count >= 3}
            quality["replacement_character_requests"] += "\ufffd" in text
            quality["repeated_long_line_requests"] += bool(repeats)
            quality["generated_user_marker_requests"] += "User:" in text
            max_run = max(max_run, row["max_repeated_token_run"])
            if repeats:
                repetition_flags.append(dict(sample_id=row["sample_id"], lines=repeats))
            decoded.append(dict(rung=rung, sample_id=row["sample_id"], prompt=prompt["text"], output=text))
        for key in ("drafted", "accepted", "rounds"):
            require(s[key] == sum(row[key] for row in rows), f"{rung}: {key}")
        require(s["chosen_k"] == dict(hist), f"{rung}: K histogram")
        close(s["tpot_ms"], 1000*sum(r["decode_sec"] for r in rows)/sum(r["decode_token_intervals"] for r in rows),
              f"{rung}: headline TPOT")
        checks[rung] = dict(requests=n, trace_rounds=s["rounds"], completed_at=status["updated_at"],
                            graph_evidence=evidence, weight_check=s["weight_check"], resident_slots=slots)
        qualities[rung] = dict(quality, max_repeated_token_run=max_run, repetition_flags=repetition_flags)
        rows_by_rung[rung] = rows
        for path in folder.glob("*.json"):
            digests[str(path.relative_to(output))] = hashlib.sha256(path.read_bytes()).hexdigest()
    pairs = {a: {b: sum(x["generated_token_ids"] == y["generated_token_ids"] for x, y in zip(rows_by_rung[a], rows_by_rung[b]))
                 for b in RUNGS} for a in RUNGS}
    checks = dict(audited_at=stamp(), total_requests=sum(len(v) for v in rows_by_rung.values()),
                  integrity_passed=True, token_identity_required=False, stages=checks,
                  pairwise_exact_match_counts_for_reference=pairs, input_sha256=digests)
    return plan, summaries, checks, qualities, decoded


def plot(output, summaries):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "svg.fonttype": "none"})
    colors = ["#8B95A3", "#4C78A8", "#E6A04B", "#69A5AA", "#5E9D72", "#26704B"]
    labels = ["A0\nOffload\n(eager)", "A1\n+ CUDA\nGraph", "A2\n+ Cache-only\ndraft",
              "A3\n+ Rerouting", "A4\n+ Updater", "A5\n+ Dynamic\nK"]
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.5), gridspec_kw={"width_ratios": [1.12, 1]})
    for ax, first, title in zip(axes, (0, 1), ("Full cumulative ladder", "Graph-enabled stages (zoom)")):
        values = [s["tpot_ms"] for s in summaries[first:]]
        bars = ax.bar(range(len(values)), values, color=colors[first:], width=0.7, zorder=3)
        ax.bar_label(bars, labels=[f"{v:.2f}" for v in values], padding=5)
        ax.set_xticks(range(len(values)), labels[first:])
        ax.tick_params(axis="x", length=0, pad=9, labelsize=9)
        ax.set_ylim(0, max(values)*1.2)
        ax.set_ylabel("Decode TPOT (ms/token; lower is better)")
        ax.set_title(title, pad=14)
        ax.grid(axis="y", alpha=0.18, zorder=0)
        ax.axhline(summaries[1]["tpot_ms"], color=colors[1], linestyle="--", linewidth=1, alpha=0.65)
    fig.suptitle("DeepSeek-V2-Lite | MT-Bench first 40 prompts | single run per stage", y=0.98, fontsize=14)
    fig.text(0.5, 0.035, "BS=1; greedy; 512 output tokens; native BOS; excludes prefill and warmup.\n"
             "Latest kernels enabled in every stage. Fixed K=4; Dynamic K=3-6. No repeat-run error bars.", ha="center", va="bottom")
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.27, top=0.83, wspace=0.27)
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(output / f"ablation.{suffix}", dpi=200)
    plt.close(fig)


def report(plan, summaries, checks, quality):
    lines = ["# DeepSeek-V2-Lite 最新适配：MT-Bench 40 累加消融", "",
        f"六档各 {plan['samples']} 条、各一次，合计 {checks['total_requests']} 次请求已完成；"
        f"最后一档结束于 {checks['stages'][RUNGS[-1]]['completed_at']}（UTC）。所有请求长度、trace 计数、graph 路径和驻留权重抽检通过。", "",
        "## 主结果", "", "TPOT 越低越好。相邻变化为本档相对上一档的 TPOT 百分比变化，负数表示延迟降低。", "",
        "| 累加配置 | TPOT ms/token | P50 | P90 | 相邻变化 | 相对 A0 加速 | 相对 A1 加速 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for i, s in enumerate(summaries):
        delta = "—" if i == 0 else f"{100*(s['tpot_ms']/summaries[i-1]['tpot_ms']-1):+.2f}%"
        lines.append(f"| A{i} {LABELS[i]} | {s['tpot_ms']:.3f} | {s['p50_ms']:.3f} | {s['p90_ms']:.3f} | "
                     f"{delta} | {s['speedup_vs_A0']:.3f}× | {s['speedup_vs_A1']:.3f}× |")
    lines += ["", "![DeepSeek 累加消融](ablation.png)", "", "## 增量结果", ""]
    for i in range(1, 6):
        s, before = summaries[i], summaries[i-1]
        delta = 100*(s["tpot_ms"]/before["tpot_ms"]-1)
        direction = "降低" if delta < 0 else "增加"
        lines.append(f"- A{i-1} → A{i}（{LABELS[i]}）：{before['tpot_ms']:.3f} → {s['tpot_ms']:.3f} ms，"
                     f"TPOT {direction} {abs(delta):.2f}%，相邻加速比 {s['previous_speedup']:.3f}×。")
    lines += [f"- 完整方案相对 eager Offload 为 {summaries[-1]['speedup_vs_A0']:.3f}×，"
              f"相对支持 CUDA Graph 的 Offload 为 {summaries[-1]['speedup_vs_A1']:.3f}×。", "",
        "## 草稿与接受统计", "",
        "| 档位 | 平均 K | MAL | 接受率 | Draft tokens | Accepted tokens | Verify rounds |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for i, s in enumerate(summaries[2:], 2):
        lines.append(f"| A{i} | {s['mean_k']:.3f} | {s['mal']:.3f} | {s['acceptance_rate']:.2%} | "
                     f"{s['drafted']:,} | {s['accepted']:,} | {s['rounds']:,} |")
    lines += ["", "MAL = accepted draft tokens / verify rounds（不含每轮额外的 target token）；"
        "接受率 = accepted / drafted。尾部截短轮次包括在内，末尾 K0/1/2 不表示 Dynamic K 正常范围小于 3。", "",
        "A5 实际 K 分布：`" + ", ".join(f"{k}: {n}" for k,n in sorted(summaries[-1]["chosen_k"].items(), key=lambda x:int(x[0]))) + "`。", "",
        "## 实验口径与边界", "",
        f"- 生产代码 commit `{plan['git_commit']}`，完整代码、配置、tokenizer 和数据哈希见 plan.json；"
        "运行前后哈希一致，measured_source.tar.gz 保存测量源码快照。",
        "- 所有档均使用最新三个 DeepSeek kernel：fused QKV、route plan、route GEMM；"
        "本轮不单独测各 kernel 的贡献。A0 的 eager 表示不使用 CUDA Graph，不代表关闭这些算子优化。",
        "- A2 使用 drop_miss cache-only draft，A3 改为当前 round_robin rerouting；A4 开启整套 direct-active updater "
        "及其成本校准；A5 开启当前 online_guarded/model_free_boundary Dynamic K=3–6。固定 K 对照为 K4，未搜索最优固定 K。",
        "- GPU1 RTX 4090、NUMA0 内存、CPU affinity 0–63、KT16 threads；26×42=1,092 活跃专家槽位；KV 统一25×256 blocks，context4096。",
        "- MT-Bench 文件顺序前40条，first-turn 原 formatter；batch1、temperature0、seed42+i、固定512输出token，ignore_eos=True。",
        "- DeepSeek 按 encode_prompt_for_model 补 BOS。9月19日 aligned 脚本使用外部 tokenizer token IDs，"
        "没有同样的显式 BOS 恢复，因此其 14.092 ms 不能直接作为本轮同输入对照；未将历史结果混入这六档。",
        "- TPOT = 1000×Σdecode_sec / Σ(output_tokens−1)，每档分母40×511；排除加载、校准、graph capture、独立warmup和prefill。",
        "- 各档独立进程，同卡串行一次；档内按输入顺序保留实际缓存历史。P50/P90 是请求间分布，不是复测误差或置信区间。",
        "- 各增量是依赖前序组件的条件收益，不是互相独立、可相加的贡献；单次结果不证明统计显著性。", "",
        "## 输出质量与完整性", "",
        "按用户标准，逐 token 一致不是通过条件。所有输出文本已保存；以下仅是轻量文本信号，不是 MT-Bench judge 分数。", "",
        "| 档位 | 替换乱码请求数 | 最大同token连续数 | 长行重复告警请求数 | 生成 User: 回合的请求数 |",
        "| --- | ---: | ---: | ---: | ---: |"]
    for i, rung in enumerate(RUNGS):
        q = quality[rung]
        lines.append(f"| A{i} | {q['replacement_character_requests']} | {q['max_repeated_token_run']} | "
                     f"{q['repeated_long_line_requests']} | {q['generated_user_marker_requests']} |")
    lines += ["", "长行告警：去首尾空白后至少16字符的同一行出现至少3次，只作人工复查线索。"
        "固定长度且忽略EOS可能造成回答结束后续写、重复或截断，因此不能据此单独认定质量退化，也不等于已证明质量不下降。", "",
        "逐请求输出长度、draft/acceptance/round计数、固定K尾部处理、汇总TPOT和配置均已审计。每档结束后检查所有驻留专家的"
        "gate/up/down固定位置权重，检查pending transfer和feedback清零；这些是执行完整性检查，不代替回答质量评分。", "",
        "## 文件", "",
        "- [原始汇总 CSV](summary.csv)、[JSON](summary.json)",
        "- [PNG](ablation.png)、[PDF](ablation.pdf)、[SVG](ablation.svg)",
        "- [审计](audit.json)、[文本信号](quality_review.json)、[全部解码文本](decoded_outputs.jsonl)",
        "- plan.json、measured_source.tar.gz、runner.log，以及各档 request/trace/config/weight_check 文件。", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plan, summaries, checked, quality, decoded = audit(args.output)
    plot(args.output, summaries)
    save(args.output / "audit.json", checked)
    save(args.output / "quality_review.json", dict(scope="surface review, not a quality score", stages=quality))
    with (args.output / "decoded_outputs.jsonl").open("w") as handle:
        for row in decoded:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    (args.output / "report.md").write_text(report(plan, summaries, checked, quality))
    print(json.dumps(dict(report=str(args.output / "report.md"), requests=checked["total_requests"], integrity="passed")))


if __name__ == "__main__":
    main()
