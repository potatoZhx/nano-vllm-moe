"""Audit and report saved measurements; never import the engine or launch a GPU run.

Use a Python environment with matplotlib and tokenizers. Raw measurements and the original
runner/summary/error files are left unchanged.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys


HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text())


def save(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def equal_number(actual, expected, description):
    require(math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-10), description)


def prefix_length(left, right):
    return next((i for i, (a, b) in enumerate(zip(left, right)) if a != b),
                min(len(left), len(right)))


def audit(output):
    plan = read(output / "plan.json")
    summaries = read(output / "summary.json")
    rungs = plan["rungs"]
    require(len(rungs) == len(summaries) == 6, "Expected six stages")
    require([s["rung"] for s in summaries] == rungs, "Summary order mismatch")
    require(hashlib.sha256((HERE / "run.py").read_bytes()).hexdigest()
            == plan["runner_sha256"], "Original measurement runner was changed")
    all_rows, stages, input_hashes = {}, {}, {}
    for index, (rung, summary) in enumerate(zip(rungs, summaries)):
        folder = output / rung
        state = read(folder / "status.json")
        require(state["state"] == "complete" and state["completed"] == plan["samples"],
                f"{rung}: worker not complete")
        expected_requests = [f"request_{i:03d}.json" for i in range(plan["samples"])]
        expected_traces = [f"trace_{i:03d}.json" for i in range(plan["samples"])]
        require(sorted(p.name for p in folder.glob("request_*.json")) == expected_requests,
                f"{rung}: request files missing/extra")
        require(sorted(p.name for p in folder.glob("trace_*.json")) == expected_traces,
                f"{rung}: trace files missing/extra")
        rows = [read(folder / name) for name in expected_requests]
        cfg = read(folder / "resolved_config.json")
        require(cfg["num_kvcache_blocks"] == plan["kv_blocks"], f"{rung}: KV capacity")
        require(cfg["cpu_expert_execution_enabled"], f"{rung}: CPU expert execution")
        require(cfg["spec_verify_miss_policy"] == "cpu", f"{rung}: verify misses")
        require(cfg["spec_enable_prefetch"] == (index >= 4), f"{rung}: updater")
        require(cfg["inference_mode"] == ("heter" if index < 2 else "spec"),
                f"{rung}: inference mode")
        require(cfg["enforce_eager"] == (index == 0), f"{rung}: eager mode")
        if index >= 2:
            require(cfg["draft_cuda_graph_enabled"] and cfg["verify_cuda_graph"],
                    f"{rung}: speculative graph configuration")
            require(cfg["draft_reroute_policy"] == ("drop_miss" if index == 2 else "entropy_cache_bias"),
                    f"{rung}: draft routing policy")
        require(cfg["max_draft_tokens"] == (9 if index == 5 else plan["fixed_k"]),
                f"{rung}: max K")
        require(cfg["draft_stop_policy"] == ("tpot" if index == 5 else "none"),
                f"{rung}: stop policy")
        slots = sum(v["count"] for v in read(folder / "resident_slots.json").values())
        require(slots == 2016, f"{rung}: resident expert capacity")
        evidence = read(folder / "warmup_graph_evidence.json")
        require(evidence == summary["graph_evidence"], f"{rung}: graph evidence summary")
        if index == 0:
            require(not sum(evidence.values()), "A0 unexpectedly used graphs")
        elif index == 1:
            require(evidence.get("_replay_standard_graph", 0) > 0,
                    "A1 did not exercise standard graph")
        else:
            require(evidence.get("_replay_draft_graph", 0) > 0
                    and evidence.get("_run_verify_with_kt_hybrid_segment_graph", 0)
                    + evidence.get("_run_verify_with_kt_hybrid_graph", 0) > 0,
                    f"{rung}: speculative graphs not exercised")
        hist = Counter()
        for i, (row, prompt) in enumerate(zip(rows, plan["prompts"])):
            desc = f"{rung} request {i}"
            require(row["sample_id"] == prompt["id"] and row["sample_index"] == i,
                    f"{desc}: prompt order mismatch")
            require(row["prompt_tokens"] == len(prompt["tokens"]), f"{desc}: prompt length")
            require(row["generated_output_tokens"] == len(row["generated_token_ids"])
                    == plan["output_tokens"], f"{desc}: output length")
            require(row["output_validation_error"] == "" and row["output_fixed_length_ok"],
                    f"{desc}: output validation")
            require(row["decode_token_intervals"] == plan["output_tokens"] - 1,
                    f"{desc}: decode intervals")
            equal_number(row["tpot_ms"], 1000 * row["decode_sec"] / row["decode_token_intervals"],
                         f"{desc}: TPOT")
            traces = read(folder / expected_traces[i])
            require(len(traces) == row["rounds"], f"{desc}: trace count")
            ks, accepted = Counter(), 0
            for step in traces:
                require(len(step["sequences"]) == 1, f"{desc}: batch size")
                seq = step["sequences"][0]
                k, a = seq["drafted_tokens"], seq["accepted_draft_tokens"]
                require(0 <= a <= k <= cfg["max_draft_tokens"], f"{desc}: draft bounds")
                if index < 5:
                    require(k == min(plan["fixed_k"], max(0, seq["remaining_before"] - 1)),
                            f"{desc}: fixed K")
                ks[str(k)] += 1
                accepted += a
            require(dict(ks) == row["chosen_k"], f"{desc}: K histogram")
            require(accepted == row["accepted"] and sum(int(k) * n for k, n in ks.items())
                    == row["drafted"], f"{desc}: acceptance counts")
            if index >= 2:
                require(accepted + len(traces) + 1 == plan["output_tokens"],
                        f"{desc}: accepted + bonus + first token")
            else:
                require(not traces, f"{desc}: non-speculative traces")
            hist.update(ks)
        for field in ("drafted", "accepted", "rounds"):
            require(summary[field] == sum(r[field] for r in rows), f"{rung}: {field} total")
        require(summary["chosen_k"] == dict(hist), f"{rung}: aggregate K histogram")
        require(summary["output_tokens"] == sum(r["generated_output_tokens"] for r in rows),
                f"{rung}: output token total")
        seconds = sum(r["decode_sec"] for r in rows)
        equal_number(summary["decode_seconds"], seconds, f"{rung}: decode seconds")
        equal_number(summary["tpot_ms"], 1000 * seconds / sum(r["decode_token_intervals"] for r in rows),
                     f"{rung}: aggregate TPOT")
        if index >= 2:
            for field, numerator, denominator in (("mal", "accepted", "rounds"),
                                                   ("mean_k", "drafted", "rounds"),
                                                   ("acceptance_rate", "accepted", "drafted")):
                equal_number(summary[field], summary[numerator] / summary[denominator],
                             f"{rung}: {field}")
        all_rows[rung] = rows
        stages[rung] = dict(completed_at=state["updated_at"], samples=len(rows),
                            output_tokens=summary["output_tokens"], resident_slots=slots,
                            trace_rounds=summary["rounds"], graph_evidence=evidence)
        for path in sorted(folder.glob("*.json")):
            input_hashes[str(path.relative_to(output))] = hashlib.sha256(path.read_bytes()).hexdigest()
    base = all_rows[rungs[0]]
    divergences = []
    for rung, summary in zip(rungs, summaries):
        prefixes = []
        for ref, row in zip(base, all_rows[rung]):
            a, b = ref["generated_token_ids"], row["generated_token_ids"]
            n = prefix_length(a, b)
            prefixes.append(n)
            divergences.append(dict(rung=rung, sample_id=row["sample_id"],
                common_prefix_tokens=n, exact_match=a == b,
                first_differing_index_0based=n if a != b else None,
                reference_token=a[n] if a != b else None,
                observed_token=b[n] if a != b else None))
        matches = sum(n == plan["output_tokens"] for n in prefixes)
        require(matches == summary["exact_output_match_vs_A0"], f"{rung}: exact match count")
        stages[rung].update(exact_match_vs_A0=matches, first_token_mismatches=prefixes.count(0),
                           common_prefix_min=min(prefixes), common_prefix_median=statistics.median(prefixes),
                           common_prefix_max=max(prefixes))
    pairs = {a: {b: sum(x["generated_token_ids"] == y["generated_token_ids"]
                       for x, y in zip(all_rows[a], all_rows[b])) for b in rungs} for a in rungs}
    for path in (output / "plan.json", output / "summary.json", output / "summary.csv"):
        input_hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    source_changes = [p for p, digest in plan["source_hashes"].items()
                      if not Path(p).is_file() or hashlib.sha256(Path(p).read_bytes()).hexdigest() != digest]
    result = dict(audited_at=datetime.now(timezone.utc).isoformat(), execution_complete=True,
                  request_and_trace_checks_passed=True, total_requests=sum(len(v) for v in all_rows.values()),
                  total_output_tokens=sum(s["output_tokens"] for s in summaries),
                  greedy_equivalence_all_stages_passed=all(v["exact_match_vs_A0"] == plan["samples"]
                                                           for v in stages.values()),
                  stages=stages, pairwise_exact_match_counts=pairs,
                  current_source_changes_vs_frozen_plan=source_changes,
                  input_sha256=input_hashes,
                  validation_scope="Saved outputs, length/accounting, config, warmup graph dispatch; not logits or task quality")
    return plan, summaries, result, divergences


def inspect_text(output, plan):
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file("/data1/models/Qwen3-30B-A3B/tokenizer.json")
    stages, decoded, flags = {}, [], []
    for rung in plan["rungs"]:
        metrics = []
        for i, prompt in enumerate(plan["prompts"]):
            row = read(output / rung / f"request_{i:03d}.json")
            text = tokenizer.decode(row["generated_token_ids"], skip_special_tokens=False)
            # A review flag, not a quality score: equations or quoted lists may repeat normally.
            lines = Counter(line.strip() for line in text.splitlines() if len(line.strip()) >= 16)
            repeated = [(line, count) for line, count in lines.items() if count >= 3]
            metrics.append(dict(sample_id=row["sample_id"], replacement_character="\ufffd" in text,
                                max_repeated_token_run=row["max_repeated_token_run"],
                                repeated_long_line=bool(repeated), generated_user_marker="User:" in text,
                                unclosed_think="<think>" in text and "</think>" not in text))
            decoded.append(dict(rung=rung, sample_id=row["sample_id"], prompt=prompt["text"], output=text))
            if repeated:
                flags.append(dict(rung=rung, sample_id=row["sample_id"],
                                  repeated_lines=[dict(text=line, count=n) for line, n in repeated]))
        stages[rung] = dict(samples=len(metrics),
            replacement_character_requests=sum(m["replacement_character"] for m in metrics),
            max_repeated_token_run=max(m["max_repeated_token_run"] for m in metrics),
            repeated_long_line_requests=sum(m["repeated_long_line"] for m in metrics),
            generated_user_marker_requests=sum(m["generated_user_marker"] for m in metrics),
            unclosed_think_requests=sum(m["unclosed_think"] for m in metrics),
            repeated_long_line_sample_ids=[m["sample_id"] for m in metrics if m["repeated_long_line"]])
    return dict(scope="Surface text review only; no independent MT-Bench judge or quality score",
                criterion="Token identity is not required; evaluate output quality separately",
                repeated_line_rule="Identical stripped line of >=16 characters occurring >=3 times",
                quality_verdict="not_established_by_this_fixed_length_timing_run",
                stages=stages, repetition_flags=flags), decoded


def plot(output, summaries):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "svg.fonttype": "none", "pdf.fonttype": 42})
    colors = ["#8B95A3", "#4C78A8", "#E6A04B", "#69A5AA", "#5E9D72", "#26704B"]
    labels = ["A0\nOffload\n(eager)", "A1\n+ CUDA\nGraph", "A2\n+ Cache-only\ndraft",
              "A3\n+ Rerouting", "A4\n+ Updater", "A5\n+ Dynamic\nK"]
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.5), gridspec_kw={"width_ratios": [1.12, 1]})
    for ax, start, title in zip(axes, (0, 1), ("Full cumulative ladder", "Graph-enabled stages (zoom)")):
        values = [s["tpot_ms"] for s in summaries[start:]]
        bars = ax.bar(range(len(values)), values, color=colors[start:], width=0.7, zorder=3)
        ax.bar_label(bars, labels=[f"{x:.2f}" for x in values], padding=5, fontsize=10)
        ax.set_xticks(range(len(values)), labels[start:])
        ax.tick_params(axis="x", length=0, pad=9, labelsize=9)
        ax.set_ylim(0, max(values) * 1.2)
        ax.set_ylabel("Decode TPOT (ms/token; lower is better)")
        ax.set_title(title, pad=14, fontsize=12)
        ax.grid(axis="y", alpha=0.18, zorder=0)
        ax.axhline(summaries[1]["tpot_ms"], linestyle="--", linewidth=1, color=colors[1], alpha=0.65)
    fig.suptitle("Qwen3-30B-A3B | MT-Bench first 40 prompts | single run per stage", y=0.98, fontsize=14)
    fig.text(0.5, 0.035, "BS=1; greedy; 512 output tokens; excludes prefill and warmup. No repeat-run error bars.\n"
             "Token identity is not required. Light text review only; no formal quality score.",
             ha="center", va="bottom", fontsize=10, color="#674837")
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.27, top=0.83, wspace=0.27)
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(output / f"ablation.{suffix}", dpi=200)
    plt.close(fig)


def markdown(plan, summaries, checked, quality):
    lines = ["# Qwen MT-Bench 40 累加消融实验结果", "",
        "## 完成状态与适用范围", "",
        f"六档各 40 条，共 {checked['total_requests']} 次请求、{checked['total_output_tokens']:,} 个输出 token，全部完成。"
        f"最后一档完成于 {checked['stages'][plan['rungs'][-1]]['completed_at']}（UTC）。",
        "原调度器在全部测量后因缺少 matplotlib 而绘图失败；本报告使用已有 ktransformers 环境补做 CPU 后处理，"
        "未重新运行模型，未改变原始测量、summary 或实验代码。原 suite_error.json 和 runner.log 保留。", "",
        "按用户确认的标准，**不要求 speculative 与 Offload 逐 token 相同，以输出质量为准**。"
        "因此 token 一致率仅作为参考，不判实验失败，也不否决已测得的性能数据。"
        "本次附带轻量文本检查；它不等同于 MT-Bench 质量评分，具体观察和限制见下文。", "",
        "## 主结果", "",
        "TPOT 越低越好；相邻变化 = (本档 / 上档 − 1) × 100%，负数表示延迟降低。加速比均按 TPOT 比值计算。", "",
        "| 档位（累加） | TPOT ms/token | P50 | P90 | 相邻 TPOT 变化 | 相对 A0 加速 | 相对 A1 加速 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for i, s in enumerate(summaries):
        delta = "—" if i == 0 else f"{100 * (s['tpot_ms'] / summaries[i-1]['tpot_ms'] - 1):+.2f}%"
        lines.append(f"| A{i} {s['label']} | {s['tpot_ms']:.2f} | {s['p50_ms']:.2f} | {s['p90_ms']:.2f} | "
                     f"{delta} | {s['speedup_vs_A0']:.2f}× | {s['speedup_vs_A1']:.2f}× |")
    lines += ["", "![累加消融 TPOT](ablation.png)", "", "## 结果解读", "",
        "- CUDA Graph：A0 → A1，TPOT 123.83 → 39.80 ms，降低 67.86%，加速 3.11×。"
        "该对照下 40/40 条输出完全一致，直接展示 graph support 的价值。",
        "- Cache-only draft：A1 → A2，TPOT 反而增加 12.60%。固定 K4、无 updater 的草稿收益不足以抵消额外开销；"
        "不能写成每一步都带来加速。",
        "- Rerouting：A2 → A3，TPOT 降低 8.59%，接受率 39.24% → 51.41%；A2/A3 的输出 40/40 一致。"
        "但 A3 仍比 A1 慢 2.93%。",
        "- Updater：A3 → A4，TPOT 降低 44.44%，接受率升至 87.41%，是后续累加步骤中最大的性能收益。"
        "本档包含当前 direct-active updater 全套机制和成本校准，并非只隔离一个传输开关。",
        "- Dynamic K：A4 → A5，TPOT 22.76 → 21.71 ms，降低 4.60%（加速 1.048×）；"
        "平均 K 3.98 → 2.66，接受率 87.41% → 92.16%。MAL 下降不表示整体变慢，较短草稿同时改变起草量和验证轮数。",
        "- 完整方案 A5 相对 eager Offload 为 5.70×，相对已支持 CUDA Graph 的 Offload 为 1.83×。"
        "后者更适合展示 graph 之外的增量收益；由于输出轨迹不同，A3→A4→A5 的时间差还可能受到生成内容变化影响。", "",
        "## 草稿统计", "",
        "MAL = accepted draft tokens / verify rounds，不含每轮的额外 target token。"
        "接受率 = accepted / drafted。均包含尾部截短轮次，K0 仅为尾部处理，不表示 Dynamic K 的正常下限为 0。", "",
        "| 档位 | 平均 K | MAL | 接受率 | 起草 token 总数 | 接受 token 总数 | 验证轮数 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for i, s in enumerate(summaries[2:], 2):
        lines.append(f"| A{i} | {s['mean_k']:.3f} | {s['mal']:.3f} | {s['acceptance_rate']:.2%} | "
                     f"{s['drafted']:,} | {s['accepted']:,} | {s['rounds']:,} |")
    hist = summaries[-1]["chosen_k"]
    lines += ["", "A5 实际 K 分布（K: 轮数）：`" + ", ".join(f"{k}: {hist[k]}" for k in sorted(hist, key=int)) + "`。", "",
        "## 输出一致性审计", "",
        "| 档位 | 与 A0 完整一致 | 共同前缀 token 最小 / 中位 / 最大 | 首 token 不同的请求数 |",
        "| --- | ---: | ---: | ---: |"]
    for i, rung in enumerate(plan["rungs"]):
        s = checked["stages"][rung]
        lines.append(f"| A{i} | {s['exact_match_vs_A0']}/40 | {s['common_prefix_min']} / "
                     f"{s['common_prefix_median']:g} / {s['common_prefix_max']} | {s['first_token_mismatches']} |")
    lines += ["", "A2 与 A3 完整序列一致为 40/40，A4 与 A5 为 0/40。以上差异不作为质量不合格的证据。"
        "逐请求首次分歧索引（0-based）和 token ID 见 output_divergence.csv，保留用于未来复查。", "",
        "本次核对了所有 240 份 request、240 份 trace：样本顺序、512-token 长度、TPOT 分母、"
        "每轮接受数边界、固定 K 尾部截断、accepted + rounds + first_token = 512、汇总统计、配置、"
        "2,016 专家槽位和 warmup graph 调用证据。所有这些运行完整性检查通过。未执行 logits 对齐或 MT-Bench 质量评分。", "",
        "## 输出质量轻量检查", "",
        "已解码全部 240 份输出，并查看 A5 的 40 条首尾文本及部分跨档对照。整体可读，内容通常围绕输入问题展开，"
        "未见 Unicode 替换乱码或长单 token 连续输出。但不能直接写成“质量已验证正常”：有回答截断、"
        "生成额外 User: 回合以及多 token/整行重复。", "",
        "| 档位 | 含替换乱码 | 最大同 token 连续数 | 长行重复告警请求数 | 含生成的 User: | 含未闭合 think 标签 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for i, rung in enumerate(plan["rungs"]):
        q = quality["stages"][rung]
        lines.append(f"| A{i} | {q['replacement_character_requests']} | {q['max_repeated_token_run']} | "
                     f"{q['repeated_long_line_requests']} | {q['generated_user_marker_requests']} | {q['unclosed_think_requests']} |")
    lines += ["", "长行重复告警定义：去除首尾空白后，长度至少 16 个字符的同一行出现至少 3 次；"
        "只是人工复查线索，不是自动判错。think 统计也不能代替完整回答率，因为部分样本没有规范的起始标签。", "",
        "具体例子：A5 的 sample 95 先给出英文翻译，随后将用户原句重复约 25 次；sample 112 得出正确的 $12,000，"
        "随后重复答案行 10 次。A4 也出现相似现象。A0/A1 虽没有命中相同的长行告警规则，仍有 4 条生成了额外 User: 回合。"
        "细节见 quality_review.json；全部文本在 decoded_outputs.jsonl，可按 sample_id 跨档核对。", "",
        "这次是固定 512 token、ignore_eos=True 的吞吐测试，并沿用纯文本 `User: … Assistant:` formatter，"
        "不是完整回答质量评测。强制续写和 prompt 格式都可能影响回答结尾，不能仅据这些告警断言是 speculative 导致，"
        "也不能未经验证认定所有异常都由 ignore_eos 解释。若论文需要“质量正常/不下降”的结论，建议另用正确 chat template、"
        "正常 EOS 停止和足够输出预算做小规模质量对照；不需要追求逐 token 一致，也不必因此重跑这套性能实验。", "",
        "## 实验口径与可复现性", "",
        f"- 模型：`/data1/models/Qwen3-30B-A3B`；Qwen auto 配置；测量时 commit `{plan['git_commit']}`，"
        "工作区已有改动由 plan.json 和 source_diff.patch 记录，不应只凭 commit 复现。",
        "- 数据：MT-Bench 文件顺序前 40 条，仅使用现有 benchmark 的 first-turn formatter，不是全量、多轮或质量评测。",
        "- 每档独立进程、串行执行一次；BS1、temperature=0、ignore_eos=True、每条 512 输出 token，seed=42+i。",
        "- 物理 GPU2（RTX 4090）、CPU affinity 64–96、KT 16 threads；各档相同 CPU miss backend，显式启用 CPU experts。",
        "- 活跃专家槽位 2,016，profile-weighted 分配、平均每层 42；KV 统一 25×256 token blocks，上下文上限 4,096。",
        "- A0 eager、A1 standard graph；A2–A5 draft/verify graphs。A2 drop_miss、A3 起 entropy_cache_bias；"
        "A4 起当前 direct-active updater；A2–A4 固定 K4，A5 当前 model_free_boundary K1–9。",
        "- TPOT = 1000 × Σdecode_sec / Σ(output_tokens−1)，每档分母 40×511=20,440；排除模型加载、校准、graph capture、"
        "warmup 和 prefill。各档先独立 warmup，档内不重建模型，缓存历史按实际实现保留。",
        "- P50/P90 为 40 条请求间分布，不是多次运行误差或置信区间。单次结果不能证明统计显著性，固定 K4 也未做最佳 K 搜索。",
        "- 各增量是依赖前序组件的条件收益，不能当作互相独立、可相加的贡献；保留当前 Dynamic-K 实现及已记录的 "
        "reroute_gap_work 信号限制，未额外修复或单独消融该信号。", "",
        "## 文件", "",
        "- [原始汇总 CSV](summary.csv)、[JSON](summary.json)：实验当时写出的数据，本次未改写。",
        "- [PNG](ablation.png)、[PDF](ablation.pdf)、[SVG](ablation.svg)：同一数据的图表。",
        "- [审计 JSON](audit.json)：完整性检查、成对输出一致数及输入文件 SHA256。",
        "- [逐请求输出分歧 CSV](output_divergence.csv)：各档相对 A0 的共同前缀及首个分歧 token。",
        "- [文本检查 JSON](quality_review.json)、[全部解码输出 JSONL](decoded_outputs.jsonl)：重复信号和可人工复查文本。",
        "- [后处理恢复记录](postprocess_recovery.json)：仅补报告/图表，保留原错误和原总状态；"
        "status.json 的 complete 表示测量与后处理完成；质量评估范围另有标注，逐 token 一致性不是通过条件。", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    plan, summaries, checked, divergences = audit(output)
    quality, decoded = inspect_text(output, plan)
    checked["token_equivalence_required"] = False
    checked["user_acceptance_criterion"] = "Output quality, not exact token identity"
    plot(output, summaries)
    save(output / "audit.json", checked)
    save(output / "quality_review.json", quality)
    with (output / "decoded_outputs.jsonl").open("w") as handle:
        for row in decoded:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (output / "output_divergence.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(divergences[0]))
        writer.writeheader()
        writer.writerows(divergences)
    (output / "report.md").write_text(markdown(plan, summaries, checked, quality))
    recovery_path = output / "postprocess_recovery.json"
    if not recovery_path.exists():
        save(recovery_path, dict(at=checked["audited_at"], previous_suite_status=read(output / "status.json"),
             original_error=read(output / "suite_error.json") if (output / "suite_error.json").exists() else None,
             python=sys.executable, gpu_rerun=False, raw_measurements_modified=False,
             action="Audited completed measurements and regenerated plots/report using an existing matplotlib environment"))
    save(output / "status.json", dict(state="complete", updated_at=checked["audited_at"], cases=6,
         measurements_completed_at=checked["stages"][plan["rungs"][-1]]["completed_at"],
         samples_per_case=plan["samples"], total_requests=checked["total_requests"], postprocessing="complete",
         validation="run_integrity_passed; token_identity_not_required; text_quality_light_review_only",
         report="report.md", historical_error_preserved="suite_error.json"))
    print(json.dumps(dict(report=str(output / "report.md"), requests=checked["total_requests"],
                         run_integrity="passed", token_identity="not_required", quality="light_review_only"), ensure_ascii=False))


if __name__ == "__main__":
    main()
