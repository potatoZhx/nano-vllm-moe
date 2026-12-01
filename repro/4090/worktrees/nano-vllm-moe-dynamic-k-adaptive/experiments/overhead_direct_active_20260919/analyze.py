"""Audit raw online timers and generate a compact paper table and paragraph."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[2]
SUPPORT = ["round_setup", "step_prepare", "signal_processing", "cost_feedback", "request_state"]
TIMERS = ["decision", *SUPPORT, "acceptance_readback"]
COUNTERS = {
    "draft_submit": "draft_segment_indexed_prefetch_visible_overhead_ms",
    "verify_submit": "verify_segment_prefetch_visible_overhead_ms",
    "drain_sync": "direct_active_prefetch_sync_wait_ms",
}
LABELS = {
    "decision": "K prediction / decision",
    "support": "Other host control",
    "acceptance_readback": "Signal readback",
    "controller": "Host controller subtotal",
    "draft_submit": "Draft prefetch submit",
    "verify_submit": "Verify prefetch submit",
    "drain_sync": "Host drain sync",
}
ZH = {
    "decision": "K 预测与停止判断", "support": "准备、信号处理与反馈",
    "acceptance_readback": "接受率信号回读", "controller": "主机控制器小计",
    "draft_submit": "Draft 侧预取提交", "verify_submit": "Verify 侧预取提交",
    "drain_sync": "显式主机 drain 同步",
}


def read(path):
    return json.loads(path.read_text())


def percentile(values, fraction):
    values = sorted(values)
    if not values:
        return None
    pos = (len(values) - 1) * fraction
    i = int(pos)
    return values[i] + (values[min(i + 1, len(values) - 1)] - values[i]) * (pos - i)


def main(output):
    plan = read(output / "plan.json")
    assert read(output / "status.json")["state"] == "complete"
    cases = {}
    sources = [output / "plan.json", output / "status.json", Path(__file__)]
    for case in plan["sequence"]:
        folder = output / case
        summary = read(folder / "summary.json")
        config = read(folder / "resolved_config.json")
        assert summary["source_hashes_match_at_end"]
        assert config["predictive_segment_direct_active_mode"] == "all"
        assert config["prefetch_staging_slots_per_layer"] == 0
        assert config["heterogeneous_slots_per_layer"] == 42
        assert not config["engine_profile"] and not config["engine_profile_cuda_sync"]
        requests = []
        for i, prompt in enumerate(plan["prompts"]):
            path = folder / f"request_{i:03d}.json"
            trace_path = folder / f"trace_{i:03d}.json"
            r, traces = read(path), read(trace_path)
            sources.extend([path, trace_path])
            assert r["sample_id"] == prompt["id"]
            assert r["generated_output_tokens"] == plan["output_tokens"]
            assert r["decode_token_intervals"] == plan["output_tokens"] - 1
            assert r["rounds"] == len(traces)
            assert r["accepted"] + r["rounds"] + 1 == plan["output_tokens"]
            assert r["drafted"] == sum(int(t["sequences"][0]["drafted_tokens"]) for t in traces)
            if summary["timed"]:
                for name in TIMERS:
                    expected = r["drafted"] if name in ["decision", "step_prepare", "signal_processing", "acceptance_readback"] else r["rounds"]
                    assert len(r["timer_samples_ns"][name]) == expected, (case, i, name)
                    assert all(ns >= 0 for ns in r["timer_samples_ns"][name])
                # All seven controller regions are disjoint and run during
                # decode, so their sum must fit inside the measured decode.
                assert sum(sum(r["timer_samples_ns"][name]) for name in TIMERS) / 1e9 < r["decode_sec"]
            else:
                assert not r["timer_samples_ns"]
            requests.append(r)
        sources.extend(folder / name for name in ["summary.json", "resolved_config.json", "instrumentation.json", "calibration.json", "timer_floor.json"])
        assert read(folder / "instrumentation.json")["ast_roundtrip_equal"]
        total_ms = sum(r["decode_sec"] for r in requests) * 1000
        tokens = sum(r["decode_token_intervals"] for r in requests)
        timed_totals = {name: sum(sum(r["timer_samples_ns"].get(name, [])) for r in requests) / 1e6 for name in TIMERS} if summary["timed"] else {}
        cases[case] = dict(timed=summary["timed"], requests=requests, total_ms=total_ms,
            tokens=tokens, rounds=sum(r["rounds"] for r in requests),
            tpot_ms=total_ms / tokens,
            measured_host_controller_ms=sum(timed_totals.values()) if timed_totals else None,
            timer_totals_ms=timed_totals,
            calibration_seconds=read(folder / "calibration.json")["wall_seconds"],
            timer_floor=read(folder / "timer_floor.json"))
    measured = [r for c in cases.values() if c["timed"] for r in c["requests"]]
    total_ms = sum(r["decode_sec"] for r in measured) * 1000
    tokens = sum(r["decode_token_intervals"] for r in measured)
    rounds = sum(r["rounds"] for r in measured)
    detailed = {}
    for name in TIMERS:
        values = [ns / 1000 for r in measured for ns in r["timer_samples_ns"][name]]
        detailed[name] = dict(count=len(values), total_ms=sum(values) / 1000,
            mean_us=statistics.mean(values), p50_us=percentile(values, .5), p95_us=percentile(values, .95),
            p99_us=percentile(values, .99), max_us=max(values))
    totals = {name: detailed[name]["total_ms"] for name in ["decision", "acceptance_readback"]}
    totals["support"] = sum(detailed[name]["total_ms"] for name in SUPPORT)
    totals["controller"] = totals["decision"] + totals["support"] + totals["acceptance_readback"]
    for name, counter in COUNTERS.items():
        values = [r["prefetch_after"][counter] - r["prefetch_before"][counter] for r in measured]
        assert min(values) >= 0, counter
        totals[name] = sum(values)
    rows = [dict(component=name, label=LABELS[name], total_ms=totals[name],
        ms_per_round=totals[name] / rounds, us_per_token=totals[name] * 1000 / tokens,
        decode_pct=totals[name] / total_ms * 100) for name in LABELS]
    rowmap = {r["component"]: r for r in rows}
    with (output / "overhead_table.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    control = [c for c in cases.values() if not c["timed"]]
    timed = [c for c in cases.values() if c["timed"]]
    control_tpot = sum(c["total_ms"] for c in control) / sum(c["tokens"] for c in control)
    timed_tpot = total_ms / tokens
    perturbation = (timed_tpot / control_tpot - 1) * 100
    # These comparisons describe timing-sensitive live runs. An output or K
    # difference is recorded, not attributed solely to instrumentation.
    comparisons = []
    for first, second in [("0_control", "1_timed"), ("2_timed", "3_control"), ("1_timed", "2_timed")]:
        pairs = list(zip(cases[first]["requests"], cases[second]["requests"]))
        comparisons.append(dict(first=first, second=second,
            identical_output_requests=sum(a["generated_token_ids"] == b["generated_token_ids"] for a,b in pairs),
            identical_k_histogram_requests=sum(a["chosen_k"] == b["chosen_k"] for a,b in pairs),
            requests=len(pairs)))
    report = dict(protocol=plan["protocol"], measured_requests=len(measured), rounds=rounds,
        decode_token_intervals=tokens, decode_ms=total_ms, detailed_timers=detailed, table=rows,
        per_run={name: {k:v for k,v in c.items() if k != "requests"} for name,c in cases.items()},
        control_tpot_ms=control_tpot, timed_tpot_ms=timed_tpot, timed_vs_control_pct=perturbation,
        output_comparisons=comparisons,
        semantics=dict(timers="Host wall time; no inserted CUDA sync; mean ratios are ratios of totals",
            controller="Sum of disjoint measured host controller regions and acceptance readback; includes existing policy diagnostics",
            excluded="GPU estimator computation inside draft graphs; token/KV bookkeeping; metadata worker; cache publication outside the named spans",
            prefetch="Submit function host wall time can overlap GPU execution; rows are not additive end-to-end overhead",
            drain="Host ready_event.synchronize only; excludes device-side target-stream event wait duration",
            denominator="Same measured runs: output_tokens minus first token per request; model init, calibration, warmup and prefill excluded from decode",
            counter_scope="Per-request before/after deltas, so warmup excluded; drain counter may include request-boundary/prefill drain",
            perturbation="ABBA is a small sensitivity check, not a causal timer-overhead estimate or statistical significance test"))
    assert max(c["timer_floor"]["recorded_median_ns"] for c in timed) < detailed["decision"]["p50_us"] * 1000
    (output / "analysis.json").write_text(json.dumps(report, indent=2) + "\n")
    manifest = {str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    (output / "analysis_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    controller = rowmap["controller"]
    decision = rowmap["decision"]
    prefetch_pct = rowmap["draft_submit"]["decode_pct"] + rowmap["verify_submit"]["decode_pct"]
    paragraph = (
        "We measure host-side control overhead on Qwen3-30B-A3B using an RTX 4090 "
        f"and eight MT-Bench prompts with 512-token outputs, repeated in two instrumented runs. "
        f"K prediction and stop decisions take {detailed['decision']['mean_us']:.1f} "
        f"$\\mu$s per draft-token evaluation on average (P95: {detailed['decision']['p95_us']:.1f} $\\mu$s). "
        f"Including host-side preparation, signal processing, feedback and signal readback, "
        f"the measured host controller costs {controller['us_per_token']:.1f} $\\mu$s/token "
        f"({controller['decode_pct']:.2f}\\% of decode wall time). "
        f"Draft and verify prefetch submission take {rowmap['draft_submit']['ms_per_round']:.2f} "
        f"and {rowmap['verify_submit']['ms_per_round']:.2f} ms per speculative round, respectively. "
        "Submission can overlap GPU execution; these host timings are not additive end-to-end overheads."
    )
    (output / "paper_paragraph.tex").write_text(paragraph + "\n")
    tex_rows = []
    for r in rows:
        if r["component"] in ["controller", "draft_submit"]:
            tex_rows.append(r"\midrule")
        tex_rows.append(f"{r['label']} & {r['ms_per_round']:.3f} & {r['us_per_token']:.1f} & {r['decode_pct']:.2f} " + r"\\")
    caption = (
        f"Host overhead of direct-active Qwen on RTX 4090 (BS=1; eight MT-Bench prompts "
        f"$\\times$ two measured runs; 512 output tokens/request; {rounds:,} rounds). "
        "Time/token uses the TPOT denominator. Subtotal includes the first three rows. "
        "Other host control covers setup, signal processing and cost feedback. "
        "GPU signal computation is excluded. Host submission may overlap GPU execution; "
        "rows must not be summed into end-to-end overhead. Host drain sync excludes device-side waits."
    )
    tex = "\n".join([
        "% Requires \\usepackage{booktabs}. Single-column table; no table* or resizebox.",
        r"\begin{table}[t]", r"\centering", r"\footnotesize",
        r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{@{}lrrr@{}}", r"\toprule",
        r"Component & ms/round & $\mu$s/token & Decode (\%) \\", r"\midrule",
        *tex_rows, r"\bottomrule", r"\end{tabular}",
        "\\caption{" + caption + "}", r"\label{tab:host-overhead}", r"\end{table}", "",
    ])
    (output / "overhead_table.tex").write_text(tex)
    md = ["# direct-active 主机决策计时与论文表格", "",
        f"完成四个独立进程的 ABBA：每次 {plan['samples']} 个 MT-Bench 请求、512 输出 tokens。两次计时共 {len(measured)} 请求、{rounds:,} 轮、{tokens:,} 个 decode token 间隔。",
        "", "| 开销项 | ms/轮 | μs/token | 相对 decode |", "|---|---:|---:|---:|"]
    for r in rows:
        md.append(f"| {ZH[r['component']]} | {r['ms_per_round']:.3f} | {r['us_per_token']:.1f} | {r['decode_pct']:.2f}% |")
    md += ["", f"K 决策每次平均 {detailed['decision']['mean_us']:.2f} μs，P50 {detailed['decision']['p50_us']:.2f} μs，P95 {detailed['decision']['p95_us']:.2f} μs；共 {detailed['decision']['count']:,} 次。",
        "", "## 计时语义", "",
        "- 生产文件未修改；仅实验进程内替换方法。五段互不嵌套计时，外加请求状态准备与接受率回读；不引入 CUDA 同步。",
        "- 主机控制器小计包括 K 决策、辅助处理和接受率回读，不含 draft graph 内 GPU 信号计算、一般 token/KV 管理、元数据后台处理及其他缓存 publication。不能称为整个算法总开销。",
        "- 每个请求使用前后计数差分，排除 warmup；主机 drain 可能包含请求边界/prefill drain。分母与 TPOT 一致，排除首 token。",
        f"- Draft+verify 主机提交计时相对 decode 为 {prefetch_pct:.2f}%；它可与 GPU 执行重叠，不能解释成端到端损失，也不与后台 busy time 相加。",
        "- 显式 drain 同步不包含 GPU target-stream wait_event 的实际等待时间。没有以小的主机同步时间声称所有传输都隐藏。",
        "", "## 插桩敏感性与复现", "",
        f"两次未插桩对照 TPOT 加权均值 {control_tpot:.4f} ms；两次计时 {timed_tpot:.4f} ms，变化 {perturbation:+.2f}%。",
        "这是小样本 ABBA 敏感性检查；缓存、校准和在线策略轨迹可能变化，差值不是纯计时代价，也不是显著性结论。",
        "", "| 进程 | TPOT ms | 轮数 | 校准 s | 空计时中位 ns |", "|---|---:|---:|---:|---:|"]
    for name,c in cases.items():
        md.append(f"| {name} | {c['tpot_ms']:.4f} | {c['rounds']} | {c['calibration_seconds']:.3f} | {c['timer_floor']['recorded_median_ns']:.0f} |")
    md += ["", "空计时开销未从数据中扣除。原始纳秒样本、配置、插桩源码、源文件哈希与逐请求 trace 均保留。28 项相关 CPU 回归和 AST 去插桩等价检查通过；计数与 draft token/round 对账由 runner 和分析器各核对一次。",
        "", "## 可直接用于论文的段落", "", paragraph.replace("$\\mu$s", "μs").replace("\\%", "%"),
        "", "## 交付文件", "", "- `overhead_table.tex`：booktabs 单栏小表。", "- `overhead_table.csv`：未舍入数值。", "- `overhead_table.pdf` / `.png`：单栏尺寸预览。", "- `paper_paragraph.tex`：实验末段。", "- `analysis.json`：详细统计、口径和对照信息。", "- `analysis_manifest.json`：分析输入哈希。", ""]
    (output / "report.md").write_text("\n".join(md))
    render_preview(output, rows)
    print(json.dumps(dict(controller=controller, decision=detailed["decision"], timed_vs_control_pct=perturbation), indent=2))


def render_preview(output, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(3.5, 2.65))
    ax.set_axis_off()
    ax.set_position([.02, .24, .96, .70])
    body = [[r["label"], f"{r['ms_per_round']:.3f}", f"{r['us_per_token']:.1f}", f"{r['decode_pct']:.2f}"] for r in rows]
    table = ax.table(cellText=body, colLabels=["Component", "ms/round", "μs/token", "Decode %"],
                     colWidths=[.47, .175, .18, .175], bbox=[0, 0, 1, 1], cellLoc="right")
    table.auto_set_font_size(False)
    table.set_fontsize(7)
    for (r,c), cell in table.get_celld().items():
        cell.set_edgecolor("white")
        cell.set_linewidth(.5)
        cell.PAD = .03
        if c == 0:
            cell.get_text().set_ha("left")
        if r == 0:
            cell.set_facecolor("#edf0f4")
            cell.get_text().set_weight("bold")
        elif r == 4:
            cell.set_facecolor("#e9f2ec")
            cell.get_text().set_weight("bold")
    fig.text(.02, .965, "Direct-active host overhead · Qwen3-30B-A3B", ha="left", va="top", fontsize=8, weight="bold")
    fig.text(.025, .205,
        "RTX 4090 · BS1 · 8 prompts × 2 timed runs · 512 tokens\n"
        "Subtotal: first three rows; GPU signal computation excluded.\n"
        "Submission can overlap GPU work; rows are not additive.\n"
        "Host drain sync excludes device-side waits.",
        ha="left", va="top", fontsize=6.5, linespacing=1.4)
    for suffix in ["pdf", "png"]:
        fig.savefig(output / f"overhead_table.{suffix}", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args().output.resolve())
