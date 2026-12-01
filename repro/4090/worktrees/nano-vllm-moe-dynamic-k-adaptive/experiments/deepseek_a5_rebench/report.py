"""Build partial reports, or strictly audit all 1,930 formal requests."""
from __future__ import annotations

import argparse
import csv

from common import *


def write_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def audit_rows(plan, job, rows, folder, final):
    prompts = selected_prompts(plan, job)
    assert len(rows) == len(prompts) == job["count"]
    for i, (row, prompt) in enumerate(zip(rows, prompts)):
        n = job["output_tokens"]
        assert row["sample_id"] == prompt["id"] and row["prompt_tokens"] == len(prompt["tokens"])
        assert row["generated_output_tokens"] == len(row["generated_token_ids"]) == n
        assert row["decode_token_intervals"] == n - 1 and row["ignore_eos"]
        assert row["temperature"] == row["top_k"] == 0 and row["top_p"] == 1
        assert row["seed"] == 42 + prompt["source_index"] and not row["prompt_truncated"]
        assert not row["output_validation_error"] and row["accepted"] + row["rounds"] == n - 1
        assert math.isclose(row["tpot_ms"], 1000 * row["decode_sec"] / (n - 1), rel_tol=1e-10)
        if final:
            trace = read(folder / f"trace_{i:03d}.json")
            counts = trace_counts(trace, job["k"], n)
            assert all(row[key] == value for key, value in counts.items())


def build(output, final=False):
    plan = load_plan(output)
    accepted = read(output / "accepted.json") if (output / "accepted.json").exists() else {}
    expected_jobs = {j["label"]: j for j in formal_matrix()}
    assert set(accepted) <= set(expected_jobs)
    if final:
        assert set(accepted) == set(expected_jobs), sorted(set(expected_jobs) - set(accepted))
    summaries, flat, quality, rows_by_label = [], [], [], {}
    for label, result in accepted.items():
        folder = Path(result["folder"])
        complete, job = read(folder / "complete.json"), read(folder / "job.json")
        assert complete["ok"] and job["phase"] == "formal" and job["label"] == label
        assert complete["peak_bytes"] <= job["limit_bytes"]
        for key in ("dataset", "count", "output_tokens", "k", "budget", "kv_blocks"):
            assert job[key] == expected_jobs[label][key], (label, key)
        rows = [read(p) for p in sorted(folder.glob("request_*.json"))]
        audit_rows(plan, job, rows, folder, final)
        cfg = read(folder / "resolved_config.json")
        assert cfg["draft_reroute_policy"] == "drop_miss"
        assert cfg["heterogeneous_slot_allocation"] == "profile_weighted"
        assert cfg["spec_enable_prefetch"] and cfg["predictive_segment_direct_active_mode"] == "all"
        assert cfg["num_kvcache_blocks"] == job["kv_blocks"]
        assert cfg["draft_stop_policy"] == ("none" if job["k"] else "tpot")
        assert cfg["max_draft_tokens"] == (job["k"] or 6)
        assert not cfg["engine_profile"] and not cfg["spec_profile"]
        allocation = read(folder / "memory_final.json")
        assert allocation["active_expert_slots"] == job["slots"]
        assert allocation["routed_gpu_weight_bytes"] == job["slots"] * EXPERT_BYTES
        assert allocation["updater_staging_weight_bytes"] == 0
        assert allocation["shared_expert_parameter_bytes"] > 0
        weights = read(folder / "weight_check.json")
        assert weights["all_samples_equal"]
        graphs = read(folder / "warmup_graph_evidence.json")
        assert graphs.get("_replay_draft_graph", 0) > 0
        assert graphs.get("_run_verify_with_kt_hybrid_graph", 0) + graphs.get("_run_verify_with_kt_hybrid_segment_graph", 0) > 0
        summary = dict(label=label, dataset=job["dataset"], budget_gib=job["budget"],
            output_length=job["output_tokens"], fixed_k=job["k"], slots=job["slots"],
            cache_ratio=job["slots"] / 1664, min_layer_slots=min(allocation["slots"].values()),
            max_layer_slots=max(allocation["slots"].values()), peak_gib=complete["peak_bytes"] / GIB,
            kv_blocks=job["kv_blocks"], **summarize(rows))
        summaries.append(summary)
        rows_by_label[label] = rows
        for row in rows:
            flat.append(dict(label=label, dataset=job["dataset"], budget_gib=job["budget"],
                output_length=job["output_tokens"], fixed_k=job["k"], slots=job["slots"],
                **{k: row[k] for k in ("sample_id", "source_index", "prompt_tokens", "seed",
                    "generated_output_tokens", "decode_sec", "decode_token_intervals", "tpot_ms",
                    "rounds", "drafted", "accepted")}))
            quality.append(dict(label=label, sample_id=row["sample_id"], **row["quality"]))
    if final:
        assert set(accepted) == set(expected_jobs), sorted(set(expected_jobs) - set(accepted))
        assert len(flat) == 1930 and len(summaries) == 42
        verify_frozen(plan)
        assert read(output / "end_hash_audit.json")["passed"]
        for b in BUDGETS:
            labels = [f"hbm/B{b}"] + [f"fixed/B{b}/K{k}" for k in KS]
            memory = [read(Path(accepted[label]["folder"]) / "memory_final.json")["slots"] for label in labels]
            assert all(x == memory[0] for x in memory)
        assert len({accepted[f"length/L{n}"]["job"]["slots"] for n in LENGTHS}) == 1
        assert all(accepted[f"three/{d}"]["job"]["slots"] == 1092 for d in ("mmlu_pro", "mt_bench", "humaneval"))
    dynamic, best = [], []
    for b in BUDGETS:
        key = f"hbm/B{b}"
        if key not in rows_by_label:
            continue
        ref = dict(budget_gib=b, slots=accepted[key]["job"]["slots"], **summarize(rows_by_label[key][:40]))
        dynamic.append(ref)
        candidates = [s for s in summaries if s["label"].startswith(f"fixed/B{b}/") and s["slots"] == ref["slots"]]
        if len(candidates) == len(KS):
            winner = min(candidates, key=lambda s: (s["tpot_ms"], s["fixed_k"]))
            best.append(dict(budget_gib=b, slots=ref["slots"], observed_best_k=winner["fixed_k"],
                best_fixed_tpot_ms=winner["tpot_ms"], dynamic_tpot_ms=ref["tpot_ms"],
                dynamic_mean_k=ref["mean_k"], dynamic_over_best_tpot=ref["tpot_ms"] / winner["tpot_ms"]))
    save(output / "summary.json", summaries)
    write_csv(output / "summary.csv", [{k:v for k,v in r.items() if k != "chosen_k"} for r in summaries])
    write_csv(output / "per_request.csv", flat)
    save(output / "quality_flags.json", quality)
    save(output / "dynamic_mt40_reference.json", dynamic)
    save(output / "best_k.json", best)
    all_three = [r for label, rows in rows_by_label.items() if label.startswith("three/") for r in rows]
    if len(all_three) == 314:
        save(output / "three_dataset_aggregate.json", summarize(all_three))
    save(output / "audit.json", dict(complete=final, accepted_groups=len(summaries), requests=len(flat),
        expected_groups=42, expected_requests=1930, quality_judged=False, timestamp=stamp(),
        protocol="A5-no-reroute, greedy, fixed output lengths, native BOS, one repetition"))
    lines = ["# DeepSeek A5-no-reroute 四组重测", "",
        f"状态：{'全部完成并通过最终审计' if final else '进行中，以下仅含完整通过组'}；{len(summaries)}/42组、{len(flat)}/1930条请求。", "",
        "若执行器已退出，实际状态以 status.json 为准；此处是最近一次完整组汇总。", "",
        "完整系统去掉rerouting：严格drop_miss，所有原始top-k均miss时routed贡献为零。保留GPU shared experts、完整verify、分层slots、direct-active updater和Dynamic K。", "",
        "GPU1 / CPU0–63 / NUMA0 / KT16；greedy，seed42+i，ignore_eos=True；固定输出长度。每组独立进程，组内缓存连续。校准和32-token预热不计时。", "",
        "TPOT=1000×Σdecode秒/Σ(输出tokens−1)，排除加载、校准、预热、prefill。单次测量，无重复误差条；P50/P90是请求间分布。", "",
        "HBM与固定K同预算共用分层容量；动态对照仅取HBM前40条。长输出统一8704上下文、34KV blocks，其他25 blocks/4096上下文。", "",
        "|组合|请求数|TPOT ms|P90 ms|平均K|MAL|接受率|slots|峰值GiB|", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in summaries:
        lines.append(f"|{r['label']}|{r['samples']}|{r['tpot_ms']:.3f}|{r['p90_ms']:.3f}|{r['mean_k']:.3f}|{r['mal']:.3f}|{r['acceptance_rate']:.2%}|{r['slots']}|{r['peak_gib']:.3f}|")
    lines += ["", "## 固定K与同预算动态参考", "", "|HBM GiB|观测最优固定K|固定TPOT|动态TPOT|动态平均K|", "|---|---:|---:|---:|---:|"]
    for r in best:
        lines.append(f"|{r['budget_gib']}|{r['observed_best_k']}|{r['best_fixed_tpot_ms']:.3f}|{r['dynamic_tpot_ms']:.3f}|{r['dynamic_mean_k']:.3f}|")
    lines += ["", "![四组TPOT](tpot.png)", "", "## 质量与历史对照限制", "",
        f"轻量质量告警 {sum(q['warning'] for q in quality)}/{len(quality)} 条；非质量评分。逐token一致不是通过条件；输出、首次EOS与后续token计数保留在逐请求文件及quality_flags.json。", "",
        "不与历史有rerouting/不同采样、EOS、上下文或资源绑定的结果混算加速比。NVML每0.5秒采样可能漏掉短暂峰值，另保存PyTorch峰值并预留256MiB。", "",
        "原始输出见accepted.json引用的正式组；失败/中断/被替代的尝试保留，均不纳入汇总。"]
    if "resume_provenance" in plan:
        lines += ["", "## 调度修复与续跑来源", "",
            "容量校准文件筛选错误修复后续跑，原始 plan.json 和已完成结果保留。plan.resume.json 仅修订调度层源码哈希；推理代码、输入、配置与统计口径不变。修订前后源码、补丁及断点记录见 recovery/capacity_filter_v1。"]
    (output / "REPORT.md").write_text("\n".join(lines) + "\n")
    if summaries:
        plot(output, summaries, dynamic)


def plot(output, rows, dynamic):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    three = [r for r in rows if r["label"].startswith("three/")]
    axes[0, 0].bar([r["dataset"] for r in three], [r["tpot_ms"] for r in three])
    axes[0, 0].set_title("Three datasets (512 outputs)")
    for ax, prefix, xkey, title in ((axes[0, 1], "hbm/", "budget_gib", "HBM budget, MT80"),
                                   (axes[1, 0], "length/", "output_length", "LongBench-Write, four prompts")):
        selected = sorted([r for r in rows if r["label"].startswith(prefix)], key=lambda r: r[xkey])
        ax.plot([r[xkey] for r in selected], [r["tpot_ms"] for r in selected], "o-")
        ax.set_title(title)
        ax.set_xlabel("GPU budget (GiB)" if prefix == "hbm/" else "Output tokens")
    ax = axes[1, 1]
    for b in BUDGETS:
        selected = sorted([r for r in rows if r["label"].startswith(f"fixed/B{b}/")], key=lambda r: r["fixed_k"])
        if selected:
            line, = ax.plot([r["fixed_k"] for r in selected], [r["tpot_ms"] for r in selected], "o-", label=f"{b} GiB")
            ref = next((r for r in dynamic if r["budget_gib"] == b and r["slots"] == selected[0]["slots"]), None)
            if ref:
                ax.scatter([ref["mean_k"]], [ref["tpot_ms"]], marker="*", s=150, color=line.get_color())
    ax.set_title("Fixed K, MT40; stars: Dynamic K=3–6")
    ax.set_xlabel("Draft K")
    if ax.lines:
        ax.legend()
    for ax in axes.flat:
        ax.set_ylabel("TPOT (ms/token)")
        ax.grid(alpha=0.2)
    fig.suptitle("DeepSeek-V2-Lite: A5 without rerouting")
    fig.tight_layout()
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(output / f"tpot.{suffix}", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--final", action="store_true")
    args = parser.parse_args()
    build(args.output.resolve(), args.final)
