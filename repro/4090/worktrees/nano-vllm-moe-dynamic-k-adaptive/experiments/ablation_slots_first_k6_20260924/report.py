"""Audit variable-length results and render a single two-model cumulative figure."""
import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.ablation_slots_first_k6_20260924 import protocol as p
from experiments.ablation_slots_first_k6_20260924.run import assert_effective_config


def audit(output):
    plan = json.loads((output / "plan.json").read_text())
    c, _ = p.build(plan["model_key"], plan["phase"])
    assert plan["samples"] == c.SAMPLES and plan["ignore_eos"] is c.IGNORE_EOS
    assert plan["fixed_k"] == 6 and plan["features"] == p.FEATURES
    assert plan["dynamic_k_range"] == [c.DYNAMIC_MIN, c.DYNAMIC_MAX]
    assert plan["source_indices"] == list(c.INDICES) and len(plan["prompts"]) == c.SAMPLES
    assert [x["source_index"] for x in plan["prompts"]] == list(c.INDICES)
    assert len({x["id"] for x in plan["prompts"]}) == c.SAMPLES
    if c.PHASE == "mt80":
        assert len(Counter(x["category"] for x in plan["prompts"])) == 8
        assert set(Counter(x["category"] for x in plan["prompts"]).values()) == {10}
    summaries, quality, outputs, initials, memories, hashes = [], [], [], [], [], {}
    for i, rung in enumerate(c.RUNGS):
        f = c.FEATURES[rung]
        folder = output / "runs" / rung
        state, saved = c.read(folder / "status.json"), c.read(folder / "summary.json")
        assert state["state"] == "complete" and state["completed"] == c.SAMPLES
        assert saved["complete"] and saved["samples"] == c.SAMPLES
        cfg = c.read(folder / "resolved_config.json")
        # The plotting environment deliberately does not load model classes.
        # Check frozen overrides directly; full Config resolution happened in
        # the inference environment before freezing and is regression-tested.
        assert all(plan["configs"][rung][key] == value for key, value in c.overrides(rung).items())
        assert_effective_config(cfg, plan["configs"][rung])
        assert cfg["eos"] == plan["eos_token_id"]
        assert cfg["spec_enable_prefetch"] == f["updater"]
        assert cfg["heterogeneous_slot_allocation"] == ("profile_weighted" if f["profiled"] else "uniform")
        memory = saved["memory"]
        assert memory["slots"] == plan["slots"][rung] == c.expected_slots(rung)
        assert memory["active_expert_slots"] == sum(c.expected_slots(rung).values())
        if not f["cache"]:
            assert memory["routed_gpu_weight_bytes"] == 0 and saved["weight_check"]["no_routed_gpu_weights"]
        else:
            assert saved["weight_check"]["all_samples_equal"]
        if c.MODEL_KEY == "deepseek":
            assert memory["shared_expert_parameter_bytes"] > 0
            assert set(memory["slots"]) == {str(n) for n in range(1, 27)}
        memories.append(memory)
        c.assert_paths(saved["paths"], rung, decode_intervals=saved["decode_token_intervals"])
        c.assert_paths(c.read(folder / "warmup_paths.json"), rung)
        if not f["graph"]:
            check = c.read(folder / "operator_check.json")
            assert check["passed"] and check["no_capture_or_replay"]
            assert [x["tokens"] for x in check["checks"]] == [1, 7]
        initial = c.read(folder / "initial_slots.json")
        initials.append(initial)
        if not f["updater"]:
            assert initial == c.read(folder / "measured_start_slots.json")
            assert not saved["prefetch"]
        else:
            assert saved["prefetch"].get("prefetch_submit_count", 0) > 0
        assert len(list(folder.glob("request_*.json"))) == len(list(folder.glob("trace_*.json"))) == c.SAMPLES
        raw_hashes = {f.name: c.sha(f) for pattern in ("request_*.json", "trace_*.json") for f in folder.glob(pattern)}
        assert raw_hashes == saved["raw_request_hashes"]
        rows, flags = [], []
        for n, prompt in enumerate(plan["prompts"]):
            row = c.read(folder / f"request_{n:03d}.json")
            traces = c.read(folder / f"trace_{n:03d}.json")
            assert row["sample_id"] == prompt["id"] and row["source_index"] == prompt["source_index"]
            assert row["category"] == prompt["category"] and row["prompt_tokens"] == len(prompt["tokens"])
            p.validate_result(row, ignore_eos=c.IGNORE_EOS, eos=plan["eos_token_id"])
            assert all(row[k] == v for k, v in p.trace_counts(traces, rung, row, c).items())
            text = row["generated_text"]
            repeated = {line: count for line, count in Counter(
                line.strip() for line in text.splitlines() if len(line.strip()) >= 20).items() if count >= 3}
            if repeated or "\ufffd" in text or row["max_repeated_token_run"] >= 16 or not row["tpot_defined"]:
                flags.append(dict(sample_id=prompt["id"], repeated_lines=repeated,
                    replacement_character="\ufffd" in text, max_token_run=row["max_repeated_token_run"],
                    prefill_eos=not row["tpot_defined"]))
            outputs.append(dict(rung=rung, sample_id=prompt["id"], prompt=prompt["text"], output=text,
                                output_tokens=row["generated_output_tokens"], stopped_by=row["stopped_by"]))
            rows.append(row)
        computed = p.summarize(rows)
        for key, value in computed.items():
            actual = saved[key]
            assert math.isclose(value, actual, rel_tol=1e-10) if isinstance(value, float) else value == actual, (rung, key)
        summaries.append(dict(**computed, rung=rung, label=c.LABELS[i].replace("\n", " "),
            model=c.MODEL_KEY, phase=c.PHASE, ignore_eos=c.IGNORE_EOS, fixed_k=6,
            slots=memory["active_expert_slots"], routed_gpu_weight_bytes=memory["routed_gpu_weight_bytes"],
            cuda_max_allocated=memory["cuda_max_allocated"], warning_requests=len(flags),
            prefetch_submits=saved["prefetch"].get("prefetch_submit_count", 0)))
        quality.append(dict(rung=rung, flags=flags))
        hashes.update({str(f.relative_to(output)): c.sha(f) for f in folder.glob("*.json")})
    assert all(x == initials[1] for x in initials[2:5]), "uniform initial placement differs"
    assert initials[5] == initials[6] == initials[7], "profiled initial placement differs"
    for layer in initials[1]:
        left, right = initials[1][layer]["experts"], initials[5][layer]["experts"]
        assert left[:min(len(left), len(right))] == right[:min(len(left), len(right))]
    assert len({x["routed_gpu_weight_bytes"] for x in memories[1:]}) == 1
    assert len({x["shared_expert_parameter_bytes"] for x in memories}) == 1
    for i, row in enumerate(summaries):
        row["speedup_vs_A0"] = ratio(summaries[0]["tpot_ms"], row["tpot_ms"])
        row["previous_speedup"] = ratio(summaries[i-1]["tpot_ms"], row["tpot_ms"]) if i else None
    return c, plan, summaries, quality, outputs, hashes


def ratio(left, right):
    return left/right if left is not None and right is not None and right > 0 else None


def fmt(value, digits=3):
    return "N/A" if value is None else f"{value:.{digits}f}"


def write_csv(path, rows):
    fields = ["model", "phase", "ignore_eos", "fixed_k", "rung", "label", "samples", "tpot_ms",
              "p50_ms", "p90_ms", "previous_speedup", "speedup_vs_A0", "mean_k", "mal", "acceptance_rate",
              "verified_acceptance_rate", "output_tokens", "output_tokens_mean", "output_tokens_min",
              "output_tokens_max", "eos_stops", "max_output_stops", "valid_tpot_requests", "zero_decode_requests",
              "slots", "routed_gpu_weight_bytes", "cuda_max_allocated", "prefetch_submits", "warning_requests"]
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_report(output):
    c, plan, rows, quality, outputs, hashes = audit(output)
    c.verify_frozen(plan)
    c.save(output / "summary.json", rows)
    c.save(output / "quality_flags.json", quality)
    c.save(output / "outputs.json", outputs)
    c.save(output / "audit.json", dict(integrity_passed=True, configurations=8, requests=8*c.SAMPLES,
        audited_at=c.stamp(), token_identity_required=False, quality_judged=False, source_frozen=True,
        fixed_k=6, phase=c.PHASE, ignore_eos=c.IGNORE_EOS, plan_sha256=c.sha(output / "plan.json"), raw_hashes=hashes))
    write_csv(output / "summary.csv", rows)
    lines = [f"# {c.MODEL.name} — slots-first K6 / {c.PHASE}", "",
        f"8/8 档、{8*c.SAMPLES}/{8*c.SAMPLES} 请求完成，运行与完整性审计通过。", "",
        "| 档位 | TPOT ms/token | 相邻加速 | vs A0 | 平均K | 有效接受率 | 平均输出 | EOS停止 | 达到512 | 告警 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in rows:
        rate = "—" if row["acceptance_rate"] is None else f"{row['acceptance_rate']:.2%}"
        lines.append(f"| {row['rung']} | {fmt(row['tpot_ms'])} | {fmt(row['previous_speedup'])} | "
            f"{fmt(row['speedup_vs_A0'])} | {fmt(row['mean_k'])} | {rate} | {row['output_tokens_mean']:.1f} | "
            f"{row['eos_stops']} | {row['max_output_stops']} | {row['warning_requests']}/{c.SAMPLES} |")
    lines += ["", "## 口径", "",
        "A0 零缓存 → A1 均匀静态缓存 → A2 eager draft → A3 CUDA Graph → A4 rerouting → "
        "A5 静态分层 slots → A6 updater → A7 Dynamic K。",
        f"A2–A6 固定K6；A7为{c.DYNAMIC_MIN}–{c.DYNAMIC_MAX}。A1–A4 每个MoE层42 slots；"
        f"A5–A7 按既有profile分配，总量仍为{sum(c.expected_slots(c.RUNGS[5]).values())}。", "",
        "GPU1 / CPU0–63 / NUMA0 / KT16 / BS1 / context4096 / KV25×256；greedy，seed42+原索引。"
        "DeepSeek dense第0层/shared experts始终驻留GPU。各档独立进程，档内缓存连续；启动校准和预热可更新在线档缓存。",
        ("冒烟沿用旧10条，ignore_eos=True，固定512输出。" if c.IGNORE_EOS else
         "正式MT80使用全部80题首轮、8类各10题，ignore_eos=False，遇EOS结束，最多512输出；不是官方两轮质量评分。"),
        "TPOT=1000×总decode秒数/Σ(实际输出tokens−1)，包含实际生成的终止EOS；不含加载、校准、Graph capture、"
        "prefill及32-token固定长度预热。仅首token即EOS的请求TPOT为N/A，保留请求但排除请求级分位数。",
        "已修复speculative接受前缀内EOS的提交边界；本轮已计算的draft/verify时间仍完整计入decode。"
        "有效接受率=实际提交的draft tokens/实际drafted tokens；原始verify接受率另存verified_acceptance_rate。", "",
        "## 限制", "", "仅单次测量，不将微小差异解释为统计显著收益。正式可变长度结果不与固定512冒烟直接归因比较。"
        "不要求跨档逐token一致；重复/乱码及首token即EOS告警仅记录，不等同于正式质量评估，也不阻止技术检查通过后的MT80。", "",
        "完整输出见outputs.json，配置及哈希见plan.json，逐请求token/trace/权重与路径证据见runs/。"]
    (output / "report.md").write_text("\n".join(lines)+"\n")


def verified_suite(output):
    result = audit(output)
    c, plan, rows, _, _, hashes = result
    c.verify_frozen(plan)
    recorded = c.read(output / "audit.json")
    assert recorded["raw_hashes"] == hashes and recorded["plan_sha256"] == c.sha(output / "plan.json")
    assert c.read(output / "status.json")["state"] == "complete"
    return result


def write_phase_report(root, phase):
    folder = root / phase
    by_model, all_rows, audits = {}, [], {}
    for model in p.MODELS:
        c, plan, rows, _, _, _ = verified_suite(folder / model)
        by_model[model] = rows
        all_rows.extend(rows)
        audits[model] = dict(plan_sha256=c.sha(folder / model / "plan.json"),
                            audit_sha256=c.sha(folder / model / "audit.json"))
    write_csv(folder / "summary.csv", all_rows)
    c.save(folder / "summary.json", all_rows)
    c.save(folder / "audit.json", dict(integrity_passed=True, configurations=16,
                                      requests=16*c.SAMPLES, phase=phase, suites=audits))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    for ax, model in zip(axes, p.MODELS):
        rows = by_model[model]
        values = [s["tpot_ms"] if s["tpot_ms"] is not None else float("nan") for s in rows]
        bars = ax.bar(range(8), values,
            color=["#8c96a0", "#778ca3", "#617b96", "#507baf", "#368eaf", "#69ab78", "#30a190", "#b5ac52"])
        ax.set_xticks(range(8), [f"A{i}\n{x}" for i, x in enumerate(p.LABELS)], fontsize=7)
        ax.set_title(("DeepSeek-V2-Lite" if model == "deepseek" else "Qwen3-30B-A3B")+f" — {phase}")
        ax.set_ylabel("Decode TPOT (ms/token)")
        ax.set_ylim(0, max([x for x in values if math.isfinite(x)] or [1])*1.17)
        for bar, row in zip(bars, rows):
            ax.text(bar.get_x()+bar.get_width()/2, (row["tpot_ms"] or 0)+0.3, fmt(row["tpot_ms"], 2), ha="center", fontsize=8)
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
    fig.suptitle("Cumulative ablation: fixed K=6 in A2–A6; native Dynamic K in A7", fontsize=11)
    fig.tight_layout()
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(folder / f"ablation.{suffix}", dpi=180)
    plt.close(fig)
    lines = [f"# 双模型 slots-first K6 — {phase}", "", "单位：TPOT ms/token，越低越好。", "",
        "| 档位 | DeepSeek | Qwen |", "| --- | ---: | ---: |"]
    for i, rung in enumerate(p.RUNGS):
        lines.append(f"| {rung} | {fmt(by_model['deepseek'][i]['tpot_ms'])} | {fmt(by_model['qwen'][i]['tpot_ms'])} |")
    lines += ["", "![双模型累加消融](ablation.png)", "",
        "A5为静态分层slots，A6才加入updater。A7保留各模型原生Dynamic K。",
        "冒烟为10条固定512；正式为80条首轮、允许EOS提前停止，两阶段不混合计时或直接归因比较。", "",
        "[DeepSeek详细报告](deepseek/report.md) · [Qwen详细报告](qwen/report.md) · [完整CSV](summary.csv)"]
    (folder / "report.md").write_text("\n".join(lines)+"\n")


def write_batch_report(root):
    for phase in p.PHASES:
        write_phase_report(root, phase)
    c, _ = p.build("deepseek", "smoke")
    all_rows = [row for phase in p.PHASES for row in c.read(root / phase / "summary.json")]
    assert len(all_rows) == 32 and sum(x["samples"] for x in all_rows) == 1440
    write_csv(root / "summary.csv", all_rows)
    c.save(root / "audit.json", dict(integrity_passed=True, suites=4, configurations=32, requests=1440,
        smoke_requests=160, formal_requests=1280, quality_judged=False,
        phases={phase: c.sha(root / phase / "audit.json") for phase in p.PHASES}))
    (root / "report.md").write_text("# Slots-first K6 消融完成\n\n160条冒烟、1280条正式请求完成，完整性审计通过。\n\n"
        "正式MT80允许EOS提前停止，不能与固定512冒烟直接比较。\n\n"
        "[正式双模型结果与单图](mt80/report.md) · [冒烟结果](smoke/report.md) · [全部CSV](summary.csv)\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--batch", action="store_true")
    parser.add_argument("--phase", choices=p.PHASES)
    args = parser.parse_args()
    if args.batch:
        write_batch_report(args.output)
    elif args.phase:
        write_phase_report(args.output, args.phase)
    else:
        write_report(args.output)
