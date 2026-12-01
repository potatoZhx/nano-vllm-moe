"""CPU-only regression checks for ablation postprocessing (synthetic fixtures)."""
from collections import Counter
import json
from pathlib import Path
import tempfile
import unittest

import report
from run import RUNGS, KERNEL_ENV, save


class ReportTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="deepseek_ablation_report_test_")
        self.output = Path(self.temporary.name)
        save(self.output / "plan.json", dict(samples=2, output_tokens=6, fixed_k=4, kv_blocks=25,
            active_expert_slots=1092, kernel_environment=KERNEL_ENV, git_commit="synthetic-test",
            prompts=[dict(id=str(i), tokens=[100000, 5726], text="Synthetic prompt") for i in range(2)]))
        summaries = []
        for stage, rung in enumerate(RUNGS):
            folder = self.output / rung
            seconds = 0.05 + stage*0.01
            spec = stage >= 2
            evidence = ({} if stage == 0 else {"_replay_standard_graph": 1} if stage == 1 else
                        {"_replay_draft_graph": 1, "_run_verify_with_kt_hybrid_segment_graph": 1})
            summary = dict(rung=rung, complete=True, source_hashes_match=True, samples=2,
                weight_check=dict(all_samples_equal=True, pending_transfers=0, pending_feedback=0),
                tpot_ms=seconds*200, p50_ms=seconds*200, p90_ms=seconds*200,
                drafted=8 if spec else 0, accepted=8 if spec else 0, rounds=2 if spec else 0,
                chosen_k={"4": 2} if spec else {}, mean_k=4 if spec else None,
                mal=4 if spec else None, acceptance_rate=1 if spec else None,
                previous_speedup=(0.05+(stage-1)*0.01)/seconds if stage else None,
                speedup_vs_A0=0.05/seconds, speedup_vs_A1=0.06/seconds)
            summaries.append(summary)
            save(folder / "status.json", dict(state="complete", completed=2, updated_at="synthetic"))
            save(folder / "resolved_config.json", dict(num_kvcache_blocks=25, kt_num_threads=16,
                cpu_expert_execution_enabled=True, spec_enable_prefetch=stage>=4, enforce_eager=stage==0,
                inference_mode="spec" if spec else "heter", draft_stop_policy="tpot" if stage==5 else "none",
                max_draft_tokens=6 if stage==5 else 4, draft_reroute_policy="drop_miss" if stage==2 else "round_robin"))
            save(folder / "resident_slots.json", {"synthetic_total": dict(count=1092)})
            save(folder / "environment.json", dict(variables=KERNEL_ENV))
            save(folder / "warmup_graph_evidence.json", evidence)
            for i in range(2):
                # Deliberately different tokens between stages: not an acceptance criterion.
                save(folder / f"request_{i:03d}.json", dict(sample_id=str(i), sample_index=i, prompt_tokens=2,
                    generated_output_tokens=6, generated_token_ids=[stage]*6, output_validation_error="",
                    output_fixed_length_ok=True, decode_token_intervals=5, decode_sec=seconds,
                    tpot_ms=seconds*200, rounds=1 if spec else 0, drafted=4 if spec else 0,
                    accepted=4 if spec else 0, chosen_k={"4": 1} if spec else {},
                    generated_text="synthetic answer", max_repeated_token_run=6))
                save(folder / f"trace_{i:03d}.json", [dict(sequences=[dict(drafted_tokens=4,
                     accepted_draft_tokens=4, remaining_before=5)])] if spec else [])
        save(self.output / "summary.json", summaries)

    def tearDown(self):
        self.temporary.cleanup()

    def test_audit_plot_and_report(self):
        plan, summaries, audit, quality, decoded = report.audit(self.output)
        self.assertEqual(audit["total_requests"], 12)
        self.assertFalse(audit["token_identity_required"])
        self.assertEqual(audit["pairwise_exact_match_counts_for_reference"][RUNGS[0]][RUNGS[2]], 0)
        self.assertEqual(len(decoded), 12)
        self.assertIn("六档各 2 条", report.report(plan, summaries, audit, quality))
        report.plot(self.output, summaries)
        for suffix in ("png", "pdf", "svg"):
            self.assertGreater((self.output / f"ablation.{suffix}").stat().st_size, 0)

    def test_reject_corrupt_trace(self):
        path = self.output / RUNGS[3] / "trace_000.json"
        value = json.loads(path.read_text())
        value[0]["sequences"][0]["accepted_draft_tokens"] = 5
        save(path, value)
        with self.assertRaisesRegex(ValueError, "acceptance bounds"):
            report.audit(self.output)

    def test_reject_incomplete_worker(self):
        save(self.output / RUNGS[-1] / "status.json", dict(state="running", completed=1))
        with self.assertRaisesRegex(ValueError, "incomplete"):
            report.audit(self.output)


if __name__ == "__main__":
    unittest.main()
