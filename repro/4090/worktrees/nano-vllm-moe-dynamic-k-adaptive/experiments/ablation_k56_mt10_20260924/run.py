"""Run one model/K suite using the unchanged, audited serial supervisor."""
import argparse
from pathlib import Path
import subprocess
import sys
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.ablation_k56_mt10_20260924 import protocol as p


def make_runner(model_key, fixed_k):
    c, runtime = p.build(model_key, fixed_k)
    shared = p.load_module(f"{model_key}_k{fixed_k}_supervisor",
                           p.base_directory("qwen") / "run.py")
    shared.c, shared.runtime = c, runtime
    original_prepare = shared.prepare

    def prepare(output):
        existing = (output / "plan.json").exists()
        plan = original_prepare(output)
        if existing:
            assert plan["model_key"] == model_key and plan["fixed_k"] == fixed_k
        else:
            plan.update(model_key=model_key, fixed_k=fixed_k,
                        fixed_k_rungs=list(c.RUNGS[2:7]),
                        dynamic_k_range=[c.DYNAMIC_MIN, c.DYNAMIC_MAX],
                        a7_policy="native Dynamic K unchanged; independently rerun in each suite",
                        baseline_policy="A0/A1 rerun; no timing results reused")
            c.save(output / "plan.json", plan)
        for i, rung in enumerate(c.RUNGS):
            cfg = plan["configs"][rung]
            assert cfg["max_draft_tokens"] == (4 if i < 2 else fixed_k if i < 7 else c.DYNAMIC_MAX)
            assert fixed_k+1 in cfg["verify_cuda_graph_bucket_steps"]
            assert fixed_k+1 in cfg["kt_capture_bs"]
        return plan

    shared.prepare = prepare
    return shared


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--model", choices=p.MODELS)
    parser.add_argument("--fixed-k", type=int, choices=p.FIXED_KS)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--detach", action="store_true")
    parser.add_argument("--worker", choices=p.RUNGS)
    args = parser.parse_args()
    output = args.output.resolve()
    if (output / "plan.json").exists():
        import json
        plan = json.loads((output / "plan.json").read_text())
        assert args.model in (None, plan["model_key"])
        assert args.fixed_k in (None, plan["fixed_k"])
        args.model, args.fixed_k = plan["model_key"], plan["fixed_k"]
    if args.model is None or args.fixed_k is None:
        parser.error("a new suite requires --model and --fixed-k")
    runner = make_runner(args.model, args.fixed_k)
    c = runner.c
    if args.detach:
        assert not args.worker and not args.prepare_only
        runner.suite(output, prepare_only=True)
        command = [c.PYTHON, "-u", str(p.HERE / "run.py"), "--output", str(output)]
        with (output / "supervisor.log").open("a") as log:
            child = subprocess.Popen(command, cwd=p.ROOT, stdout=log,
                                     stderr=subprocess.STDOUT, start_new_session=True)
        c.save(output / "launch.json", dict(pid=child.pid, argv=command, started_at=c.stamp()))
        print(f"Supervisor {child.pid}; {output}")
        return
    try:
        if args.worker:
            runner.worker(output, args.worker)
        else:
            runner.suite(output, args.prepare_only)
    except BaseException:
        if not args.worker:
            c.progress(output, "failed", error=traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
