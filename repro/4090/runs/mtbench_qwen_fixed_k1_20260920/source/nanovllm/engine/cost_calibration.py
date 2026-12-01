"""Untimed engine startup calibration on the actual captured execution paths."""
import random
from time import perf_counter

import torch

from nanovllm.sampling_params import SamplingParams


class CostCalibrationMixin:
    def _calibrate_runtime_costs(self):
        engine, config = self.spec_engine, self.config
        if config.inference_mode != "spec":
            raise ValueError("automatic cost calibration requires speculative execution")
        started = perf_counter()
        original_max = engine.max_draft_tokens
        original_policy = engine.draft_stop_policy
        original_config_max = config.max_draft_tokens
        original_cost_model = engine.draft_tpot_cost_model
        original_random = random.getstate()
        buckets = sorted({int(x) for x in config.verify_cuda_graph_bucket_steps
                          if 2 <= int(x) <= original_max + 1} | {original_max + 1})
        buckets = [x for x in buckets if x >= 2]
        engine.begin_verify_cost_warmup()
        self.model_runner.call("begin_predictive_cost_calibration")
        try:
            engine.draft_stop_policy = "none"
            engine.draft_tpot_cost_model = "history"
            with torch.random.fork_rng():
                torch.manual_seed(137)
                random.seed(137)
                prompts = ["Explain how a CPU and memory work together.",
                           "Describe the steps of a sorting algorithm.",
                           "Explain why the seasons change during the year."]
                for bucket in buckets:
                    engine.max_draft_tokens = config.max_draft_tokens = bucket - 1
                    for repeat in range(config.cost_calibration_repeats):
                        engine.arm_verify_cost_warmup_bucket(bucket)
                        self.generate([prompts[repeat % len(prompts)]],
                                      SamplingParams(temperature=0, max_tokens=bucket + 1,
                                                     ignore_eos=True), use_tqdm=False)
            engine.freeze_warmup_cost_prior()
        finally:
            runtime_costs = self.model_runner.call("end_predictive_cost_calibration")
            engine.end_verify_cost_warmup()
            engine.max_draft_tokens = original_max
            config.max_draft_tokens = original_config_max
            engine.draft_stop_policy = original_policy
            engine.draft_tpot_cost_model = original_cost_model
            random.setstate(original_random)
        missing = [b for b in buckets if b not in engine._tpot_system_verify_ms_by_len]
        if missing:
            raise RuntimeError(f"warmup did not calibrate verify buckets {missing}")
        self.cost_calibration = dict(
            wall_seconds=perf_counter() - started, buckets=buckets,
            draft_ms=engine._tpot_system_draft_ms,
            verify_ms_by_bucket=dict(engine._tpot_system_verify_ms_by_len),
            verify_samples_by_bucket=dict(engine._tpot_system_verify_observation_count_by_len),
            route_cost_observations=int(engine._model_free_route_cost_ensemble.observation_count),
            runtime=runtime_costs)
        engine._reset_tpot_cost_history()
        engine._reset_model_free_online_history()
        engine._model_free_request_ids = None
        self.get_profile(reset=True)
        print(f"[cost calibration] draft={self.cost_calibration['draft_ms']:.3f} ms, "
              f"verify={self.cost_calibration['verify_ms_by_bucket']}, "
              f"startup={self.cost_calibration['wall_seconds']:.2f} s", flush=True)
