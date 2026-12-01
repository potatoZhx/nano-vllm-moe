"""EOS is a commit boundary, including inside the accepted draft prefix."""
from types import SimpleNamespace

import pytest

from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.sequence import Sequence, SequenceStatus
from nanovllm.engine.speculative.spec_engine import SpeculativeEngine
from nanovllm.sampling_params import SamplingParams


class Runner:
    def __init__(self, draft, verify):
        self.draft, self.verify = draft, verify
        self.calls = 0

    def call(self, name, *args):
        if name == "run_draft":
            token = self.draft[self.calls]
            self.calls += 1
            if len(args) > 1 and args[1]:
                import torch
                logits = torch.full((1, 128), -1000.0)
                logits[0, token] = 0.0
                return [token], {"prefetch_step_id": self.calls}, logits
            return [token], {"prefetch_step_id": self.calls}
        if name == "wait_prefetch_for_verify":
            return {"verify_prefetch_wait_ms": 0.0}
        if name == "run_verify":
            if len(args) > 2 and args[2]:
                import torch
                logits = torch.full((len(self.verify), 128), -1000.0)
                for i, token in enumerate(self.verify):
                    logits[i, token] = 0.0
                return [logits]
            return [self.verify]
        if name == "forget_acceptance_state":
            return None
        raise AssertionError(name)


def setup(draft, verify, *, eos=11, ignore_eos=False, max_tokens=16):
    cfg = SimpleNamespace(max_num_seqs=1, max_num_batched_tokens=128,
                          max_model_len=64, eos=eos, num_kvcache_blocks=16,
                          kvcache_block_size=4, max_draft_tokens=len(draft),
                          acceptance_strategy="greedy", acceptance_threshold=0.7)
    scheduler = Scheduler(cfg)
    seq = Sequence([1, 2, 3], SamplingParams(temperature=0, max_tokens=max_tokens, ignore_eos=ignore_eos))
    seq.block_size = 4
    scheduler.add(seq)
    seqs, prefill = scheduler.schedule()
    assert prefill
    scheduler.postprocess(seqs, [7])
    seqs, prefill = scheduler.schedule()
    assert not prefill
    runner = Runner(draft, verify)
    engine = SpeculativeEngine(runner, scheduler, cfg)
    return engine, scheduler, seq


@pytest.mark.parametrize("draft,verify,expected,committed,bonus,finished", [
    ([11, 12, 13], [11, 12, 13, 99], [7, 11], 1, 0, True),
    ([10, 11, 13], [10, 11, 13, 99], [7, 10, 11], 2, 0, True),
    ([10, 12, 11], [10, 12, 11, 99], [7, 10, 12, 11], 3, 0, True),
    ([10, 12, 13], [10, 12, 13, 11], [7, 10, 12, 13, 11], 3, 1, True),
    ([10, 11, 13], [10, 98, 13, 99], [7, 10, 98], 1, 1, False),
    ([10, 12, 13], [11, 12, 13, 99], [7, 11], 0, 1, True),
])
def test_first_accepted_eos_commits_and_frees_kv(draft, verify, expected, committed, bonus, finished):
    engine, scheduler, seq = setup(draft, verify)
    assert engine.speculative_step([seq]) == [expected[-1]]
    assert seq.completion_token_ids == expected
    trace = engine._step_traces[-1]["sequences"][0]
    assert trace["committed_draft_tokens"] == committed
    assert trace["emitted_bonus_tokens"] == bonus
    assert trace["emitted_tokens"] == len(expected)-1 == committed+bonus
    assert trace["eos_terminated"] is finished
    assert seq.is_finished is finished
    if finished:
        assert seq.status == SequenceStatus.FINISHED and not scheduler.running
        assert seq.block_table == []
        assert len(scheduler.block_manager.free_block_ids) == 16
    else:
        assert seq in scheduler.running and seq.block_table


def test_ignore_eos_preserves_fixed_length_behavior_and_legacy_counts():
    engine, scheduler, seq = setup([11, 12, 13], [11, 12, 13, 99], ignore_eos=True)
    engine.speculative_step([seq])
    assert seq.completion_token_ids == [7, 11, 12, 13, 99]
    assert not seq.is_finished and seq in scheduler.running
    trace = engine._step_traces[-1]["sequences"][0]
    assert trace["accepted_draft_tokens"] == trace["committed_draft_tokens"] == 3
    assert trace["emitted_tokens"] == 4 and not trace["eos_terminated"]


def test_no_eos_stops_exactly_at_output_limit():
    engine, scheduler, seq = setup([10, 12, 13], [10, 12, 13, 99], max_tokens=5)
    engine.speculative_step([seq])
    assert seq.completion_token_ids == [7, 10, 12, 13, 99]
    assert seq.is_finished and scheduler.is_finished()
    assert len(scheduler.block_manager.free_block_ids) == 16


def test_prefill_eos_finishes_without_decode():
    cfg = SimpleNamespace(max_num_seqs=1, max_num_batched_tokens=128, max_model_len=64,
                          eos=11, num_kvcache_blocks=16, kvcache_block_size=4)
    scheduler = Scheduler(cfg)
    seq = Sequence([1, 2, 3], SamplingParams(temperature=0, max_tokens=512, ignore_eos=False))
    seq.block_size = 4
    scheduler.add(seq)
    seqs, prefill = scheduler.schedule()
    assert prefill
    scheduler.postprocess(seqs, [11])
    assert seq.completion_token_ids == [11] and seq.is_finished
    assert scheduler.is_finished() and len(scheduler.block_manager.free_block_ids) == 16


def test_sampling_acceptance_stops_at_accepted_eos_too():
    from nanovllm.engine.speculative.acceptance import create_acceptance_strategy
    engine, scheduler, seq = setup([11, 12], [11, 12, 99])
    seq.temperature = 1.0
    engine.acceptance_strategy_name = "standard_sampling"
    engine.acceptance_strategy = create_acceptance_strategy("standard_sampling")
    engine.speculative_step([seq])
    assert seq.completion_token_ids == [7, 11] and seq.is_finished
    assert scheduler.is_finished() and len(scheduler.block_manager.free_block_ids) == 16
    assert engine._step_traces[-1]["sequences"][0]["emitted_bonus_tokens"] == 0
