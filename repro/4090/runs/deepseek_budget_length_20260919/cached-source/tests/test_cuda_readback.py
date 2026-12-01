import concurrent.futures

import pytest
import torch

from nanovllm.engine.speculative.acceptance import create_acceptance_strategy
from nanovllm.utils.cuda_readback import readback_item, readback_list


def test_cpu_and_scalar_validation():
    assert readback_list(torch.tensor([[1, 2]]), pinned=True) == [[1, 2]]
    assert readback_item(torch.tensor(3.5), pinned=True) == 3.5
    with pytest.raises(RuntimeError):
        readback_item(torch.tensor([1, 2]), pinned=True)


cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@cuda
@pytest.mark.parametrize("dtype", [torch.int64, torch.int32, torch.float32,
                                  torch.float16, torch.bfloat16, torch.bool])
def test_readback_waits_for_producer_and_owns_result(dtype):
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        torch.cuda._sleep(1_000_000)
        source = torch.arange(24, device="cuda").reshape(4, 6).to(dtype)
        view = source[:, 1::2].T
        expected = view.tolist()
        # A queued mutation after the reference read must be visible too.
        torch.cuda._sleep(1_000_000)
        view.fill_(1)
        result = readback_list(view, pinned=True)
        assert result == torch.ones_like(view).tolist()
        source.zero_()
        assert readback_list(view, pinned=True) == torch.zeros_like(view).tolist()
        assert result != readback_list(view, pinned=True)
        assert len(expected) == len(result)
        assert readback_item(source[0, 0], pinned=True) == 0


@cuda
def test_pool_is_thread_local_and_bounded():
    from nanovllm.utils.cuda_readback import _LOCAL, _MAX_ENTRIES

    def worker(value):
        with torch.cuda.stream(torch.cuda.Stream()):
            for size in range(1, 25):
                x = torch.full((size,), value, device="cuda", dtype=torch.int64)
                assert readback_list(x, pinned=True) == [value] * size
            return len(_LOCAL.pool)

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
        assert list(executor.map(worker, range(3))) == [_MAX_ENTRIES] * 3


@cuda
def test_readback_uses_tensor_device_and_restores_current_device():
    if torch.cuda.device_count() < 2:
        pytest.skip("two CUDA devices required")
    with torch.cuda.device(0):
        for device in (0, 1, 0, 1):
            value = torch.tensor([device + 3], device=f"cuda:{device}")
            assert readback_list(value, pinned=True) == [device + 3]
            assert torch.cuda.current_device() == 0


@cuda
@pytest.mark.parametrize("values", [[0.0, 0.0], [float("nan"), 0.0],
                                    [float("inf"), 1.0], [0.25, 0.75]])
def test_residual_sampling_fallback_preserves_rng(values):
    from nanovllm.engine.speculative.acceptance import _sample_from_probs

    probs = torch.tensor(values, device="cuda")
    initial = torch.cuda.get_rng_state()
    expected = _sample_from_probs(probs)
    final = torch.cuda.get_rng_state()
    torch.cuda.set_rng_state(initial)
    assert _sample_from_probs(probs, pinned_readback=True) == expected
    assert torch.equal(torch.cuda.get_rng_state(), final)


@cuda
@pytest.mark.parametrize("strategy", ["greedy", "standard", "standard_sampling"])
@pytest.mark.parametrize("case", ["accept", "reject", "random", "empty", "greedy"])
def test_acceptance_preserves_results_and_rng(strategy, case, monkeypatch):
    monkeypatch.setenv("NANOVLLM_ACCEPTANCE_TRACE_PROBS", "1")
    gen = torch.Generator(device="cuda").manual_seed(21)
    verify = torch.randn(4, 11, generator=gen, device="cuda")
    draft = torch.randn(3, 11, generator=gen, device="cuda")
    tokens = [0, 0, 0]
    if case in {"accept", "reject"}:
        draft.fill_(-1000)
        draft[:, 0] = 0
        verify.fill_(-1000)
        verify[:, 0 if case == "accept" else 1] = 0
    if case == "empty":
        tokens = []
    temperature = 0.0 if case == "greedy" else 0.8
    for seed in range(8):
        torch.cuda.manual_seed(seed)
        initial = torch.cuda.get_rng_state()
        native = create_acceptance_strategy(strategy).accept(
            tokens, verify, temperature, draft, top_k=5, top_p=0.9)
        final = torch.cuda.get_rng_state()
        torch.cuda.set_rng_state(initial)
        pinned = create_acceptance_strategy(strategy, pinned_readback=True).accept(
            tokens, verify, temperature, draft, top_k=5, top_p=0.9)
        assert pinned == native
        assert torch.equal(torch.cuda.get_rng_state(), final)
