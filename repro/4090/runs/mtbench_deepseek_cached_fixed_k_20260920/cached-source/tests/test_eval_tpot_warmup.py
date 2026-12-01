from types import SimpleNamespace

from benchmarks.eval_tpot.runtime import warmup_llm


class _FakeLLM:
    def __init__(self):
        self.config = SimpleNamespace(
            max_draft_tokens=3,
            verify_cuda_graph_bucket_steps=[2, 3, 4, 8],
        )
        self.spec_engine = SimpleNamespace(
            max_draft_tokens=3,
            draft_stop_policy="tpot",
        )
        self.calls = []

    def generate(self, prompts, sampling, *, use_tqdm):
        self.calls.append(
            {
                "prompts": prompts,
                "max_tokens": sampling.max_tokens,
                "engine_max_k": self.spec_engine.max_draft_tokens,
                "config_max_k": self.config.max_draft_tokens,
                "stop_policy": self.spec_engine.draft_stop_policy,
                "use_tqdm": use_tqdm,
            }
        )


def test_verify_bucket_warmup_executes_each_real_shape_and_restores_policy():
    llm = _FakeLLM()

    warmup_llm(
        llm,
        temperature=0.0,
        prompt="warmup",
        warmup_verify_buckets=True,
    )

    assert [row["engine_max_k"] for row in llm.calls] == [
        3,
        1,
        1,
        1,
        2,
        2,
        2,
        3,
        3,
        3,
    ]
    assert [row["max_tokens"] for row in llm.calls] == [
        4,
        4,
        4,
        4,
        4,
        4,
        4,
        5,
        5,
        5,
    ]
    assert [row["stop_policy"] for row in llm.calls[1:]] == ["none"] * 9
    assert llm.spec_engine.max_draft_tokens == 3
    assert llm.config.max_draft_tokens == 3
    assert llm.spec_engine.draft_stop_policy == "tpot"


def test_default_warmup_remains_one_short_prefill_request():
    llm = _FakeLLM()

    warmup_llm(llm, temperature=0.0, prompt="warmup")

    assert len(llm.calls) == 1
    assert llm.calls[0]["max_tokens"] == 4
