#!/usr/bin/env python3
"""DeepSeek-V2-Lite adapter for the shared CPU-experts dataset TPOT worker."""

from __future__ import annotations

import importlib.util
import sys
import time
from pathlib import Path
from typing import Any


SCRIPT_DIR = Path(__file__).resolve().parent
SHARED_WORKER = SCRIPT_DIR / "bench_qwen3_cpu_experts_dataset_tpot.py"
DEFAULT_MODEL_PATH = Path("/data1/models/DeepSeek-V2-Lite")
DEFAULT_RULE_PATH = SCRIPT_DIR / "DeepSeek-V2-Lite-serve-bf16-cpu-experts.yaml"


def load_shared_worker() -> Any:
    spec = importlib.util.spec_from_file_location("_dataset_tpot_worker", SHARED_WORKER)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"could not load shared benchmark worker: {SHARED_WORKER}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


shared = load_shared_worker()


class DeepSeekV2LiteCpuExpertsRunner(shared.Qwen3CpuExpertsRunner):
    """Load DeepSeek-V2-Lite while retaining the shared generation/timing path."""

    def load(self) -> None:
        import torch
        from transformers import AutoConfig, AutoTokenizer

        from ktransformers.models.custom_cache import StaticCache
        from ktransformers.models.modeling_deepseek import DeepseekV2ForCausalLM
        from ktransformers.optimize.optimize import optimize_and_load_gguf
        import ktransformers.operators.attention as attention_ops
        from ktransformers.server.config.config import Config
        from ktransformers.util.cuda_graph_runner import CUDAGraphRunner
        from ktransformers.util.utils import get_all_used_cuda_device, get_device

        self.torch = torch
        self.StaticCache = StaticCache
        self.CUDAGraphRunner = CUDAGraphRunner
        self.Config = Config

        # The generic CUDAGraphRunner does not perform the extra FlashInfer MLA
        # planning used by local_chat. Use the self-contained Triton MLA path so
        # cache positions are updated by the same generation loop as Qwen3.
        attention_ops.flashinfer_enabled = False

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for this benchmark")

        torch.set_grad_enabled(False)
        torch.backends.cuda.matmul.allow_tf32 = True
        try:
            torch.set_num_threads(self.args.threads_env)
        except RuntimeError:
            pass
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass

        Config().force_think = False
        Config().cpu_infer = self.args.cpu_infer_threads
        torch.manual_seed(self.args.seed)
        torch.cuda.manual_seed_all(self.args.seed)

        load_start = time.perf_counter()
        model_path = str(self.args.model_path)
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        self.config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
        self.dtype = getattr(self.config, "torch_dtype", torch.bfloat16) or torch.bfloat16
        torch.set_default_dtype(self.dtype)

        arch = getattr(self.config, "architectures", [""])[0]
        if arch != "DeepseekV2ForCausalLM":
            raise RuntimeError(f"expected DeepseekV2ForCausalLM architecture, got {arch!r}")

        with torch.device("meta"):
            self.model = DeepseekV2ForCausalLM(self.config)

        optimize_and_load_gguf(
            self.model,
            str(self.args.rule_path),
            str(self.args.model_path),
            self.config,
        )
        self.model.eval()

        self.device_map = self.model.gguf_loader.tensor_device_map
        self.input_device = get_device("blk.0.self_attn", self.device_map)
        if self.input_device == "cuda":
            self.input_device = "cuda:0"
        self.cuda_devices = self.pick_cuda_devices(get_all_used_cuda_device)
        self.sync_cuda()
        self.load_s = time.perf_counter() - load_start


def main() -> int:
    shared.BENCHMARK_MODEL_NAME = "DeepSeek-V2-Lite"
    shared.DEFAULT_MODEL_PATH = DEFAULT_MODEL_PATH
    shared.DEFAULT_RULE_PATH = DEFAULT_RULE_PATH
    shared.DEFAULT_OUTPUT_PREFIX = "ktransformers_deepseek_v2_lite_cpu_experts_tpot"
    # /data1/models/DeepSeek-V2-Lite contains base (completion), not Chat, weights.
    shared.DEFAULT_PROMPT_FORMAT = "raw"
    shared.RUNNER_CLASS = DeepSeekV2LiteCpuExpertsRunner
    shared.__file__ = __file__
    return shared.main()


if __name__ == "__main__":
    raise SystemExit(main())
