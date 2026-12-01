import os
import sys
import time

import torch

project_dir = "/home/linke"
hybrimoe_dir = os.path.join(project_dir, "HybriMoE")
sys.path.insert(0, hybrimoe_dir)

torch.set_grad_enabled(False)

from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from ktransformers.operators.experts import KExpertsCache  # noqa: F401
from ktransformers.models.modeling_deepseek import DeepseekV2ForCausalLM  # noqa: F401
from ktransformers.models.modeling_qwen2_moe import Qwen2MoeForCausalLM  # noqa: F401
from ktransformers.optimize.optimize import optimize_and_load_gguf
from ktransformers.server.config.config import Config
from ktransformers.util.utils import prefill_and_generate


def main():
    model_path = "/data1/models/Qwen3-30B-A3B"
    gguf_path = "/data1/models/Qwen3-30B-A3B-gguf/"
    rule_file = os.path.join(
        hybrimoe_dir, "ktransformers/optimize/optimize_rules/Qwen3-30B-A3B.yaml"
    )

    Config().cpu_infer = 10

    print("AUDIT_BASELINE=HybriMoE", flush=True)
    print(f"MODEL_PATH={model_path}", flush=True)
    print(f"GGUF_PATH={gguf_path}", flush=True)
    print(f"RULE_FILE={rule_file}", flush=True)

    t_load0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    torch.set_default_dtype(config.torch_dtype)

    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(
            config, trust_remote_code=True, attn_implementation="flash_attention_2"
        )

    config.load_size = [0] * config.num_hidden_layers
    config.prefetch_size = 0
    optimize_and_load_gguf(model, rule_file, gguf_path, config)

    if hasattr(model.model, "rotary_emb"):
        from transformers.models.qwen3_moe.modeling_qwen3_moe import (
            Qwen3MoeRotaryEmbedding,
        )

        model.model.rotary_emb = Qwen3MoeRotaryEmbedding(config, device="cuda:0")

    try:
        model.generation_config = GenerationConfig.from_pretrained(model_path)
    except Exception as exc:
        print(f"Using default generation config: {exc}", flush=True)
        model.generation_config = GenerationConfig(
            temperature=0.6, top_p=0.95, do_sample=True
        )

    t_load1 = time.time()
    print(f"LOAD_SECONDS={t_load1 - t_load0:.2f}", flush=True)

    prompt = "Hello, how are you today?"
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    input_ids = tokenizer.encode(text, return_tensors="pt")
    print(f"PROMPT={prompt}", flush=True)
    print(f"INPUT_TOKENS={input_ids.shape[1]}", flush=True)

    def run_once(label):
        t0 = time.time()
        token_ids, first_token_time, num_new_tokens, decode_time = prefill_and_generate(
            model, tokenizer, input_ids.cuda(), max_new_tokens=50
        )
        t1 = time.time()
        decoded = tokenizer.decode(token_ids, skip_special_tokens=True)
        tpot = decode_time / (num_new_tokens - 1) * 1000 if num_new_tokens > 1 else 0.0
        throughput = num_new_tokens / (t1 - t0) if t1 > t0 else 0.0
        print(f"{label}_NEW_TOKENS={num_new_tokens}", flush=True)
        print(f"{label}_TOTAL_SECONDS={t1 - t0:.2f}", flush=True)
        print(f"{label}_FIRST_TOKEN_MS={first_token_time * 1000:.1f}", flush=True)
        print(f"{label}_TPOT_MS={tpot:.1f}", flush=True)
        print(f"{label}_THROUGHPUT_TOKENS_PER_S={throughput:.1f}", flush=True)
        print(f"{label}_OUTPUT={decoded.replace(chr(10), ' ')[:1000]}", flush=True)

    run_once("WARMUP")
    run_once("MEASURE")


if __name__ == "__main__":
    main()
