import os
import sys
import time
import torch

project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
hybrimoe_dir = os.path.join(project_dir, "HybriMoE")
sys.path.insert(0, hybrimoe_dir)

torch.set_grad_enabled(False)

from transformers import AutoTokenizer, AutoConfig, AutoModelForCausalLM, GenerationConfig
from ktransformers.operators.experts import KExpertsCache
from ktransformers.models.modeling_deepseek import DeepseekV2ForCausalLM
from ktransformers.models.modeling_qwen2_moe import Qwen2MoeForCausalLM
from ktransformers.optimize.optimize import optimize_and_load_gguf
from ktransformers.util.utils import prefill_and_generate
from ktransformers.server.config.config import Config

model_path = "/data1/models/Qwen3-30B-A3B"
gguf_path = "/data1/models/Qwen3-30B-A3B-gguf/"
rule_file = os.path.join(hybrimoe_dir, "ktransformers/optimize/optimize_rules/Qwen3-30B-A3B.yaml")

Config().cpu_infer = 10

print(f"Loading model from {model_path}...")
tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
print(f"Config: {config.architectures}, {config.num_experts} experts, top-{config.num_experts_per_tok}")

torch.set_default_dtype(config.torch_dtype)

t0 = time.time()
with torch.device("meta"):
    model = AutoModelForCausalLM.from_config(
        config, trust_remote_code=True, attn_implementation="flash_attention_2"
    )
t1 = time.time()
print(f"Meta model created in {t1-t0:.1f}s")

load_size = [0] * config.num_hidden_layers
config.load_size = load_size
config.prefetch_size = 0

optimize_and_load_gguf(model, rule_file, gguf_path, config)

if hasattr(model.model, 'rotary_emb'):
    from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeRotaryEmbedding
    model.model.rotary_emb = Qwen3MoeRotaryEmbedding(config, device="cuda:0")

t2 = time.time()
print(f"Model optimized and loaded in {t2-t1:.1f}s")

try:
    model.generation_config = GenerationConfig.from_pretrained(model_path)
except Exception as e:
    print(f"Using default generation config: {e}")
    model.generation_config = GenerationConfig(temperature=0.6, top_p=0.95, do_sample=True)

prompt = "Hello, how are you today?"
messages = [{"role": "user", "content": prompt}]
text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
input_ids = tokenizer.encode(text, return_tensors="pt")

print(f"\nInput: {prompt} ({input_ids.shape[1]} tokens)")
print("Generating...")

t3 = time.time()
result = prefill_and_generate(
    model, tokenizer, input_ids.cuda(), max_new_tokens=50
)
t4 = time.time()

token_ids, first_token_time, num_new_tokens, decode_time = result
decoded = tokenizer.decode(token_ids, skip_special_tokens=True)
tpot = decode_time / (num_new_tokens - 1) * 1000 if num_new_tokens > 1 else 0

print(f"\nGenerated ({num_new_tokens} tokens, {t4-t3:.2f}s):")
print(decoded)
print(f"\nFirst token: {first_token_time*1000:.1f} ms")
print(f"TPOT (decode): {tpot:.1f} ms/token")
print(f"Throughput: {num_new_tokens/(t4-t3):.1f} tokens/s")
