import time
import torch
from transformers import AutoTokenizer
from moe_infinity import MoE

model_path = "/data1/models/Qwen3-30B-A3B"
print(f"Loading model from {model_path}...")

tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
print("Tokenizer loaded.")

config = {
    "offload_path": "/tmp/moe-infinity-offload",
    "device_memory_ratio": 0.75,
}

t0 = time.time()
model = MoE(model_path, config)
t1 = time.time()
print(f"Model loaded in {t1-t0:.1f}s")

prompt = "Hello, how are you today?"
input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to("cuda:0")
print(f"Input: {prompt}")
print(f"Input tokens: {input_ids.shape[1]}")

t2 = time.time()
with torch.no_grad():
    output = model.generate(input_ids, max_new_tokens=50, do_sample=False)
t3 = time.time()

generated_text = tokenizer.decode(output[0], skip_special_tokens=True)
num_new_tokens = output.shape[1] - input_ids.shape[1]
tpot = (t3 - t2) / num_new_tokens * 1000 if num_new_tokens > 0 else 0

print(f"\nGenerated ({num_new_tokens} tokens, {t3-t2:.2f}s):")
print(generated_text)
print(f"\nTPOT: {tpot:.1f} ms/token")
print(f"Throughput: {num_new_tokens/(t3-t2):.1f} tokens/s")
