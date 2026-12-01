import sys
import time
import torch

sys.path.insert(0, "/home/linke/mixtral-offloading")

from transformers import AutoTokenizer
from src.build_model_qwen3 import build_model_qwen3, OffloadConfig

model_path = "/data1/models/Qwen3-30B-A3B"
device = torch.device("cuda:0")

print(f"Loading model from {model_path}...")
tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

offload_config = OffloadConfig(
    main_size=400,
    offload_size=5760,
    buffer_size=4,
    offload_per_layer=120,
)

t0 = time.time()
model = build_model_qwen3(
    device=device,
    offload_config=offload_config,
    model_path=model_path,
)
t1 = time.time()
print(f"Model loaded in {t1-t0:.1f}s")

model.eval()
prompt = "Hello, how are you today?"
input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
print(f"Input: {prompt} ({input_ids.shape[1]} tokens)")

t2 = time.time()
with torch.no_grad():
    output = model.generate(input_ids, max_new_tokens=50, do_sample=False)
t3 = time.time()

text = tokenizer.decode(output[0], skip_special_tokens=True)
n_new = output.shape[1] - input_ids.shape[1]
tpot = (t3 - t2) / n_new * 1000 if n_new > 0 else 0

print(f"\nGenerated ({n_new} tokens, {t3-t2:.2f}s):")
print(text)
print(f"\nTPOT: {tpot:.1f} ms/token")
print(f"Throughput: {n_new/(t3-t2):.1f} tokens/s")
