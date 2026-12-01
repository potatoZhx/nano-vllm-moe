import os
import time

import torch
from moe_infinity import MoE
from transformers import AutoTokenizer


def main():
    model_path = "/data1/models/Qwen3-30B-A3B"
    offload_path = "/tmp/moe-infinity-offload"

    print("AUDIT_BASELINE=MoE-Infinity", flush=True)
    print(f"MODEL_PATH={model_path}", flush=True)
    print(f"OFFLOAD_PATH={offload_path}", flush=True)
    print(f"OFFLOAD_PATH_EXISTS={os.path.exists(offload_path)}", flush=True)

    t_load0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = MoE(
        model_path,
        {
            "offload_path": offload_path,
            "device_memory_ratio": 0.75,
        },
    )
    t_load1 = time.time()
    print(f"LOAD_SECONDS={t_load1 - t_load0:.2f}", flush=True)

    prompt = "Hello, how are you today?"
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to("cuda:0")
    print(f"PROMPT={prompt}", flush=True)
    print(f"INPUT_TOKENS={input_ids.shape[1]}", flush=True)

    def run_once(label):
        torch.cuda.synchronize()
        t0 = time.time()
        with torch.no_grad():
            output = model.generate(input_ids, max_new_tokens=50, do_sample=False)
        torch.cuda.synchronize()
        t1 = time.time()
        n_new = output.shape[1] - input_ids.shape[1]
        tpot = (t1 - t0) / n_new * 1000 if n_new > 0 else 0.0
        throughput = n_new / (t1 - t0) if t1 > t0 else 0.0
        text = tokenizer.decode(output[0], skip_special_tokens=True)
        print(f"{label}_NEW_TOKENS={n_new}", flush=True)
        print(f"{label}_TOTAL_SECONDS={t1 - t0:.2f}", flush=True)
        print(f"{label}_TPOT_MS={tpot:.1f}", flush=True)
        print(f"{label}_THROUGHPUT_TOKENS_PER_S={throughput:.1f}", flush=True)
        print(f"{label}_OUTPUT={text.replace(chr(10), ' ')[:1000]}", flush=True)

    run_once("WARMUP")
    run_once("MEASURE")


if __name__ == "__main__":
    main()
