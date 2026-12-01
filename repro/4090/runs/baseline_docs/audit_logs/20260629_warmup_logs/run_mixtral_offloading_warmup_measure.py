import sys
import time

import torch

sys.path.insert(0, "/home/linke/mixtral-offloading")

from transformers import AutoTokenizer

from src.build_model_qwen3 import OffloadConfig, build_model_qwen3


def main():
    model_path = "/data1/models/Qwen3-30B-A3B"
    device = torch.device("cuda:0")

    print("AUDIT_BASELINE=Mixtral-Offloading", flush=True)
    print(f"MODEL_PATH={model_path}", flush=True)

    t_load0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    offload_config = OffloadConfig(
        main_size=400,
        offload_size=5760,
        buffer_size=4,
        offload_per_layer=120,
    )
    print(f"OFFLOAD_CONFIG={offload_config}", flush=True)
    model = build_model_qwen3(
        device=device,
        offload_config=offload_config,
        model_path=model_path,
    )
    model.eval()
    t_load1 = time.time()
    print(f"LOAD_SECONDS={t_load1 - t_load0:.2f}", flush=True)

    prompt = "Hello, how are you today?"
    inputs = tokenizer(prompt, return_tensors="pt")
    input_ids = inputs.input_ids.to(device)
    attention_mask = inputs.attention_mask.to(device) if "attention_mask" in inputs else None
    print(f"PROMPT={prompt}", flush=True)
    print(f"INPUT_TOKENS={input_ids.shape[1]}", flush=True)

    def run_once(label):
        torch.cuda.synchronize()
        t0 = time.time()
        with torch.no_grad():
            kwargs = {"max_new_tokens": 50, "do_sample": False}
            if attention_mask is not None:
                kwargs["attention_mask"] = attention_mask
            output = model.generate(input_ids, **kwargs)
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
