"""Held-out ShareGPT decode-route profile, never MT-Bench calibration."""
from collections import defaultdict
import csv
import dataclasses
import json
import unicodedata

from common import *

WINDOWS = (2, 4, 6, 8, 10, 12, 14, 16)


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def select_prompts():
    from transformers import AutoTokenizer, AutoConfig
    from nanovllm.engine.llm_engine import encode_prompt_for_model
    from benchmarks.eval_tpot.data import load_mt_bench
    tokenizer = AutoTokenizer.from_pretrained(str(MODELS["deepseek"]), use_fast=True)
    hf = AutoConfig.from_pretrained(str(MODELS["deepseek"]))
    excluded = {normalize(s.text) for s in load_mt_bench(DATA)}
    for line in DATA.read_text().splitlines():
        excluded.update(normalize(t) for t in json.loads(line)["turns"])
    # Selection is solely file order, text uniqueness, length, and held-out exclusion.
    with SHAREGPT.open() as handle:
        source = json.load(handle)
    seen, prompts = set(), []
    for index, item in enumerate(source):
        human = next((t.get("value", "") for t in item.get("conversations", []) if t.get("from") == "human"), "")
        text = human.strip()
        key = normalize(text)
        if not key or key in seen or key in excluded:
            continue
        tokens = encode_prompt_for_model(tokenizer, text, hf)
        if len(tokens) > 1024:
            continue
        seen.add(key)
        prompts.append(dict(id=item.get("id", index), source_index=index, text=text, tokens=tokens))
        if len(prompts) == 64:
            break
    assert len(prompts) == 64
    assert all(p["tokens"][0] == tokenizer.bos_token_id for p in prompts)
    return prompts


def profile_rows(request_routes):
    counts = defaultdict(list)
    for routes in request_routes:
        assert set(map(int, routes)) == set(range(1, 27))
        for physical, steps in routes.items():
            assert len(steps) == 127 and all(len(t) == 6 for t in steps)
            assert all(0 <= expert < 64 for t in steps for expert in t)
            for width in WINDOWS:
                for start in range(len(steps) - width + 1):
                    counts[int(physical)-1, width].append(len({e for step in steps[start:start+width] for e in step}))
    return [dict(layer_idx=layer, physical_layer_idx=layer+1, segment_size=width,
                 unique_expert_count_mean=sum(values)/len(values), window_count=len(values))
            for (layer, width), values in sorted(counts.items())]


def worker(output):
    from nanovllm import LLM
    from nanovllm.utils.context import get_context
    from benchmarks.eval_tpot.metrics import run_prompt_generate
    from benchmarks.eval_tpot.runtime import reset_runtime_seed
    folder = output / "calibration"
    folder.mkdir(exist_ok=False)
    progress(folder, "selecting_prompts")
    legacy.helper().bind_resources(False)
    install_kv_budget(25)
    prompts = select_prompts()
    sources = source_hashes()
    save(folder / "prompts.json", prompts)
    save(folder / "manifest.json", dict(dataset=str(SHAREGPT), dataset_sha256=sha(SHAREGPT),
        source_hashes=sources, prompts_sha256=sha(folder / "prompts.json"), sample_count=64,
        decode_tokens=127, output_tokens=128, max_prompt_tokens=1024, windows=WINDOWS,
        windows_policy="all full sliding windows within each request; no crossing requests",
        selection="first 64 unique nonempty first-human prompts <=1024 tokens, normalized MT-Bench exact matches excluded",
        logical_to_physical={str(i): i+1 for i in range(26)}, includes_dense_layer_0=False,
        affects="A4/A5 slot capacities only; no initial-expert ordering or reroute artifact"))
    values = overrides("deepseek", RUNGS[0], output)
    values.update(heterogeneous_gpu_cache_enabled=True)  # calibration: uniform42, eager, no updater
    progress(folder, "loading", completed=0)
    reset_runtime_seed(42)
    llm = LLM(str(MODELS["deepseek"]), config="auto", **values)
    try:
        save(folder / "resolved_config.json", dataclasses.asdict(llm.config))
        class Recorder:
            wants_route_status = False
            def __init__(self):
                self.routes = defaultdict(list)
            def record_layer(self, *, layer_idx, selected_experts, **kwargs):
                if not get_context().is_prefill:
                    assert selected_experts.shape == (1, 6)
                    self.routes[layer_idx].append(selected_experts[0].detach().cpu().tolist())
        recorder = Recorder()
        llm.model_runner.model.set_runtime_meta_recorder(recorder)
        all_routes = []
        for i, prompt in enumerate(prompts):
            reset_runtime_seed(42 + i)
            recorder.routes.clear()
            progress(folder, "running", completed=i, total=64)
            row = run_prompt_generate(llm, prompt["tokens"], temperature=0, max_tokens=128,
                                      ignore_eos=True, eos_token_id=llm.config.eos, max_model_len=4096)
            assert not row["output_validation_error"] and row["generated_output_tokens"] == 128
            routes = dict(recorder.routes)
            profile_rows([routes])  # fail immediately on missing/decode-contaminated layers
            all_routes.append(routes)
            save(folder / f"request_{i:03d}.json", dict(id=prompt["id"], routes=routes,
                generated_token_ids=row["generated_token_ids"], generated_text=llm.tokenizer.decode(row["generated_token_ids"])))
            print(f"calibration {i+1}/64", flush=True)
        llm.model_runner.model.set_runtime_meta_recorder(None)
        rows = profile_rows(all_routes)
        path = folder / "slot_profile.csv"
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        slots = allocation("deepseek", path)
        assert source_hashes() == sources, "code changed during calibration"
        save(folder / "allocation.json", dict(profile_sha256=sha(path), slots=slots,
             sum_slots=sum(slots.values()), distinct_slots=sorted(set(slots.values())),
             note="Existing allocator: 4 target buckets, ratio 2; integer budget correction can add distinct values."))
        save(folder / "weight_check.json", weight_check(llm.model_runner))
        progress(folder, "complete", completed=64, profile_sha256=sha(path))
    finally:
        llm.exit()
