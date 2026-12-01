"""Adaptive-budget profile with the established prefetch_pipeline K=4 workload."""
import dataclasses
import hashlib
import os
from pathlib import Path
import random
import subprocess
import sys
import tomllib

HERE=Path(__file__).resolve().parent
ROOT=next(p for p in HERE.parents if (p/'nanovllm').is_dir())
sys.path.insert(0,str(ROOT))
PROFILE=ROOT/'configs/experiments/qwen_cache_update_adaptive_budget.toml'


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def create_llm(mode):
    os.chdir(ROOT)
    import torch
    from nanovllm import LLM
    from nanovllm.engine import model_runner
    random.seed(42);torch.manual_seed(42)
    original=model_runner._kv_cache_block_budget
    def capped(*args,**kwargs):
        usable,raw,reserved=original(*args,**kwargs)
        assert usable>=25, f'Available KV {usable} below common cap 25'
        return min(usable,25),raw,reserved
    model_runner._kv_cache_block_budget=capped
    overrides=dict(max_num_seqs=1,cpu_expert_execution_enabled=True,
        spec_enable_prefetch=mode=='on',max_draft_tokens=4,draft_stop_policy='none',
        acceptance_predictor_enabled=False,draft_tpot_model_free_route_cost_mode='shadow',
        draft_tpot_stop_rule='first_increase',kt_num_threads=16)
    if mode == 'off':
        # These controls require prefetch at config-validation time. They have
        # no meaningful OFF behavior, so disable only the dependency chain.
        overrides.update(predictive_segment_fence=False,
            predictive_dynamic_budget=False,
            predictive_verify_submit_after_replay=False,
            predictive_adaptive_verify_budget=False)
    llm=LLM('/data1/models/Qwen3-30B-A3B',config=str(PROFILE),**overrides)
    assert llm.config.num_kvcache_blocks==25
    intended=tomllib.loads(PROFILE.read_text())['values']
    assert all(getattr(llm.config,k)==overrides.get(k,v) for k,v in intended.items())
    prompt=(HERE/'prompt.txt').read_text();tokens=llm.tokenizer.encode(prompt)
    assert len(tokens)==38
    info=dict(calibration=getattr(llm,'cost_calibration',{}),
        mode=mode,overrides=overrides,config=dataclasses.asdict(llm.config),
        explicit_profile=str(PROFILE),profile_values=intended,
        profile_sha256=sha256(PROFILE),
        adaptive_budget_source_sha256=sha256(ROOT/'nanovllm/expert/prefetcher/adaptive_budget.py'),
        initial_tracked_changes_sha256=sha256(HERE/'initial_tracked_changes.patch'),
        git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        prompt=prompt,prompt_tokens=tokens,physical_gpu=os.getenv('CUDA_VISIBLE_DEVICES'),
        cpu_affinity=sorted(os.sched_getaffinity(0)),kv_cap=25)
    return llm,tokens,info


def request(llm,tokens):
    import torch
    from benchmarks.eval_tpot.metrics import run_prompt_generate
    random.seed(42);torch.manual_seed(42)
    row=run_prompt_generate(llm,tokens,temperature=0,max_tokens=64,ignore_eos=True,
                            eos_token_id=llm.config.eos,max_model_len=llm.config.max_model_len)
    assert row['generated_output_tokens']==64 and not row['output_validation_error']
    return row


def check_steps(steps):
    for i,step in enumerate(steps):
        assert len(step['sequences'])==1
        seq=step['sequences'][0]
        k=min(4,max(0,seq['remaining_before']-1))
        assert seq['drafted_tokens']==k and step['draft_steps_actual']==k
        assert 0<=seq['accepted_draft_tokens']<=k
    assert sum(s['sequences'][0]['accepted_draft_tokens']+1 for s in steps)+1==64
