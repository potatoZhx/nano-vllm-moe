"""Shared calibration helpers for the offline draft-reroute profile chain.

Extracted verbatim from the archived pre-experiment module
``archive/pre_exps/expert_reroute/draft_decode_eval_v2.py`` (sections 1-4:
model utilities, data utilities, calibration) so ``scripts/offline_profile.py``
no longer depends on the archived experiment tree. The archived module keeps
its own copy for the archived experiment scripts.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm


def load_model_and_tokenizer(model_path, device, dtype=torch.float16):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=dtype,
        device_map=device if device != "cpu" else None,
        trust_remote_code=True, low_cpu_mem_usage=True)
    if device == "cpu":
        model = model.to(device)
    model.eval()
    return model, tok


def detect_moe_config(model) -> dict:
    cfg = model.config
    N   = getattr(cfg, "num_experts", getattr(cfg, "n_routed_experts", None))
    k   = getattr(cfg, "num_experts_per_tok", getattr(cfg, "top_k", None))
    if N is None or k is None:
        for layer in model.model.layers:
            moe = getattr(layer, "mlp", None)
            if moe and hasattr(moe, "experts"):
                N = N or len(moe.experts)
                k = k or getattr(moe, "top_k", None)
                break
    moe_attr = "mlp"
    for layer in model.model.layers:
        if hasattr(layer, "block_sparse_moe"):
            moe_attr = "block_sparse_moe"; break
    L = sum(1 for layer in model.model.layers
            if hasattr(getattr(layer, moe_attr, None), "experts"))
    return {"num_experts": N, "top_k": k, "num_layers": L, "moe_attr": moe_attr}


def get_moe_layers(model, moe_attr) -> List[Tuple[int, nn.Module]]:
    return [(i, getattr(layer, moe_attr))
            for i, layer in enumerate(model.model.layers)
            if hasattr(getattr(layer, moe_attr, None), "experts")]


_SNIPPET = (
    "Wikipedia is a free online encyclopedia. Language models predict the next "
    "token given previous tokens. Mixture-of-Experts activates a subset of params. "
    "Expert caching stores frequently used experts in GPU memory. Speculative "
    "decoding generates draft tokens and verifies them in parallel. "
) * 100


def prepare_chunks(tokenizer, n: int, seq_len: int,
                   data_file: Optional[str] = None) -> List[torch.Tensor]:
    text = None
    if data_file:
        try:
            text = open(data_file, encoding="utf-8").read()
            print(f"  Loaded {len(text):,} chars from {data_file}.")
        except Exception as e:
            print(f"  ⚠ {e}")
    if text is None:
        try:
            from datasets import load_dataset
            ds = load_dataset("wikitext", "wikitext-2-raw-v1",
                              split="test", trust_remote_code=True)
            text = "\n\n".join(ds["text"])
        except Exception as e:
            print(f"  ⚠ datasets unavailable ({e}); using built-in snippet.")
            text = _SNIPPET
    enc   = tokenizer(text, return_tensors="pt")["input_ids"]
    total = enc.size(1)
    chunks = [enc[:, s:s+seq_len]
              for s in range(0, total - seq_len, seq_len)][:n]
    if not chunks:
        raise RuntimeError(f"Text too short ({total} tokens) for seq_len={seq_len}.")
    if len(chunks) < n:
        chunks = (chunks * (n // len(chunks) + 1))[:n]
    random.shuffle(chunks)
    print(f"  {len(chunks)} chunks × {seq_len} tokens.")
    return chunks


@dataclass
class Calib:
    """Offline statistics needed by all algorithms."""
    # [L, N, N] float32 — combined similarity (cos 0.5 + coact 0.3 + corr 0.2)
    sim:       Optional[torch.Tensor] = None
    # [L, N, N] float32 — conditional replacement error (similarity form, exp(-D_cond))
    cond_sim:  Optional[torch.Tensor] = None
    # [L, N]   float32 — mean output norm / mean hidden norm (skip error proxy)
    skip_err:  Optional[torch.Tensor] = None
    # [L]      float32 — layer sensitivity [0,1]
    sens:      Optional[torch.Tensor] = None
    # [L, N]   float32 — activation frequency
    act_freq:  Optional[np.ndarray]  = None
    L: int = 0; N: int = 0


@torch.no_grad()
def calibrate(model, moe_attr: str, chunks: List[torch.Tensor],
              device: str, N: int) -> Calib:
    layers = get_moe_layers(model, moe_attr)
    L, D   = len(layers), model.config.hidden_size
    top_k  = getattr(model.config, "num_experts_per_tok",
                     getattr(model.config, "top_k", 4))
    print(f"[Calibration] L={L}, N={N}, chunks={len(chunks)}")

    # ── Accumulators ─────────────────────────────────────────────────────────
    sum_out  = [torch.zeros(N, D)   for _ in range(L)]
    cnt_out  = [torch.zeros(N)      for _ in range(L)]
    coact    = [np.zeros((N, N))    for _ in range(L)]
    act_cnt  = np.zeros((N,), dtype=np.float64)  # flattened; per-layer below
    act_cnt  = [np.zeros(N)         for _ in range(L)]
    g_sum    = [np.zeros(N)         for _ in range(L)]
    g_sum2   = [np.zeros(N)         for _ in range(L)]
    g_cross  = [np.zeros((N, N))    for _ in range(L)]
    g_n      = [0] * L
    ce_sum   = [np.zeros((N, N))    for _ in range(L)]  # cond replacement error
    ce_cnt   = [np.zeros(N)         for _ in range(L)]
    norm_sum = [np.zeros(N)         for _ in range(L)]
    w_sum    = [np.zeros(N)         for _ in range(L)]
    h_norm_s = np.zeros(L); h_norm_n = np.zeros(L, dtype=np.int64)
    weight_v = np.zeros(L)   # routing weight variance proxy for sensitivity
    freq     = np.zeros((L, N), dtype=np.float32)

    # ── Hooks ─────────────────────────────────────────────────────────────────
    bufs: List[Dict] = [{} for _ in range(L)]
    hidden_bufs: List[Optional[torch.Tensor]] = [None for _ in range(L)]
    selected_bufs: List[Optional[torch.Tensor]] = [None for _ in range(L)]
    fused_experts = [
        hasattr(mm.experts, "gate_up_proj") and getattr(mm.experts.gate_up_proj, "ndim", 0) == 3
        for _, mm in layers
    ]
    hs   = []

    def _ehook(li, ei):
        def h(m, inp, out):
            bufs[li][ei] = (out[0] if isinstance(out, tuple) else out
                            ).detach().float().cpu()
        return h

    def _ghook(li):
        def h(m, inp, out):
            selected = None
            selected_weights = None
            if (
                isinstance(out, tuple)
                and len(out) >= 2
                and isinstance(out[0], torch.Tensor)
                and isinstance(out[1], torch.Tensor)
                and not out[0].dtype.is_floating_point
            ):
                # DeepSeek-V2's MoEGate returns selected ids/weights instead
                # of router logits. Reconstruct logits from the gate input so
                # correlation/similarity calibration remains available while
                # retaining the checkpoint's actual top-k decisions.
                hidden = inp[0].detach().reshape(-1, inp[0].shape[-1])
                router_logits = F.linear(
                    hidden.float(), m.weight.detach().float()
                )
                selected = out[0].detach().reshape(-1, top_k).cpu()
                selected_weights = out[1].detach().reshape(-1, top_k).float().cpu()
            else:
                router_logits = out[0] if isinstance(out, tuple) else out

            router_logits = router_logits.detach().reshape(-1, N)
            g = router_logits.float().cpu().numpy()
            T = g.shape[0]
            g_sum[li]  += g.sum(0); g_sum2[li] += (g**2).sum(0)
            g_cross[li]+= g.T @ g;  g_n[li]    += T
            w = np.exp(g - g.max(-1, keepdims=True))
            w /= w.sum(-1, keepdims=True)
            if selected is None:
                ti = np.argsort(w, -1)[:, -top_k:]
                tw = np.take_along_axis(w, ti, -1)
            else:
                ti = selected.numpy()
                tw = selected_weights.numpy()
            selected_bufs[li] = torch.tensor(ti, dtype=torch.int64)
            for t in range(T):
                for ei, we in zip(ti[t], tw[t]):
                    freq[li, ei] += 1; act_cnt[li][ei] += 1
                    w_sum[li][ei] += we
                    for ej in ti[t]: coact[li][ei, ej] += 1
            weight_v[li] += float(tw.var())
        return h

    def _mhook(li):
        def h(m, inp, out):
            hid = inp[0].detach().float()
            hidden_bufs[li] = hid.reshape(-1, hid.size(-1))
            ns = hid.reshape(-1, hid.size(-1)).norm(dim=-1)
            h_norm_s[li] += float(ns.sum()); h_norm_n[li] += int(ns.numel())
        return h

    for li, (_, mm) in enumerate(layers):
        hs.append(mm.gate.register_forward_hook(_ghook(li)))
        hs.append(mm.register_forward_hook(_mhook(li)))
        if not fused_experts[li]:
            for ei, exp in enumerate(mm.experts):
                hs.append(exp.register_forward_hook(_ehook(li, ei)))

    for chunk in tqdm(chunks, desc="  Calib forward"):
        for b in bufs: b.clear()
        try:
            model(chunk.to(device))
        except Exception as ex:
            print(f"  ⚠ {ex}"); continue
        for li, (_, mm) in enumerate(layers):
            if not fused_experts[li]:
                continue
            hid = hidden_bufs[li]
            selected = selected_bufs[li]
            if hid is None or selected is None:
                continue
            selected = selected.to(hid.device)
            for expert_id in torch.unique(selected).tolist():
                token_mask = selected.eq(int(expert_id)).any(dim=-1)
                current = hid[token_mask].to(mm.experts.gate_up_proj.dtype)
                gate, up = F.linear(current, mm.experts.gate_up_proj[int(expert_id)]).chunk(2, dim=-1)
                activated = mm.experts.act_fn(gate) * up
                expert_out = F.linear(activated, mm.experts.down_proj[int(expert_id)])
                bufs[li][int(expert_id)] = expert_out.detach().float().cpu()
        for li in range(L):
            for ei, oe in bufs[li].items():
                if oe.dim() != 2 or oe.size(0) == 0: continue
                m = oe.size(0)
                sum_out[li][ei] += oe.sum(0); cnt_out[li][ei] += m
                ns = oe.norm(dim=-1).numpy()
                norm_sum[li][ei] += float(ns.sum()); ce_cnt[li][ei] += m
                for ej, oj in bufs[li].items():
                    if ej == ei or oj.size(0) == 0: continue
                    mm2 = min(m, oj.size(0))
                    d   = (oe[:mm2] - oj[:mm2]).norm(dim=-1).numpy()
                    n   = oe[:mm2].norm(dim=-1).numpy().clip(1e-8)
                    ce_sum[li][ei, ej] += float((d / n).sum())

    for h in hs: h.remove()

    # ── Build tables ──────────────────────────────────────────────────────────
    print("  Building tables ...")
    cos_t = torch.zeros(L, N, N)
    cond  = torch.zeros(L, N, N)
    corr  = torch.zeros(L, N, N)
    coact_t = torch.zeros(L, N, N)
    skip_e  = torch.zeros(L, N)
    sens_arr= np.zeros(L)

    for li in range(L):
        mo = sum_out[li].clone()
        for ei in range(N):
            if cnt_out[li][ei] > 0: mo[ei] /= cnt_out[li][ei]
        unit = mo / mo.norm(dim=-1, keepdim=True).clamp(1e-8)
        cos_t[li] = (unit @ unit.T).clamp(-1, 1)

        ae = act_cnt[li]
        for ei in range(N):
            if ae[ei] > 0:
                coact_t[li, ei, :] = torch.tensor(
                    coact[li][ei] / ae[ei], dtype=torch.float32)
        coact_t[li].fill_diagonal_(1.0)

        n_g = g_n[li]
        if n_g > 1:
            mu = g_sum[li]/n_g; sg = (g_sum2[li]/n_g - mu**2).clip(1e-12)**0.5
            cv = g_cross[li]/n_g - np.outer(mu, mu)
            cr = np.clip(cv / np.outer(sg, sg).clip(1e-12), -1, 1)
            corr[li] = torch.tensor(cr, dtype=torch.float32)
        else:
            corr[li] = torch.eye(N)

        cos_np = cos_t[li].numpy()
        for ei in range(N):
            n = ce_cnt[li][ei]
            cprior = ((cos_np[ei] + 1.0) / 2.0).clip(0, 1)
            if n > 0:
                row = ce_sum[li][ei] / n
                sv  = np.exp(-row)
                unobs = (ce_sum[li][ei] == 0) & (np.arange(N) != ei)
                sv[unobs] = cprior[unobs]
                cond[li, ei, :] = torch.tensor(sv, dtype=torch.float32)
            else:
                cond[li, ei, :] = torch.tensor(cprior, dtype=torch.float32)
        cond[li].fill_diagonal_(1.0)

        mh = float(h_norm_s[li] / max(h_norm_n[li], 1))
        for ei in range(N):
            n = ce_cnt[li][ei]
            if n > 0:
                skip_e[li, ei] = norm_sum[li][ei] / n / max(mh, 1e-8)

        sens_arr[li] = weight_v[li] / max(len(chunks), 1)

    # Combined similarity
    lam_o, lam_c, lam_r = 0.5, 0.3, 0.2
    sim = (lam_o*cos_t + lam_c*coact_t + lam_r*corr).clamp(-1, 1)

    # Normalise sensitivity
    sv_min, sv_max = sens_arr.min(), sens_arr.max()
    sens = torch.tensor(
        1.0 - (sens_arr - sv_min) / (sv_max - sv_min + 1e-8),
        dtype=torch.float32)

    freq_norm = freq / freq.sum(1, keepdims=True).clip(1)

    print(f"  Done. cos mean={cos_t.mean():.3f}  "
          f"coact mean={coact_t.mean():.3f}")
    return Calib(sim=sim, cond_sim=cond, skip_err=skip_e,
                 sens=sens, act_freq=freq_norm, L=L, N=N)
