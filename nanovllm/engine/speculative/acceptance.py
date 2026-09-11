from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
import os

import torch

from nanovllm.layers.sampler import filtered_sampling_probs
from nanovllm.utils.cuda_readback import readback_item, readback_list


class AcceptanceStrategy(ABC):
    def __init__(self, *, pinned_readback: bool = False):
        self.pinned_readback = pinned_readback

    @abstractmethod
    def accept(
        self,
        draft_tokens: list[int],
        verify_data: torch.Tensor | Sequence[int],
        temperature: float,
        draft_data: torch.Tensor | None = None,
        top_k: int = 0,
        top_p: float = 1.0,
    ) -> dict:
        raise NotImplementedError


def _to_verify_trace(verify_data: torch.Tensor | Sequence[int], *, pinned_readback: bool = False) -> list[int]:
    if isinstance(verify_data, torch.Tensor):
        return readback_list(verify_data.argmax(dim=-1), pinned=pinned_readback)
    return [int(x) for x in verify_data]


class GreedyAcceptance(AcceptanceStrategy):
    def accept(
        self,
        draft_tokens: list[int],
        verify_data: torch.Tensor | Sequence[int],
        temperature: float,
        draft_data: torch.Tensor | None = None,
        top_k: int = 0,
        top_p: float = 1.0,
    ) -> dict:
        _ = draft_data, top_k, top_p
        verify_argmax = _to_verify_trace(verify_data, pinned_readback=self.pinned_readback)
        num_accepted = 0
        for i, tok in enumerate(draft_tokens):
            if i >= len(verify_argmax):
                break
            if tok != verify_argmax[i]:
                break
            num_accepted += 1

        next_pos = min(num_accepted, len(verify_argmax) - 1)
        next_token = verify_argmax[next_pos]
        return {"num_accepted": num_accepted, "next_token": next_token}


def _sample_from_probs(probs: torch.Tensor, *, pinned_readback: bool = False) -> int:
    probs = probs.float()
    total = probs.sum()
    total_value = float(readback_item(total, pinned=pinned_readback))
    if not readback_item(torch.isfinite(total), pinned=pinned_readback) or total_value <= 0.0:
        return int(readback_item(torch.argmax(probs), pinned=pinned_readback))
    probs = probs / total
    return int(readback_item(torch.multinomial(probs, num_samples=1), pinned=pinned_readback))


def _temperature_probs(
    logits: torch.Tensor,
    temperature: float,
    top_k: int = 0,
    top_p: float = 1.0,
) -> torch.Tensor:
    return filtered_sampling_probs(
        logits, temperature, top_k=top_k, top_p=top_p
    )


class StandardAcceptance(AcceptanceStrategy):
    def __init__(self, threshold: float = 0.7, *, pinned_readback: bool = False):
        super().__init__(pinned_readback=pinned_readback)
        self.threshold = threshold

    def accept(
        self,
        draft_tokens: list[int],
        verify_data: torch.Tensor | Sequence[int],
        temperature: float,
        draft_data: torch.Tensor | None = None,
        top_k: int = 0,
        top_p: float = 1.0,
    ) -> dict:
        _ = draft_data, top_k, top_p
        if not isinstance(verify_data, torch.Tensor):
            trace = _to_verify_trace(verify_data, pinned_readback=self.pinned_readback)
            num_accepted = 0
            for i, tok in enumerate(draft_tokens):
                if i >= len(trace) or tok != trace[i]:
                    break
                num_accepted += 1
            next_pos = min(num_accepted, len(trace) - 1)
            next_token = trace[next_pos]
            return {
                "num_accepted": num_accepted,
                "next_token": next_token,
                "mode": "standard_deterministic_trace",
            }

        probs = torch.softmax(verify_data.float(), dim=-1)
        num_accepted = 0
        for i, tok in enumerate(draft_tokens):
            if i >= probs.size(0):
                break
            if readback_item(probs[i, tok], pinned=self.pinned_readback) < self.threshold:
                break
            num_accepted += 1

        next_pos = min(num_accepted, probs.size(0) - 1)
        next_token = int(readback_item(torch.argmax(probs[next_pos]), pinned=self.pinned_readback))
        return {
            "num_accepted": num_accepted,
            "next_token": next_token,
            "mode": "standard_deterministic_threshold",
        }


class StandardSamplingAcceptance(AcceptanceStrategy):
    """Speculative sampling accept/reject with residual resampling."""

    def accept(
        self,
        draft_tokens: list[int],
        verify_data: torch.Tensor | Sequence[int],
        temperature: float,
        draft_data: torch.Tensor | None = None,
        top_k: int = 0,
        top_p: float = 1.0,
    ) -> dict:
        if float(temperature) <= 1e-10 or not isinstance(verify_data, torch.Tensor):
            return GreedyAcceptance(pinned_readback=self.pinned_readback).accept(
                draft_tokens, verify_data, temperature, draft_data, top_k, top_p
            )

        if verify_data.dim() != 2:
            raise ValueError("verify_data must be a [positions, vocab] tensor")
        if verify_data.size(0) < 1:
            raise ValueError("verify_data must include at least the next-token position")
        target_probs = _temperature_probs(verify_data, temperature, top_k, top_p)

        if not draft_tokens:
            return {
                "num_accepted": 0,
                "next_token": _sample_from_probs(target_probs[0], pinned_readback=self.pinned_readback),
                "mode": "standard_sampling",
                "rejected": False,
                "reject_position": None,
            }

        if draft_data is None or not isinstance(draft_data, torch.Tensor):
            raise ValueError("standard_sampling speculative acceptance requires draft logits")
        if draft_data.dim() != 2:
            raise ValueError("draft_data must be a [positions, vocab] tensor")
        if draft_data.size(0) < len(draft_tokens):
            raise ValueError("draft_data must include one logits row per draft token")

        draft_probs = _temperature_probs(
            draft_data[: len(draft_tokens)], temperature, top_k, top_p
        )
        trace_probs = bool(os.getenv("NANOVLLM_ACCEPTANCE_TRACE_PROBS", "").strip())
        accept_probs_trace: list[float] | None = None
        if trace_probs:
            accept_probs_trace = []
            for i, tok in enumerate(draft_tokens):
                if i >= target_probs.size(0):
                    break
                target_p = target_probs[i, tok].clamp_min(0.0)
                draft_q = draft_probs[i, tok].clamp_min(1e-20)
                accept_prob = torch.minimum(target_p / draft_q, torch.ones_like(target_p))
                accept_probs_trace.append(float(readback_item(accept_prob, pinned=self.pinned_readback)))

        num_accepted = 0
        for i, tok in enumerate(draft_tokens):
            if i >= target_probs.size(0):
                break
            target_p = target_probs[i, tok].clamp_min(0.0)
            draft_q = draft_probs[i, tok].clamp_min(1e-20)
            accept_prob = torch.minimum(target_p / draft_q, torch.ones_like(target_p))
            if readback_item(
                torch.rand((), device=target_probs.device) > accept_prob,
                pinned=self.pinned_readback,
            ):
                residual = (target_probs[i] - draft_probs[i]).clamp_min_(0.0)
                out = {
                    "num_accepted": num_accepted,
                    "next_token": _sample_from_probs(residual, pinned_readback=self.pinned_readback),
                    "mode": "standard_sampling",
                    "rejected": True,
                    "reject_position": i,
                    "accept_prob": float(readback_item(accept_prob, pinned=self.pinned_readback)),
                }
                if accept_probs_trace is not None:
                    out["accept_probs"] = accept_probs_trace
                return out
            num_accepted += 1

        if num_accepted >= len(draft_tokens):
            next_pos = min(num_accepted, target_probs.size(0) - 1)
            out = {
                "num_accepted": num_accepted,
                "next_token": _sample_from_probs(target_probs[next_pos], pinned_readback=self.pinned_readback),
                "mode": "standard_sampling",
                "rejected": False,
                "reject_position": None,
            }
            if accept_probs_trace is not None:
                out["accept_probs"] = accept_probs_trace
            return out

        next_pos = min(num_accepted, target_probs.size(0) - 1)
        out = {
            "num_accepted": num_accepted,
            "next_token": _sample_from_probs(target_probs[next_pos], pinned_readback=self.pinned_readback),
            "mode": "standard_sampling",
            "rejected": False,
            "reject_position": None,
        }
        if accept_probs_trace is not None:
            out["accept_probs"] = accept_probs_trace
        return out


def create_acceptance_strategy(
    name: str, threshold: float = 0.7, *, pinned_readback: bool = False
) -> AcceptanceStrategy:
    normalized = name.strip().lower()
    if normalized == "greedy":
        return GreedyAcceptance(pinned_readback=pinned_readback)
    if normalized == "standard":
        return StandardAcceptance(threshold=threshold, pinned_readback=pinned_readback)
    if normalized in {"standard_sampling", "sampling", "spec_sampling"}:
        return StandardSamplingAcceptance(pinned_readback=pinned_readback)
    raise ValueError(f"Unsupported acceptance strategy: {name}")
