import torch
from torch import nn


def filtered_sampling_probs(
    logits: torch.Tensor,
    temperature: float | torch.Tensor,
    *,
    top_k: int = 0,
    top_p: float = 1.0,
) -> torch.Tensor:
    """Return the exact temperature/top-k/top-p distribution over full vocab."""
    if isinstance(temperature, torch.Tensor):
        denominator = temperature.float().clamp_min(1e-10)
    else:
        denominator = max(float(temperature), 1e-10)
    scaled = logits.float() / denominator
    if int(top_k) <= 0 and float(top_p) >= 1.0:
        return torch.softmax(scaled, dim=-1)
    vocab_size = int(scaled.shape[-1])
    effective_k = vocab_size if int(top_k) <= 0 else min(int(top_k), vocab_size)
    if effective_k < vocab_size:
        values, indices = torch.topk(scaled, effective_k, dim=-1, sorted=True)
    else:
        values, indices = torch.sort(scaled, dim=-1, descending=True)
    probs = torch.softmax(values, dim=-1)
    if float(top_p) < 1.0:
        remove = probs.cumsum(dim=-1) > float(top_p)
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False
        probs = probs.masked_fill(remove, 0.0)
        probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-20)
    full = torch.zeros_like(scaled)
    full.scatter_(-1, indices, probs)
    return full


class Sampler(nn.Module):

    def __init__(self):
        super().__init__()

    @torch.compile
    def _sample_unfiltered(
        self,
        logits_fp32: torch.Tensor,
        temperatures: torch.Tensor,
        greedy_mask: torch.Tensor,
        greedy_tokens: torch.Tensor,
    ) -> torch.Tensor:
        safe_temperatures = torch.where(
            greedy_mask, torch.ones_like(temperatures), temperatures
        )
        probs = torch.softmax(
            logits_fp32.div(safe_temperatures.unsqueeze(dim=1)), dim=-1
        )
        sampled = probs.div_(
            torch.empty_like(probs).exponential_(1).clamp_min_(1e-10)
        ).argmax(dim=-1)
        return torch.where(greedy_mask, greedy_tokens, sampled)

    @torch.compile
    def _sample_unfiltered_with_entropy(
        self,
        logits_fp32: torch.Tensor,
        temperatures: torch.Tensor,
        greedy_mask: torch.Tensor,
        greedy_tokens: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample and expose entropy from the already-materialized distribution.

        Greedy rows use the raw temperature-one distribution instead of the
        degenerate temperature-zero distribution.  Sampling rows use the exact
        distribution consumed by the sampler.
        """
        safe_temperatures = torch.where(
            greedy_mask, torch.ones_like(temperatures), temperatures
        )
        probs = torch.softmax(
            logits_fp32.div(safe_temperatures.unsqueeze(dim=1)), dim=-1
        )
        entropy = -(probs * torch.log(probs.clamp_min(1e-20))).sum(dim=-1)
        sampled = probs.div_(
            torch.empty_like(probs).exponential_(1).clamp_min_(1e-10)
        ).argmax(dim=-1)
        tokens = torch.where(greedy_mask, greedy_tokens, sampled)
        return tokens, entropy

    def forward(
        self,
        logits: torch.Tensor,
        temperatures: torch.Tensor,
        top_ks: list[int] | None = None,
        top_ps: list[float] | None = None,
        *,
        return_entropy: bool = False,
    ):
        logits_fp32 = logits.float()
        greedy_mask = temperatures <= 1e-10
        greedy_tokens = logits_fp32.argmax(dim=-1)
        if (
            (top_ks is None or all(int(value) <= 0 for value in top_ks))
            and (top_ps is None or all(float(value) >= 1.0 for value in top_ps))
        ):
            if return_entropy:
                return self._sample_unfiltered_with_entropy(
                    logits_fp32, temperatures, greedy_mask, greedy_tokens
                )
            return self._sample_unfiltered(
                logits_fp32, temperatures, greedy_mask, greedy_tokens
            )
        if bool(greedy_mask.all().item()):
            if not return_entropy:
                return greedy_tokens
            probs = torch.softmax(logits_fp32, dim=-1)
            entropy = -(probs * torch.log(probs.clamp_min(1e-20))).sum(dim=-1)
            return greedy_tokens, entropy

        sampled_rows: list[torch.Tensor] = []
        entropy_rows: list[torch.Tensor] = []
        all_sampling = bool((~greedy_mask).all().item())
        for row in range(int(logits_fp32.shape[0])):
            if not all_sampling and bool(greedy_mask[row].item()):
                sampled_rows.append(greedy_tokens[row])
                if return_entropy:
                    probs = torch.softmax(logits_fp32[row], dim=-1)
                    entropy_rows.append(
                        -(probs * torch.log(probs.clamp_min(1e-20))).sum()
                    )
                continue
            top_k = 0 if top_ks is None else int(top_ks[row])
            top_p = 1.0 if top_ps is None else float(top_ps[row])
            probs = filtered_sampling_probs(
                logits_fp32[row],
                temperatures[row],
                top_k=top_k,
                top_p=top_p,
            )
            sampled_rows.append(
                probs.div(torch.empty_like(probs).exponential_().clamp_min_(1e-10)).argmax()
            )
            if return_entropy:
                entropy_rows.append(
                    -(probs * torch.log(probs.clamp_min(1e-20))).sum()
                )
        sample_tokens = torch.stack(sampled_rows)
        sample_tokens = torch.where(greedy_mask, greedy_tokens, sample_tokens)
        if return_entropy:
            return sample_tokens, torch.stack(entropy_rows)
        return sample_tokens
