"""Training-free acceptance signal for dynamic speculative draft length.

The signal combines two quantities already produced by the draft forward:

* the SVIP entropy acceptance lower-bound proxy over the *full* draft
  vocabulary, or a route-induced KL proxy for same-model self speculation; and
* the overlap between the original and rerouted sparse MoE gate distributions.

No fitted parameters, checkpoint, or offline dataset are required.  The route
overlap is specific to nano-vllm's self-speculative MoE path and discounts the
logit-only proxy when draft execution substitutes a large amount of expert
mass.  It is a risk signal rather than a mathematical bound on target-model
acceptance, so both components are exposed separately for profiling.
"""

from __future__ import annotations

import math

import numpy as np
import torch


# Bound the temporary FP32 workspace independently of vocabulary size.  At the
# default max batch size of 512 this keeps each chunk tensor near 8 MiB.
_ENTROPY_VOCAB_CHUNK = 4096
_ENTROPY_FULL_MAX_ELEMENTS = 2_000_000


class DraftModelFreeAcceptanceEstimator:
    """CUDA-graph-safe, training-free replacement for the learned predictor.

    The public methods intentionally mirror ``DraftAcceptanceFeatureExtractor``
    so ModelRunner and the draft CUDA-graph path can select either source.
    """

    def __init__(
        self,
        *,
        num_layers: int,
        top_k: int,
        max_bs: int,
        device: torch.device,
        entropy_gamma: float = 0.2,
        svip_mode: str = "entropy",
        route_kl_scale: float = 2.0,
        record_route: bool = False,
        route_discount: bool = True,
        route_floor: float = 0.5,
    ) -> None:
        self.L = int(num_layers)
        self.K = int(top_k)
        self.max_bs = int(max_bs)
        self.device = device
        self.entropy_gamma = float(entropy_gamma)
        self.svip_mode = str(svip_mode).strip().lower()
        self.route_kl_scale = float(route_kl_scale)
        self.record_route = bool(record_route or route_discount)
        self.route_discount = bool(route_discount)
        self.route_floor = float(route_floor)
        if self.L < 1 or self.K < 1 or self.max_bs < 1:
            raise ValueError("model-free acceptance dimensions must be positive")
        if self.entropy_gamma < 0.0:
            raise ValueError("model-free entropy gamma must be non-negative")
        if self.svip_mode not in {"entropy", "reroute_kl", "reroute_entropy"}:
            raise ValueError(
                "model-free SVIP mode must be entropy, reroute_kl, or "
                "reroute_entropy"
            )
        if self.route_kl_scale < 0.0:
            raise ValueError("model-free route KL scale must be non-negative")
        if not 0.0 <= self.route_floor <= 1.0:
            raise ValueError("model-free route floor must be in [0, 1]")

        f32 = torch.float32
        self.orig_w = torch.zeros(
            self.L, self.max_bs, self.K, dtype=f32, device=device
        )
        self.mod_w = torch.zeros_like(self.orig_w)
        self.orig_ids = torch.zeros(
            self.L,
            self.max_bs,
            self.K,
            dtype=torch.int64,
            device=device,
        )
        self.mod_ids = torch.zeros_like(self.orig_ids)

        self.entropy_buf = torch.zeros(
            self.max_bs, dtype=f32, device=device
        )
        self.entropy_lower_bound_buf = torch.zeros(
            self.max_bs, dtype=f32, device=device
        )
        self.route_overlap_buf = torch.ones(
            self.max_bs, dtype=f32, device=device
        )
        self.route_factor_buf = torch.ones(
            self.max_bs, dtype=f32, device=device
        )
        self.route_risk_buf = torch.zeros(
            self.max_bs, dtype=f32, device=device
        )
        self.route_kl_buf = torch.zeros(
            self.max_bs, dtype=f32, device=device
        )
        self.dynamic_c_buf = torch.zeros(
            self.max_bs, dtype=f32, device=device
        )
        self.svip_base_alpha_buf = torch.zeros(
            self.max_bs, dtype=f32, device=device
        )
        self.alpha_buf = torch.zeros(self.max_bs, dtype=f32, device=device)

        # alpha, entropy proxy, route overlap, route discount, actual entropy,
        # route risk, route-induced KL, dynamic c, and unguarded base alpha.
        # Optional original route ids used by the verify-cost estimator follow.
        self._diagnostic_width = 9
        self._output_route_offset = self._diagnostic_width
        self._output_width = self._output_route_offset + self.L * self.K
        self.output_buf = torch.zeros(
            self.max_bs, self._output_width, dtype=f32, device=device
        )
        pin = device.type == "cuda"
        self.output_host = torch.zeros(
            self.max_bs,
            self._output_width,
            dtype=f32,
            device="cpu",
            pin_memory=pin,
        )
        self._output_host_array = self.output_host.numpy()
        self._last_diagnostics: dict[str, list[float]] = {}
        self.original_route_readback_enabled = False
        # Let ModelRunner reuse the probability distribution already computed
        # by Sampler instead of launching a second full-vocabulary softmax.
        self.consume_sampler_entropy = True
        self.enabled = True

    def attach(self, model) -> None:
        if not self.record_route:
            # Entropy-only mode needs no per-layer route copies inside every
            # draft graph.  This is the lowest-overhead deployment path.
            return
        if not hasattr(model, "set_draft_feature_recorder"):
            raise AttributeError("model does not support set_draft_feature_recorder")
        moe_layers = model.set_draft_feature_recorder(self)
        if isinstance(moe_layers, int) and moe_layers != self.L:
            raise ValueError(
                f"model-free acceptance expects num_layers={self.L} MoE blocks, "
                f"but the model has {moe_layers}"
            )

    def record_layer(
        self,
        layer_idx: int,
        original_experts: torch.Tensor,
        original_weights: torch.Tensor,
        modified_experts: torch.Tensor,
        modified_weights: torch.Tensor,
    ) -> None:
        """Capture the two sparse gate distributions for one MoE layer."""
        if not (0 <= layer_idx < self.L):
            return
        bs = min(int(original_experts.size(0)), self.max_bs)
        if bs <= 0:
            return
        self.orig_ids[layer_idx, :bs].copy_(original_experts[:bs])
        self.mod_ids[layer_idx, :bs].copy_(modified_experts[:bs])
        self.orig_w[layer_idx, :bs].copy_(original_weights[:bs])
        self.mod_w[layer_idx, :bs].copy_(modified_weights[:bs])

    def set_token_features_from_logits(self, logits: torch.Tensor) -> None:
        """Compute ``max(0, 1 - sqrt(gamma * H(q)))`` over full-vocab q.

        The learned predictor normalizes only its top-32 logit feature.  That is
        unsuitable as a conservative model-free signal because it discards the
        probability tail.  Here entropy is computed over the full vocabulary,
        but in chunks so a large graph batch does not materialize two full-size
        FP32 softmax tensors.
        """
        bs = min(int(logits.size(0)), self.max_bs)
        if bs <= 0:
            return
        token_logits = logits[:bs]
        if token_logits.numel() <= _ENTROPY_FULL_MAX_ELEMENTS:
            # The common online path has a small sequence batch.  A fused full
            # softmax is faster there and its temporary workspace is bounded by
            # the element threshold above.
            values = token_logits.float()
            probs = torch.softmax(values, dim=-1)
            entropy = -(probs * torch.log(probs.clamp_min(1e-20))).sum(dim=-1)
        else:
            max_value = token_logits.amax(dim=-1).float()
            partition = torch.zeros(
                bs, dtype=torch.float32, device=logits.device
            )
            first_moment = torch.zeros_like(partition)
            for start in range(
                0, int(token_logits.size(-1)), _ENTROPY_VOCAB_CHUNK
            ):
                shifted = (
                    token_logits[
                        :, start : start + _ENTROPY_VOCAB_CHUNK
                    ].float()
                    - max_value[:, None]
                )
                weights = shifted.exp()
                partition.add_(weights.sum(dim=-1))
                first_moment.add_((weights * shifted).sum(dim=-1))

            # With s_i = z_i - max(z), H(softmax(z)) = log(sum(exp(s_i)))
            # - sum(exp(s_i) * s_i) / sum(exp(s_i)).
            entropy = (
                partition.log()
                - first_moment / partition.clamp_min(1e-20)
            )
        self.set_entropy_from_sampler(entropy)

    def set_entropy_from_sampler(self, entropy: torch.Tensor) -> None:
        """Stage sampler entropy into the graph-static model-free buffer."""
        bs = min(int(entropy.numel()), self.max_bs)
        if bs <= 0:
            return
        values = entropy[:bs].float().clamp_min(0.0)
        self.entropy_buf[:bs].copy_(values)
        lower = 1.0 - torch.sqrt(values * self.entropy_gamma)
        self.entropy_lower_bound_buf[:bs].copy_(lower.clamp(0.0, 1.0))

    def _route_overlap(self, bs: int) -> torch.Tensor:
        """Return mean sparse-distribution overlap ``sum_e min(p_e, q_e)``.

        Expert ids are matched explicitly, so a harmless reordering of top-k
        routes has overlap one.  Both inputs are normalized defensively because
        reroute policies may zero and then renormalize selected routes.
        """
        ow = self.orig_w[:, :bs, :].clamp_min(0.0)
        mw = self.mod_w[:, :bs, :].clamp_min(0.0)
        ow = ow / ow.sum(dim=-1, keepdim=True).clamp_min(1e-20)
        mw = mw / mw.sum(dim=-1, keepdim=True).clamp_min(1e-20)
        matches = self.orig_ids[:, :bs, :, None].eq(
            self.mod_ids[:, :bs, None, :]
        )
        common = torch.minimum(ow[..., None], mw[..., None, :])
        per_layer = (common * matches.to(common.dtype)).sum(dim=(-2, -1))
        return per_layer.clamp(0.0, 1.0).mean(dim=0)

    def run_predictor(self, bs: int, hidden: torch.Tensor) -> None:
        """Captured tail body; ``hidden`` is unused but keeps interface parity."""
        _ = hidden
        bs = min(int(bs), self.max_bs)
        if self.record_route:
            overlap = self._route_overlap(bs)
            self.route_overlap_buf[:bs].copy_(overlap)
        else:
            overlap = torch.ones_like(self.route_overlap_buf[:bs])
            self.route_overlap_buf[:bs].fill_(1.0)

        route_risk = (1.0 - overlap).clamp(0.0, 1.0)
        self.route_risk_buf[:bs].copy_(route_risk)
        if self.svip_mode == "reroute_kl":
            # Draft and target share all model parameters in this self-spec
            # path. Approximate the KL introduced by expert rerouting as a
            # quadratic of sparse-route TV, then apply SVIP's Pinsker bound.
            # scale=2 makes the base alpha equal mean route overlap.
            route_kl = self.route_kl_scale * route_risk.square()
            dynamic_c = route_kl / (
                2.0 * self.entropy_buf[:bs].clamp_min(1e-6)
            )
            base_alpha = 1.0 - torch.sqrt(0.5 * route_kl)
        elif self.svip_mode == "reroute_entropy":
            # Keep SVIP entropy as the output-distribution sensitivity, but
            # replace its global c with a token-local reroute coefficient.
            # This preserves the same-model zero point: no reroute => c=0.
            dynamic_c = self.route_kl_scale * route_risk
            route_kl = 2.0 * dynamic_c * self.entropy_buf[:bs]
            base_alpha = 1.0 - torch.sqrt(
                dynamic_c * self.entropy_buf[:bs]
            )
        else:
            route_kl = torch.zeros_like(route_risk)
            dynamic_c = torch.full_like(route_risk, self.entropy_gamma)
            base_alpha = self.entropy_lower_bound_buf[:bs]
        self.route_kl_buf[:bs].copy_(route_kl)
        self.dynamic_c_buf[:bs].copy_(dynamic_c)
        self.svip_base_alpha_buf[:bs].copy_(base_alpha.clamp(0.0, 1.0))

        alpha = self.svip_base_alpha_buf[:bs]
        if self.route_discount:
            # Typical rerouting overlap should not be paid twice: entropy
            # already reflects the resulting draft distribution.  Treat route
            # overlap as an anomaly guard and discount only below the floor.
            route_factor = (
                overlap / self.route_floor
                if self.route_floor > 0.0
                else torch.ones_like(overlap)
            ).clamp(0.0, 1.0)
            self.route_factor_buf[:bs].copy_(route_factor)
            alpha = alpha * route_factor
        else:
            self.route_factor_buf[:bs].fill_(1.0)
        self.alpha_buf[:bs].copy_(alpha.clamp(0.0, 1.0))
        self._pack_outputs(bs)

    def _pack_outputs(self, bs: int) -> None:
        self.output_buf[:bs, 0].copy_(self.alpha_buf[:bs])
        self.output_buf[:bs, 1].copy_(self.entropy_lower_bound_buf[:bs])
        self.output_buf[:bs, 2].copy_(self.route_overlap_buf[:bs])
        self.output_buf[:bs, 3].copy_(self.route_factor_buf[:bs])
        self.output_buf[:bs, 4].copy_(self.entropy_buf[:bs])
        self.output_buf[:bs, 5].copy_(self.route_risk_buf[:bs])
        self.output_buf[:bs, 6].copy_(self.route_kl_buf[:bs])
        self.output_buf[:bs, 7].copy_(self.dynamic_c_buf[:bs])
        self.output_buf[:bs, 8].copy_(self.svip_base_alpha_buf[:bs])
        if self.original_route_readback_enabled:
            self.output_buf[:bs, self._output_route_offset :].copy_(
                self.orig_ids[:, :bs, :]
                .permute(1, 0, 2)
                .reshape(bs, self.L * self.K)
            )

    def write_state_in(self, seqs) -> None:
        """Compatibility no-op: this estimator has no recurrent learned state."""
        _ = seqs

    def read_outputs(
        self,
        seqs,
        *,
        include_original_routes: bool = False,
    ) -> list[float] | tuple[list[float], np.ndarray]:
        bs = min(len(seqs), self.max_bs)
        if bs <= 0:
            self._last_diagnostics = {
                "acceptance_model_free_entropy_lower_bound": [],
                "acceptance_model_free_route_overlap": [],
                "acceptance_model_free_route_factor": [],
                "acceptance_model_free_entropy": [],
                "acceptance_model_free_route_risk": [],
                "acceptance_model_free_route_kl": [],
                "acceptance_model_free_dynamic_c": [],
                "acceptance_model_free_svip_base_alpha": [],
            }
            empty_routes = np.empty((self.L, 0, self.K), dtype=np.float32)
            return ([], empty_routes) if include_original_routes else []
        if include_original_routes and not self.original_route_readback_enabled:
            raise RuntimeError("original route readback was not enabled before graph capture")
        width = self._output_width if include_original_routes else self._diagnostic_width
        self.output_host[:bs, :width].copy_(
            self.output_buf[:bs, :width], non_blocking=False
        )
        packed = self._output_host_array[:bs]
        alphas = [float(value) for value in packed[:, 0]]
        self._last_diagnostics = {
            "acceptance_model_free_entropy_lower_bound": [
                float(value) for value in packed[:, 1]
            ],
            "acceptance_model_free_route_overlap": [
                float(value) for value in packed[:, 2]
            ],
            "acceptance_model_free_route_factor": [
                float(value) for value in packed[:, 3]
            ],
            "acceptance_model_free_entropy": [
                float(value) for value in packed[:, 4]
            ],
            "acceptance_model_free_route_risk": [
                float(value) for value in packed[:, 5]
            ],
            "acceptance_model_free_route_kl": [
                float(value) for value in packed[:, 6]
            ],
            "acceptance_model_free_dynamic_c": [
                float(value) for value in packed[:, 7]
            ],
            "acceptance_model_free_svip_base_alpha": [
                float(value) for value in packed[:, 8]
            ],
        }
        if not include_original_routes:
            return alphas
        routes = (
            packed[:, self._output_route_offset :]
            .reshape(bs, self.L, self.K)
            .transpose(1, 0, 2)
        )
        return alphas, routes

    def get_last_diagnostics(self) -> dict[str, list[float]]:
        return {
            key: list(values) for key, values in self._last_diagnostics.items()
        }

    def forget(self, seq_ids) -> None:
        _ = seq_ids


def svip_entropy_lower_bound(entropy: float, gamma: float = 0.2) -> float:
    """SVIP Equation 6 scalar reference for tests and offline analysis."""
    return min(1.0, max(0.0, 1.0 - math.sqrt(max(0.0, gamma * entropy))))


def adaedl_entropy_lower_bound(entropy: float, gamma: float = 0.2) -> float:
    """Backward-compatible alias for the entropy lower-bound helper."""
    return svip_entropy_lower_bound(entropy, gamma)
