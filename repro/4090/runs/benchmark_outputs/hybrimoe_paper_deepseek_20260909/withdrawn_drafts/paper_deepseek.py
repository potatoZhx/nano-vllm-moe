"""Process-local repairs/instrumentation for the separate author-method entry.

Uses author Marlin expert execution, HSS, and score cache. No changes are
installed by the legacy CPU-only benchmark. CUDA Graph is intentionally off:
Python HSS and variable expert transfers must run on every token.
"""
from collections import Counter
import torch
from . import experts as e

COUNTS = Counter()
_BaseCache = e.KExpertsCache

class PaperCache(_BaseCache):
    _instance = None

    def calc_experts(self, load_idxs, unload_idxs, org_indexes, generate, id_counts):
        # Original HSS returned positions local to separate hit/miss lists,
        # which mispaired CPU expert IDs and routing weights on mixed hits.
        cpu, gpu, _ = self.HSS(load_idxs, unload_idxs, id_counts)
        positions = dict(zip(load_idxs + unload_idxs, org_indexes))
        order = [positions[x] for x in cpu + gpu]
        COUNTS['decode_schedules' if generate else 'prefill_schedules'] += 1
        COUNTS['cpu_assignments'] += len(cpu)
        COUNTS['gpu_assignments'] += len(gpu)
        COUNTS['mixed_schedules'] += bool(cpu and gpu)
        assert set(cpu).isdisjoint(gpu) and set(cpu + gpu) == set(load_idxs + unload_idxs)
        return cpu, gpu, order

    def get_experts_weights(self, expert_idxs, layer_idx, loading_lock, prefill=False):
        self.protected = {x + layer_idx * self.expert_num_per_layer for x in expert_idxs}
        return super().get_experts_weights(expert_idxs, layer_idx, loading_lock, prefill)

    def load_expert_weights(self, expert_uid, init=False, non_blocking=True, loading_lock=None, stream=None, prefill=False):
        layer = expert_uid // self.expert_num_per_layer
        device = self.layer2device[layer]
        if not init and not prefill and not self.free_memory_slots[device][layer]:
            candidates = {x:s for x,s in self.loaded_experts_idx[device][layer].items()
                          if x not in getattr(self, 'protected', set())}
            if not candidates:
                raise RuntimeError('No unprotected expert cache slot; increase cache-size')
            victim = self.score_aware_cache.get_expert_to_unload(candidates)
            self.unload_expert_weights(victim, device, layer)
            COUNTS['score_evictions'] += 1
        COUNTS['prefetch_copies' if stream is getattr(self, 'prefetch_stream', None) and stream is not None else 'demand_or_initial_copies'] += 1
        return super().load_expert_weights(expert_uid, init, non_blocking, loading_lock, stream, prefill)

    def reset_buffer(self, layer_idx):
        # Do not use the author's speculative layer+2 whole-layer buffer fill:
        # it can overwrite slots still consumed on the compute stream.
        torch.cuda.current_stream().synchronize()
        self.buffer_slots[:] = [-1] * self.expert_num_per_layer

    def prefetch_expert(self, layer_idx):
        COUNTS['prefetch_calls'] += 1
        return super().prefetch_expert(layer_idx)


def snapshot():
    cache = e.KExpertsCache._instance
    return dict(method='author HSS + score cache + next-layer score prefetch',
                precision='GPU routed experts Marlin W4 / BF16 activations; CPU routed experts F16 / BF16 interface',
                cuda_graph=False, counts=dict(COUNTS),
                cache_size=cache.load_size if cache else None,
                prefetch_size=cache.prefetch_size if cache else None,
                fetch_hits=cache.fetch_hits if cache else 0,
                fetch_misses=cache.fetch_misses if cache else 0,
                limitations=['Author repository uses fixed HSS timing coefficients and next-layer score prefetch, not the full paper three-layer impact simulation.'])


def install():
    e.KExpertsCache = PaperCache
    original = e.KExpertsMarlin.forward
    def forward(self, *args, **kwargs):
        # Ensure previous compute finishes before any slot is overwritten.
        torch.cuda.current_stream().synchronize()
        self.cache.copy_stream.synchronize()
        self.cache.prefetch_stream.synchronize()
        self.cache.protected = set()
        COUNTS['marlin_forwards'] += 1
        result = original(self, *args, **kwargs)
        return result
    e.KExpertsMarlin.forward = forward
