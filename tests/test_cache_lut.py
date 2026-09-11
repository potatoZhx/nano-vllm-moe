import unittest

import torch

from nanovllm.expert.cache import LayerExpertCache
from nanovllm.expert.cache_lut import (
    commit_cache_slot,
    unmap_cache_slot,
    warmup_cache_lut_kernels,
)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
class TestFusedCacheLut(unittest.TestCase):
    def test_dynamic_indices_preserve_mapping_semantics(self):
        device = torch.device("cuda")
        warmup_cache_lut_kernels(device)
        expert_to_slot = torch.full(
            (16,), -1, dtype=torch.int64, device=device
        )
        slot_to_expert = torch.full(
            (8,), -1, dtype=torch.int64, device=device
        )
        cached_mask = torch.zeros(
            (16,), dtype=torch.bool, device=device
        )

        commit_cache_slot(
            expert_to_slot,
            slot_to_expert,
            cached_mask,
            previous_expert=-1,
            expert_idx=7,
            slot_idx=4,
            evict_previous=False,
        )
        commit_cache_slot(
            expert_to_slot,
            slot_to_expert,
            cached_mask,
            previous_expert=7,
            expert_idx=11,
            slot_idx=4,
            evict_previous=True,
        )
        torch.cuda.synchronize()
        self.assertEqual(int(expert_to_slot[7]), -1)
        self.assertEqual(int(expert_to_slot[11]), 4)
        self.assertEqual(int(slot_to_expert[4]), 11)
        self.assertFalse(bool(cached_mask[7]))
        self.assertTrue(bool(cached_mask[11]))

        unmap_cache_slot(
            expert_to_slot,
            slot_to_expert,
            cached_mask,
            previous_expert=11,
            slot_idx=4,
        )
        torch.cuda.synchronize()
        self.assertEqual(int(expert_to_slot[11]), -1)
        self.assertEqual(int(slot_to_expert[4]), -1)
        self.assertFalse(bool(cached_mask[11]))

    def test_layer_cache_deferred_and_eager_lifecycles(self):
        device = torch.device("cuda")
        warmup_cache_lut_kernels(device)
        cache = LayerExpertCache(
            num_experts=16,
            slots_per_layer=2,
            gate_up_shape=(2, 2),
            down_shape=(2, 2),
            device=device,
            dtype=torch.float32,
            fused_lut_updates=True,
        )
        weights = torch.ones((2, 2), device=device)
        cache.put_to_slot(0, 2, weights, weights)

        deferred = cache.reserve_active_slot_for_prefetch_deferred(0, 0, 9)
        self.assertIsNotNone(deferred)
        cache.begin_async_put_to_active(deferred, weights, weights, None).synchronize()
        self.assertIsNotNone(cache.commit_deferred_active_prefetch(deferred))
        torch.cuda.synchronize()
        self.assertEqual(cache.expert_to_slot_lut[[2, 9]].tolist(), [-1, 0])
        self.assertEqual(cache.slot_to_expert_lut[0].item(), 9)
        self.assertEqual(cache.cached_expert_mask[[2, 9]].tolist(), [False, True])

        eager = cache.reserve_active_slot_for_prefetch(0, 0, 7)
        self.assertIsNotNone(eager)
        torch.cuda.synchronize()
        self.assertEqual(cache.expert_to_slot_lut[9].item(), -1)
        self.assertEqual(cache.slot_to_expert_lut[0].item(), -1)
        self.assertFalse(cache.cached_expert_mask[9].item())

        cache.begin_async_put_to_active(eager, weights, weights, None).synchronize()
        self.assertIsNotNone(cache.commit_active_prefetch(eager))
        torch.cuda.synchronize()
        self.assertEqual(cache.expert_to_slot_lut[7].item(), 0)
        self.assertEqual(cache.slot_to_expert_lut[0].item(), 7)
        self.assertTrue(cache.cached_expert_mask[7].item())
