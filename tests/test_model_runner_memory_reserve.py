import unittest

import torch

from nanovllm.engine.model_runner import (
    _gpu_fallback_runtime_reserve_bytes,
    _kv_cache_block_budget,
)


class TestGpuFallbackRuntimeReserve(unittest.TestCase):
    def setUp(self):
        self.pool = {
            3: {
                7: {
                    "gate_up": torch.empty((12, 5), dtype=torch.bfloat16),
                    "down": torch.empty((5, 6), dtype=torch.bfloat16),
                }
            }
        }

    def test_sizes_reserve_from_loaded_expert_shape_and_dtype(self):
        reserve = _gpu_fallback_runtime_reserve_bytes(
            self.pool,
            cpu_expert_execution_enabled=True,
            gpu_fallback_workspace=None,
        )

        self.assertEqual(reserve, (12 * 5 + 5 * 6) * 2)

    def test_no_reserve_without_cpu_execution(self):
        reserve = _gpu_fallback_runtime_reserve_bytes(
            self.pool,
            cpu_expert_execution_enabled=False,
            gpu_fallback_workspace=None,
        )

        self.assertEqual(reserve, 0)

    def test_no_duplicate_reserve_with_persistent_workspace(self):
        reserve = _gpu_fallback_runtime_reserve_bytes(
            self.pool,
            cpu_expert_execution_enabled=True,
            gpu_fallback_workspace=object(),
        )

        self.assertEqual(reserve, 0)

    def test_skips_incomplete_pool_entries(self):
        pool = {
            1: {0: {"packed": object()}},
            2: self.pool[3],
        }

        reserve = _gpu_fallback_runtime_reserve_bytes(
            pool,
            cpu_expert_execution_enabled=True,
            gpu_fallback_workspace=None,
        )

        self.assertEqual(reserve, (12 * 5 + 5 * 6) * 2)

    def test_uses_largest_loaded_expert(self):
        pool = {
            1: self.pool[3],
            2: {
                0: {
                    "gate_up": torch.empty((20, 5), dtype=torch.bfloat16),
                    "down": torch.empty((5, 10), dtype=torch.bfloat16),
                }
            },
        }

        reserve = _gpu_fallback_runtime_reserve_bytes(
            pool,
            cpu_expert_execution_enabled=True,
            gpu_fallback_workspace=None,
        )

        self.assertEqual(reserve, (20 * 5 + 5 * 10) * 2)


class TestKvCacheBlockBudget(unittest.TestCase):
    def test_reserve_releases_at_least_one_whole_block(self):
        usable, raw, reserved = _kv_cache_block_budget(
            available_bytes=5 * 80 + 20,
            block_bytes=80,
            runtime_reserve_bytes=12,
        )

        self.assertEqual((usable, raw, reserved), (4, 5, 1))

    def test_reserve_rounds_up_multiple_blocks(self):
        usable, raw, reserved = _kv_cache_block_budget(
            available_bytes=8 * 80,
            block_bytes=80,
            runtime_reserve_bytes=81,
        )

        self.assertEqual((usable, raw, reserved), (6, 8, 2))

    def test_zero_reserve_preserves_legacy_budget(self):
        usable, raw, reserved = _kv_cache_block_budget(
            available_bytes=5 * 80 + 79,
            block_bytes=80,
            runtime_reserve_bytes=0,
        )

        self.assertEqual((usable, raw, reserved), (5, 5, 0))

    def test_budget_never_becomes_negative(self):
        usable, raw, reserved = _kv_cache_block_budget(
            available_bytes=40,
            block_bytes=80,
            runtime_reserve_bytes=160,
        )

        self.assertEqual((usable, raw, reserved), (0, 0, 2))


if __name__ == "__main__":
    unittest.main()
