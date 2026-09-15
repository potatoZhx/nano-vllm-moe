import unittest
from unittest.mock import patch

import torch

from nanovllm.engine.model_runner import (
    _create_gpu_fallback_staging_workspace,
    _gpu_fallback_runtime_reserve_bytes,
    _kv_cache_block_budget,
    _prefetch_runtime_reserve_bytes,
)
from nanovllm.layers.fuse_moe.heterogeneous import GpuFallbackStagingWorkspace
from nanovllm.layers.fuse_moe.heterogeneous import _compute_gpu_fallback_outputs
from nanovllm.layers.activation import SiluAndMul
from nanovllm.expert.cpu_weights import NumaShardedExpertTensor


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


class TestPrefetchRuntimeReserve(unittest.TestCase):
    def setUp(self):
        self.pool = {
            1: {
                0: {
                    "gate_up": torch.empty((12, 5), dtype=torch.bfloat16),
                    "down": torch.empty((5, 6), dtype=torch.bfloat16),
                },
                1: {
                    "gate_up": torch.empty((20, 5), dtype=torch.bfloat16),
                    "down": torch.empty((5, 10), dtype=torch.bfloat16),
                },
            },
            2: {
                0: {
                    "gate_up": torch.empty((20, 5), dtype=torch.bfloat16),
                    "down": torch.empty((5, 10), dtype=torch.bfloat16),
                }
            },
        }

    def test_zero_staging_reserves_one_private_expert_per_inflight_ticket(self):
        reserve = _prefetch_runtime_reserve_bytes(
            self.pool,
            prefetch_enabled=True,
            staging_slots_per_layer=0,
            max_inflight=2,
        )

        self.assertEqual(reserve, 2 * (20 * 5 + 5 * 10) * 2)

    def test_reserve_is_bounded_by_loaded_experts(self):
        reserve = _prefetch_runtime_reserve_bytes(
            self.pool,
            prefetch_enabled=True,
            staging_slots_per_layer=0,
            max_inflight=20,
        )

        self.assertEqual(reserve, 3 * (20 * 5 + 5 * 10) * 2)

    def test_disabled_or_preallocated_staging_needs_no_runtime_reserve(self):
        for enabled, staging in ((False, 0), (True, 1)):
            with self.subTest(enabled=enabled, staging=staging):
                reserve = _prefetch_runtime_reserve_bytes(
                    self.pool,
                    prefetch_enabled=enabled,
                    staging_slots_per_layer=staging,
                    max_inflight=2,
                )
                self.assertEqual(reserve, 0)

    def test_all_segment_safe_writes_need_no_private_runtime_reserve(self):
        reserve = _prefetch_runtime_reserve_bytes(
            self.pool,
            prefetch_enabled=True,
            staging_slots_per_layer=0,
            max_inflight=2,
            segment_direct_active_mode="all",
        )

        self.assertEqual(reserve, 0)

    def test_sizes_reserve_from_numa_sharded_expert(self):
        gate = (torch.empty((2, 5), dtype=torch.bfloat16),) * 2
        up = (torch.empty((2, 5), dtype=torch.bfloat16),) * 2
        down = (torch.empty((5, 2), dtype=torch.bfloat16),) * 2
        pool = {
            1: {
                0: {
                    "gate_up": NumaShardedExpertTensor(
                        kind="gate_up", gate_shards=gate, up_shards=up
                    ),
                    "down": NumaShardedExpertTensor(
                        kind="down", down_shards=down
                    ),
                }
            }
        }

        reserve = _gpu_fallback_runtime_reserve_bytes(
            pool,
            cpu_expert_execution_enabled=True,
            gpu_fallback_workspace=None,
        )

        self.assertEqual(reserve, (8 * 5 + 5 * 4) * 2)

    def test_staging_workspace_uses_largest_tensor_shapes(self):
        pool = {
            1: self.pool[1],
            2: {
                0: {
                    "gate_up": torch.empty((20, 7), dtype=torch.bfloat16),
                    "down": torch.empty((7, 10), dtype=torch.bfloat16),
                }
            },
        }
        config = type("Config", (), {"torch_dtype": torch.bfloat16})()
        original_empty = torch.empty

        def empty_on_cpu(*args, **kwargs):
            kwargs["device"] = "cpu"
            return original_empty(*args, **kwargs)

        with patch("torch.empty", side_effect=empty_on_cpu):
            workspace = _create_gpu_fallback_staging_workspace(pool, config)

        self.assertIsInstance(workspace, GpuFallbackStagingWorkspace)
        self.assertEqual(tuple(workspace.gate_up.shape), (20, 7))
        self.assertEqual(tuple(workspace.down.shape), (7, 10))

    def test_staging_workspace_matches_allocating_legacy_path(self):
        torch.manual_seed(7)
        hidden_size = 4
        intermediate_size = 3
        pool = {
            expert: {
                "gate_up": torch.randn(
                    intermediate_size * 2,
                    hidden_size,
                ),
                "down": torch.randn(hidden_size, intermediate_size),
            }
            for expert in range(3)
        }
        hidden_states = torch.randn(3, hidden_size)
        flat_weights = torch.tensor([0.7, 0.3, 0.4, 0.6, 0.2, 0.8])
        flat_selected = torch.tensor([0, 1, 1, 0, 2, 1])
        cpu_indices = torch.tensor([0, 2, 4, 5])
        args = {
            "hidden_states": hidden_states,
            "flat_weights": flat_weights,
            "top_k": 2,
            "cpu_indices": cpu_indices,
            "flat_selected_original": flat_selected,
            "cpu_expert_pool": pool,
            "act_fn": SiluAndMul(),
        }

        expected, _, _ = _compute_gpu_fallback_outputs(**args)
        workspace = GpuFallbackStagingWorkspace(
            gate_up_shape=(intermediate_size * 2, hidden_size),
            down_shape=(hidden_size, intermediate_size),
            device=torch.device("cpu"),
            dtype=torch.float32,
        )
        actual, _, _ = _compute_gpu_fallback_outputs(
            **args,
            gpu_fallback_workspace=workspace,
        )

        torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)

    def test_staging_workspace_accepts_numa_sharded_weights(self):
        gate = tuple(torch.full((2, 3), value) for value in (1.0, 2.0))
        up = tuple(torch.full((2, 3), value) for value in (3.0, 4.0))
        down = tuple(torch.full((3, 2), value) for value in (5.0, 6.0))
        params = {
            "gate_up": NumaShardedExpertTensor(
                kind="gate_up", gate_shards=gate, up_shards=up
            ),
            "down": NumaShardedExpertTensor(kind="down", down_shards=down),
        }
        config = type("Config", (), {"torch_dtype": torch.float32})()
        pool = {1: {0: params}}
        original_empty = torch.empty

        def empty_on_cpu(*args, **kwargs):
            kwargs["device"] = "cpu"
            return original_empty(*args, **kwargs)

        with patch("torch.empty", side_effect=empty_on_cpu):
            workspace = _create_gpu_fallback_staging_workspace(pool, config)

        self.assertIsInstance(workspace, GpuFallbackStagingWorkspace)
        staged_gate_up, staged_down = workspace.stage(params)
        torch.testing.assert_close(staged_gate_up, params["gate_up"].materialize())
        torch.testing.assert_close(staged_down, params["down"].materialize())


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

    def test_preallocated_guard_rounds_separately_from_runtime(self):
        usable, raw, reserved = _kv_cache_block_budget(
            available_bytes=8 * 80 + 20,
            block_bytes=80,
            runtime_reserve_bytes=12,
            preallocated_guard_bytes=12,
        )

        self.assertEqual((usable, raw, reserved), (6, 8, 2))

    def test_budget_never_becomes_negative(self):
        usable, raw, reserved = _kv_cache_block_budget(
            available_bytes=40,
            block_bytes=80,
            runtime_reserve_bytes=160,
        )

        self.assertEqual((usable, raw, reserved), (0, 0, 2))


if __name__ == "__main__":
    unittest.main()
