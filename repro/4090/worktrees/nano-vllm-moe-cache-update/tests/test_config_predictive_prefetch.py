import unittest
from types import SimpleNamespace
from unittest.mock import patch

from nanovllm.config import Config


class TestConfigPredictivePrefetch(unittest.TestCase):
    def _build_config(self, **kwargs):
        fake_hf = SimpleNamespace(max_position_embeddings=4096, num_hidden_layers=48)
        with patch("nanovllm.config.os.path.isdir", return_value=True), patch(
            "nanovllm.config.AutoConfig.from_pretrained",
            return_value=fake_hf,
        ):
            return Config(model="/fake/model", **kwargs)

    def test_legacy_is_default(self):
        cfg = self._build_config(enable_heterogeneous=True, inference_mode="spec")
        self.assertEqual(cfg.prefetch_runtime_kind, "legacy")
        # legacy must not touch the runtime mode
        self.assertEqual(cfg.prefetch_runtime_mode, "baseline_staging")

    def test_predictive_forces_segment_indexed_mode(self):
        cfg = self._build_config(
            enable_heterogeneous=True,
            inference_mode="spec",
            prefetch_runtime_kind="predictive",
        )
        self.assertEqual(cfg.prefetch_runtime_kind, "predictive")
        # predictive reuses the segment-indexed integration gates.
        self.assertEqual(cfg.prefetch_runtime_mode, "draft_segment_indexed")

    def test_predictive_param_defaults(self):
        cfg = self._build_config(enable_heterogeneous=True, inference_mode="spec")
        self.assertAlmostEqual(cfg.prefetch_verify_attention_ratio, 0.3)
        self.assertEqual(cfg.predictive_phase1_budget, 4)
        self.assertFalse(cfg.predictive_phase1_recent_verify)

    def test_dual_queue_forces_shared_segment_graph_configuration(self):
        cfg = self._build_config(
            enable_heterogeneous=True,
            inference_mode="spec",
            prefetch_runtime_kind="dual_queue",
            cpu_expert_backend="kt_direct",
            spec_verify_miss_policy="cpu",
            dual_queue_segment_size=8,
        )
        self.assertEqual(cfg.prefetch_runtime_mode, "draft_segment_indexed")
        self.assertEqual(cfg.draft_prefetch_segment_size, 8)
        self.assertEqual(cfg.verify_prefetch_segment_size, 8)
        self.assertTrue(cfg.draft_cuda_graph_enabled)
        self.assertTrue(cfg.verify_cuda_graph)
        self.assertTrue(cfg.verify_cuda_graph_kt_hybrid)

    def test_dual_queue_defaults_to_twelve_layers_per_segment(self):
        cfg = self._build_config(
            enable_heterogeneous=True,
            inference_mode="spec",
            prefetch_runtime_kind="dual_queue",
            cpu_expert_backend="kt_direct",
            spec_verify_miss_policy="cpu",
        )
        self.assertEqual(cfg.dual_queue_segment_size, 12)
        self.assertEqual(cfg.draft_prefetch_segment_size, 12)
        self.assertEqual(cfg.verify_prefetch_segment_size, 12)

    def test_invalid_kind_fails(self):
        with self.assertRaises(AssertionError):
            self._build_config(
                enable_heterogeneous=True,
                inference_mode="spec",
                prefetch_runtime_kind="fancy",
            )

    def test_target_wait_requires_cyclic_mode(self):
        with self.assertRaisesRegex(AssertionError, "target stream waits"):
            self._build_config(predictive_target_wait=True)
        cfg = self._build_config(
            enable_heterogeneous=True, inference_mode="spec", prefetch_runtime_kind="predictive",
            predictive_next_segment=True, predictive_target_wait=True)
        self.assertTrue(cfg.predictive_target_wait)
        with self.assertRaisesRegex(AssertionError, "per-ticket LUT"):
            self._build_config(
                enable_heterogeneous=True, inference_mode="spec", prefetch_runtime_kind="predictive",
                predictive_next_segment=True, predictive_target_wait=True, batch_deferred_publish=True)

    def test_invalid_attention_ratio_fails(self):
        with self.assertRaises(AssertionError):
            self._build_config(
                enable_heterogeneous=True,
                inference_mode="spec",
                prefetch_verify_attention_ratio=1.5,
            )

    def test_optional_cache_update_backends(self):
        cfg = self._build_config(deferred_weight_copy="triton", predictive_index_fast_path=True,
                                 predictive_next_segment=True, prefetch_runtime_kind="predictive",
                                 prefetch_metadata_stats_backend="numpy",
                                 predictive_admission_policy="lru_margin", predictive_admission_margin=0.25)
        self.assertEqual(cfg.deferred_weight_copy, "triton")
        self.assertEqual(cfg.prefetch_metadata_stats_backend, "numpy")
        self.assertTrue(cfg.predictive_index_fast_path)
        self.assertEqual(cfg.predictive_admission_policy, "lru_margin")
        self.assertEqual(cfg.predictive_admission_margin, 0.25)
        for kwargs in ({"deferred_weight_copy": "unknown"}, {"predictive_admission_policy": "unknown"},
                       {"prefetch_metadata_stats_backend": "unknown"},
                       {"predictive_admission_margin": -0.1}):
            with self.subTest(kwargs=kwargs), self.assertRaises(AssertionError):
                self._build_config(**kwargs)

    def test_zero_attention_ratio_fails(self):
        with self.assertRaises(AssertionError):
            self._build_config(
                enable_heterogeneous=True,
                inference_mode="spec",
                prefetch_verify_attention_ratio=0.0,
            )

    def test_frequency_tie_break_requires_supported_predictive_eviction(self):
        base = dict(enable_heterogeneous=True, inference_mode='spec',
                    prefetch_runtime_kind='predictive', cache_strategy='lru',
                    predictive_lru_frequency_tiebreak=True)
        self.assertTrue(self._build_config(**base).predictive_lru_frequency_tiebreak)
        for overrides in ({'cache_strategy': 'lfu'}, {'prefetch_runtime_kind': 'legacy'},
                          {'predictive_admission_policy': 'signal'},
                          {'draft_tpot_stop_rule': 'transfer_aware_step'}):
            with self.subTest(overrides=overrides), self.assertRaises(AssertionError):
                self._build_config(**{**base, **overrides})

    def test_negative_phase1_budget_fails(self):
        with self.assertRaises(AssertionError):
            self._build_config(
                enable_heterogeneous=True,
                inference_mode="spec",
                predictive_phase1_budget=-1,
            )

    def test_history_backfill_requires_modeled_plain_cyclic_victims(self):
        base = dict(enable_heterogeneous=True, inference_mode='spec',
                    prefetch_runtime_kind='predictive', predictive_next_segment=True,
                    predictive_history_backfill=True)
        self.assertTrue(self._build_config(**base).predictive_history_backfill)
        for overrides in ({'predictive_next_segment': False},
                          {'predictive_admission_policy': 'signal'},
                          {'predictive_admission_policy': 'lru_margin'},
                          {'transfer_aware_profile': True}):
            with self.subTest(overrides=overrides), self.assertRaises(AssertionError):
                self._build_config(**{**base, **overrides})

    def test_lazy_rank_requires_cyclic_mode(self):
        base = dict(enable_heterogeneous=True, inference_mode='spec',
                    prefetch_runtime_kind='predictive', predictive_rank_cache_lazy=True)
        with self.assertRaises(AssertionError):
            self._build_config(**base)
        self.assertTrue(self._build_config(**base, predictive_next_segment=True).predictive_rank_cache_lazy)

    def test_packed_slabs_require_packed_transfer_and_nonnegative_size(self):
        base = dict(enable_heterogeneous=True, inference_mode='spec')
        with self.assertRaises(AssertionError):
            self._build_config(**base, prefetch_packed_host_slab_experts=-1)
        with self.assertRaises(AssertionError):
            self._build_config(**base, prefetch_packed_host_slab_experts=7)
        cfg = self._build_config(**base, prefetch_packed_transfer=True, prefetch_packed_host_slab_experts=7)
        self.assertEqual(cfg.prefetch_packed_host_slab_experts, 7)

    def test_published_candidate_options_require_supported_modes(self):
        base = dict(enable_heterogeneous=True, inference_mode='spec', prefetch_runtime_kind='predictive')
        for name in ('predictive_metadata_early_publish', 'predictive_candidate_streaming'):
            with self.subTest(name=name), self.assertRaises(AssertionError):
                self._build_config(**base, **{name: True})
            self.assertTrue(getattr(self._build_config(**base, predictive_next_segment=True, **{name: True}), name))
        with self.assertRaises(AssertionError):
            self._build_config(**base, predictive_next_segment=True,
                               predictive_candidate_streaming=True, predictive_history_backfill=True)

    def test_candidate_snapshots_require_the_complete_publication_path(self):
        base = dict(enable_heterogeneous=True, inference_mode='spec', prefetch_runtime_kind='predictive',
                    predictive_next_segment=True, predictive_candidate_streaming=True,
                    predictive_rank_cache_lazy=True, predictive_metadata_early_publish=True,
                    predictive_candidate_snapshots=True)
        self.assertTrue(self._build_config(**base).predictive_candidate_snapshots)
        self.assertTrue(self._build_config(**base, predictive_snapshot_reuse_unchanged=True).predictive_snapshot_reuse_unchanged)
        self.assertTrue(self._build_config(**base, predictive_snapshot_reuse_unchanged=True,
            predictive_snapshot_incremental_order=True).predictive_snapshot_incremental_order)
        with self.assertRaisesRegex(AssertionError, "requires unchanged"):
            self._build_config(**base, predictive_snapshot_incremental_order=True)
        with self.assertRaises(AssertionError):
            self._build_config(**{**base, "predictive_candidate_snapshots": False, "predictive_snapshot_reuse_unchanged": True})
        for name in ('predictive_candidate_streaming', 'predictive_rank_cache_lazy', 'predictive_metadata_early_publish'):
            with self.subTest(name=name), self.assertRaises(AssertionError):
                self._build_config(**{**base, name: False})

    def test_history_retention_requires_cyclic_and_snapshots_reject_unmodeled_combinations(self):
        base = dict(enable_heterogeneous=True, inference_mode='spec', prefetch_runtime_kind='predictive')
        with self.assertRaises(AssertionError):
            self._build_config(**base, predictive_history_retain_residents=True)
        with self.assertRaises(AssertionError):
            self._build_config(**base, predictive_history_expire_on_observe=True)
        self.assertTrue(self._build_config(**base, predictive_next_segment=True,
            predictive_history_expire_on_observe=True).predictive_history_expire_on_observe)
        self.assertTrue(self._build_config(**base, predictive_next_segment=True,
                                          predictive_history_retain_residents=True).predictive_history_retain_residents)
        snapshots = dict(**base, predictive_next_segment=True, predictive_candidate_snapshots=True,
                         predictive_candidate_streaming=True, predictive_rank_cache_lazy=True,
                         predictive_metadata_early_publish=True)
        for overrides in ({'predictive_admission_prune': True, 'predictive_admission_policy': 'lru_margin'},
                          {'transfer_aware_profile': True}, {'draft_tpot_stop_rule': 'transfer_aware_step'}):
            with self.subTest(overrides=overrides), self.assertRaises(AssertionError):
                self._build_config(**{**snapshots, **overrides})


if __name__ == "__main__":
    unittest.main()
