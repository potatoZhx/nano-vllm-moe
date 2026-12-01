from collections import defaultdict
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from nanovllm.engine.prefetch_wiring import PrefetchWiringMixin
from nanovllm.expert.metadata_stats import histogram_statistics_numpy
from nanovllm.expert.runtime_meta import LayerRuntimeMetaCPU
from test_predictive_prefetch import _build_runtime, _config, _make_cache, _meta


def runner(backend, transfer=False):
    obj = PrefetchWiringMixin()
    obj.rank = 0
    obj.profile_enabled = True
    obj.config = SimpleNamespace(prefetch_metadata_stats_backend=backend,
                                transfer_aware_profile=transfer,
                                hf_config=SimpleNamespace(num_experts_per_tok=8, num_experts=128))
    obj._profile = defaultdict(float)
    return obj


@pytest.mark.parametrize('transfer', [False, True])
@pytest.mark.parametrize('dtype', [torch.int32, torch.int64])
def test_full_statistics_match_across_partial_and_padded_histograms(transfer, dtype):
    gen = torch.Generator().manual_seed(20260912)
    refs = [runner(backend, transfer) for backend in ['torch', 'numpy']]
    for step in range(30):
        metadata = {}
        for layer in range(12):
            size = (step * 11 + layer * 7) % 129
            ids = torch.randint(0, 128, (size,), generator=gen, dtype=dtype)
            meta = LayerRuntimeMetaCPU(step, 'verify_kt_hybrid', layer, 5,
                aggregated_expert_ids=ids,
                aggregated_activation_count=torch.randint(0, 10, (size,), generator=gen, dtype=dtype),
                expert_status=torch.randint(0, 3, (128,), generator=gen, dtype=torch.int8),
                execution_activation_count=torch.randint(0, 15, (128,), generator=gen, dtype=dtype))
            # Mixed optional representations use the reference fallback.
            if layer % 4 == 0:
                meta.execution_activation_count = None
            if layer % 5 == 0:
                meta.expert_status = None
                meta.miss_count = 3.
            metadata[layer] = meta
        snapshots = []
        for obj in refs:
            obj._record_verify_metadata_profile_from_runtime_meta(metadata, mode='verify_kt_hybrid', step_id=step // 2)
            snapshots.append(({k: v for k, v in obj._profile.items() if not k.endswith('_ms')},
                              deepcopy(obj._verify_metadata_records_by_step)))
        assert snapshots[0] == snapshots[1]


def test_histogram_fallback_preserves_invalid_or_unhandled_representations():
    meta = SimpleNamespace(aggregated_expert_ids=torch.tensor([0, 2]),
                           aggregated_activation_count=torch.tensor([1, 3]),
                           expert_status=torch.tensor([2, 1, 2]))
    assert histogram_statistics_numpy(meta)[0] == (4., 2., 4., 2.)
    for field, value in [
        ('aggregated_expert_ids', torch.tensor([-1, 2])),
        ('aggregated_expert_ids', torch.tensor([0, 3])),
        ('aggregated_activation_count', torch.tensor([1., 3.])),
        ('aggregated_activation_count', torch.tensor([1])),
        ('expert_status', None),
        ('execution_activation_count', torch.tensor([1, 2])),
    ]:
        changed = deepcopy(meta)
        setattr(changed, field, value)
        assert histogram_statistics_numpy(changed) is None


def test_draft_hit_statistics_match_with_duplicate_routes():
    runtimes = [_build_runtime({layer: _make_cache() for layer in range(3)}, {},
                              _config(prefetch_metadata_stats_backend=backend))
                for backend in ['torch', 'numpy']]
    for rt in runtimes:
        for cache in rt.layer_caches.values():
            cache.expert_to_slot[0] = 0
    for step, ids in enumerate([[0, 0], [0, 1], [1, 1], [0]]):
        for rt in runtimes:
            metadata = {}
            for layer in range(3):
                metadata.update(_meta(layer, ids, step))
            rt._record_draft_m3_cache_hits(metadata, step)
        assert dict(runtimes[0]._profile) == dict(runtimes[1]._profile)
