"""Packed transfer preserves weight bits, cache publication and storage leases."""
from types import SimpleNamespace

import pytest
import torch

from nanovllm.expert.cache import LayerExpertCache
from nanovllm.expert.cpu_weights import CpuExpertWeights, CpuExpertSlabPacker, pack_cpu_expert_weights
from nanovllm.expert.prefetcher.base import PrefetchRuntime


@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float16, torch.float32])
def test_packed_cpu_views_own_exact_weight_bits(dtype):
    bits = torch.int16 if dtype != torch.float32 else torch.int32
    gate = torch.randint(-32768, 32767, (6, 7), dtype=bits).view(dtype)
    down = torch.randint(-32768, 32767, (7, 3), dtype=bits).view(dtype)
    packed = pack_cpu_expert_weights(2, gate, down, pin_memory=False)
    assert torch.equal(packed.gate_up.view(bits), gate.view(bits))
    assert torch.equal(packed.down.view(bits), down.view(bits))
    assert packed.flat.untyped_storage().nbytes() == (gate.numel() + down.numel()) * gate.element_size()
    with pytest.raises(ValueError, match='adjacent'):
        CpuExpertWeights(2, gate, down, dtype, packed.flat).validate()


def test_loader_stores_one_packed_allocation_and_matching_pool_views(tmp_path):
    from safetensors.torch import save_file
    from nanovllm.utils.heterogeneous_loader import HeterogeneousModelLoader
    gate, up, down = torch.ones(3, 7), torch.full((3, 7), 2.), torch.full((7, 3), 3.)
    prefix = 'model.layers.0.mlp.experts.0.'
    save_file({prefix+'gate_proj.weight': gate, prefix+'up_proj.weight': up,
               prefix+'down_proj.weight': down}, tmp_path/'weights.safetensors')
    loader = HeterogeneousModelLoader(SimpleNamespace(
        hf_config=SimpleNamespace(torch_dtype=torch.float32), cpu_expert_pin_memory=False,
        prefetch_packed_transfer=True))
    weights = loader._load_expert_weights_to_cpu(str(tmp_path))[0][0]
    assert weights['gate_up'] is weights['packed'].gate_up
    assert weights['down'] is weights['packed'].down
    assert torch.equal(weights['gate_up'], torch.cat((gate, up)))
    assert torch.equal(weights['down'], down)
    weights['packed'].validate()


@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float16, torch.float32])
def test_slab_rollover_preserves_disjoint_views_after_packer_is_destroyed(dtype):
    packer = CpuExpertSlabPacker(7, pin_memory=False)
    bits = torch.int16 if dtype != torch.float32 else torch.int32
    originals, packed = [], []
    for expert in range(16):
        gate = torch.randint(-32768, 32767, (6, 7), dtype=bits).view(dtype)
        down = torch.randint(-32768, 32767, (7, 3), dtype=bits).view(dtype)
        originals.append((gate.clone(), down.clone()))
        packed.append(packer.pack(expert, gate, down))
    del packer
    assert len({p.flat.untyped_storage().data_ptr() for p in packed}) == 3
    assert packed[1].flat.storage_offset() == 63
    for source, (gate, down) in zip(packed, originals):
        source.validate()
        assert torch.equal(source.gate_up.view(bits), gate.view(bits))
        assert torch.equal(source.down.view(bits), down.view(bits))


def test_slab_restarts_for_shape_or_dtype_changes_and_rejects_wrong_flat_buffer():
    packer = CpuExpertSlabPacker(7, pin_memory=False)
    rows = [packer.pack(i, torch.ones(g, dtype=dtype), torch.ones(d, dtype=dtype))
            for i, (g, d, dtype) in enumerate([(3, 4, torch.float32), (4, 5, torch.float32), (4, 5, torch.bfloat16)])]
    assert len({row.flat.untyped_storage().data_ptr() for row in rows}) == 3
    with pytest.raises(ValueError, match='positive'):
        CpuExpertSlabPacker(0, pin_memory=False)
    with pytest.raises(ValueError, match='flat_buffer'):
        pack_cpu_expert_weights(0, torch.ones(3), torch.ones(4), pin_memory=False, flat_buffer=torch.empty(6))


def test_loader_groups_slab_storage_across_experts_and_layers(tmp_path):
    from safetensors.torch import save_file
    from nanovllm.utils.heterogeneous_loader import HeterogeneousModelLoader
    tensors = {}
    for layer in range(2):
        for expert in range(4):
            prefix = f'model.layers.{layer}.mlp.experts.{expert}.'
            for part in ('gate', 'up', 'down'):
                tensors[prefix+part+'_proj.weight'] = torch.full((3, 3), float(layer*4+expert))
    save_file(tensors, tmp_path/'weights.safetensors')
    loader = HeterogeneousModelLoader(SimpleNamespace(
        hf_config=SimpleNamespace(torch_dtype=torch.float32), cpu_expert_pin_memory=False,
        prefetch_packed_transfer=True, prefetch_packed_host_slab_experts=7))
    pool = loader._load_expert_weights_to_cpu(str(tmp_path))
    pointers = set()
    for layer, experts in pool.items():
        for expert, weights in experts.items():
            assert torch.equal(weights['gate_up'], torch.full((6, 3), float(layer*4+expert)))
            assert torch.equal(weights['down'], torch.full((3, 3), float(layer*4+expert)))
            weights['packed'].validate()
            pointers.add(weights['packed'].flat.untyped_storage().data_ptr())
    assert len(pointers) == 2


def test_legacy_staging_publication_uses_packed_source():
    cache = LayerExpertCache(4, 2, (6, 7), (7, 3), torch.device('cpu'), torch.float32,
                             staging_slots_per_layer=2, enable_prefetch=True, prefetch_packed_transfer=True)
    source = pack_cpu_expert_weights(1, torch.full((6, 7), 3.), torch.full((7, 3), 7.), pin_memory=False)
    reservation = cache.reserve_staging_slot(1)
    cache.begin_async_put_to_staging(reservation, source.gate_up, source.down, None, packed_cpu=source.flat)
    assert cache.mark_staging_ready(reservation)
    published = cache.publish_ready_staging_to_active(reservation, 0, None)
    cache.commit_published_expert(published)
    assert torch.equal(cache.gate_up_buffer[0], source.gate_up)
    assert torch.equal(cache.down_buffer[0], source.down)
    assert cache.is_cached_cpu(1)


@pytest.mark.parametrize('staging', [0, 2])
@pytest.mark.parametrize('packed_source', [False, True])
def test_cpu_packed_staging_and_private_storage(staging, packed_source):
    cache = LayerExpertCache(4, 2, (6, 7), (7, 3), torch.device('cpu'), torch.float32,
                             staging_slots_per_layer=staging, enable_prefetch=True,
                             prefetch_packed_transfer=True)
    source = pack_cpu_expert_weights(1, torch.full((6, 7), 3.), torch.full((7, 3), 7.), pin_memory=False)
    reservation = cache.reserve_active_slot_for_prefetch_deferred(0, 0, 1)
    cache.begin_async_put_to_active(reservation, source.gate_up, source.down, None,
                                    packed_cpu=source.flat if packed_source else None)
    assert cache.commit_deferred_active_prefetch(reservation) is not None
    assert torch.equal(cache.gate_up_buffer[0], source.gate_up)
    assert torch.equal(cache.down_buffer[0], source.down)
    if staging:
        assert cache.staging_gate_up_buffer[1].is_contiguous()
        assert cache.staging_down_buffer[1].is_contiguous()
        assert cache.staging_packed_buffer.numel() == staging * source.flat.numel()


def test_runtime_does_not_submit_stale_packed_snapshot_after_pool_replacement():
    source = pack_cpu_expert_weights(1, torch.ones(2, 2), torch.ones(2, 2), pin_memory=False)
    weights = dict(gate_up=source.gate_up, down=source.down, packed=source)
    runtime = PrefetchRuntime.__new__(PrefetchRuntime)
    runtime.config = SimpleNamespace(prefetch_packed_transfer=True)
    runtime._acquire_transfer_stream = lambda: (0, None)
    from collections import defaultdict
    runtime._profile = defaultdict(float)
    runtime._prefetch_transfer_enqueue_ms_by_source = defaultdict(float)
    runtime._prefetch_transfer_enqueue_ms_by_stream = defaultdict(float)
    submitted = []
    cache = SimpleNamespace(begin_async_put_to_active=lambda **kw: submitted.append(kw))
    runtime._begin_prefetch_transfer(cache=cache, reservation=None, weights=weights, source='test', direct_active=True)
    assert submitted[-1]['packed_cpu'] is source.flat
    weights['gate_up'] = torch.full((2, 2), 9.)
    runtime._begin_prefetch_transfer(cache=cache, reservation=None, weights=weights, source='test', direct_active=True)
    assert 'packed_cpu' not in submitted[-1]


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize('staging', [0, 1])
@pytest.mark.parametrize('weight_copy', ['torch', 'triton'])
@pytest.mark.parametrize('cancel', [False, True])
@pytest.mark.parametrize('slab', [False, True])
def test_packed_h2d_preserves_old_reader_and_cancelled_storage(staging, weight_copy, cancel, slab):
    from nanovllm.expert.cache_lut import warmup_cache_lut_kernels
    cache = LayerExpertCache(4, 2, (6, 7), (7, 3), torch.device('cuda'), torch.float32,
                             staging_slots_per_layer=staging, enable_prefetch=True,
                             fused_lut_updates=True, deferred_weight_copy=weight_copy,
                             prefetch_packed_transfer=True)
    old_gate, old_down = torch.ones((6, 7), pin_memory=True), torch.full((7, 3), 2., pin_memory=True)
    source = pack_cpu_expert_weights(1, torch.full((6, 7), 3.), torch.full((7, 3), 7.), pin_memory=True)
    if slab:
        packer = CpuExpertSlabPacker(7, pin_memory=True)
        packer.pack(3, old_gate, old_down)
        source = packer.pack(1, source.gate_up, source.down)
        del packer
        assert source.flat.storage_offset() > 0
    cache.put_to_slot(0, 0, old_gate, old_down)
    warmup_cache_lut_kernels(torch.device('cuda'))
    if weight_copy == 'triton':
        from nanovllm.expert.cache_copy import copy_expert_pair
        # Match the packed down-view alignment and the actual destination slot.
        # Warming from two separate buffers can leave a different Triton pointer
        # specialization uncompiled, making host JIT time outlast the GPU sleep.
        packed_warmup = torch.cat((cache.gate_up_buffer[0].flatten(), cache.down_buffer[0].flatten()))
        copy_expert_pair(cache.gate_up_buffer[0], cache.down_buffer[0],
                         packed_warmup[:42], packed_warmup[42:])
    torch.cuda.synchronize()
    compute, transfer = torch.cuda.Stream(), torch.cuda.Stream()
    with torch.cuda.stream(compute):
        torch.cuda._sleep(100_000_000)
        before_gate = cache.gate_up_buffer[0].clone()
        before_down = cache.down_buffer[0].clone()
    reservation = cache.reserve_active_slot_for_prefetch_deferred(0, 0, 1)
    with torch.cuda.stream(transfer):
        torch.cuda._sleep(500_000_000)
    ready = cache.begin_async_put_to_active(reservation, source.gate_up, source.down, transfer,
                                            packed_cpu=source.flat)
    assert not ready.query()
    if cancel:
        cache.cancel_deferred_active_prefetch(reservation)
        if staging:
            assert cache.reserve_active_slot_for_prefetch_deferred(0, 1, 3) is None
        ready.synchronize()
        assert cache.is_cached_cpu(0) and not cache.is_cached_cpu(1)
    else:
        with torch.cuda.stream(compute):
            assert cache.commit_deferred_active_prefetch(reservation, wait_on_compute=True) is not None
            assert not ready.query(), 'publication must not wait on the host'
            after_gate = cache.gate_up_buffer[0].clone()
            after_down = cache.down_buffer[0].clone()
        if staging:
            assert cache.reserve_active_slot_for_prefetch_deferred(0, 1, 3) is None
    compute.synchronize()
    assert torch.equal(before_gate.cpu(), old_gate)
    assert torch.equal(before_down.cpu(), old_down)
    if not cancel:
        assert torch.equal(after_gate.cpu(), source.gate_up)
        assert torch.equal(after_down.cpu(), source.down)
        assert cache.expert_to_slot_lut.cpu().tolist()[:2] == [-1, 0]
    if staging:
        next_reservation = cache.reserve_active_slot_for_prefetch_deferred(0, 1, 3)
        assert next_reservation is not None
        cache.cancel_deferred_active_prefetch(next_reservation)
