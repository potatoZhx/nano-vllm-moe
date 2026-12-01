"""Regression: cache ordering must not change expert/router-weight pairing."""
import sys
sys.path.insert(0,'/home/linke/HybriMoE-paper')
from ktransformers.operators.experts import KExpertsCache
cache=object.__new__(KExpertsCache)
router_ids=[42,3,19,7,55,12]
router_weights=[.03,.11,.23,.07,.19,.37]
for resident in [{3,7,12},{42,19,55},set(),set(router_ids)]:
    hits=[x for x in router_ids if x in resident]
    misses=[x for x in router_ids if x not in resident]
    source_positions=[router_ids.index(x) for x in hits+misses]
    cpu,gpu,positions=cache.calc_experts(hits,misses,source_positions,True,[1]*64)
    assert set(cpu).isdisjoint(gpu) and set(cpu+gpu)==set(router_ids)
    for expert,position in zip(cpu+gpu,positions):
        assert router_ids[position]==expert
        assert router_weights[position]==dict(zip(router_ids,router_weights))[expert]
print('PASS: mixed/all-hit/all-miss cache order preserves expert weights')
