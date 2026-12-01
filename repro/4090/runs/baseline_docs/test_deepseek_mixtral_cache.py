"""Check real cache eviction against a direct expert sum, for prefill and decode."""
import sys
sys.path.insert(0, '/home/linke/mixtral-offloading')
import torch
from src.build_model_deepseek_v2 import DeepseekV2CachedExperts
from src.expert_cache import ExpertCache
from src.qwen3_expert_wrapper import Qwen3ExpertMLP, Qwen3ExpertWrapper

torch.set_grad_enabled(False)
torch.manual_seed(123)
device = torch.device('cuda:0')
def make():
    return Qwen3ExpertWrapper(Qwen3ExpertMLP(16, 32).to(device=device, dtype=torch.float32), device)
cache = ExpertCache(make, main_size=2, offload_size=4, buffer_size=2)
refs = []
for idx in range(6):
    wrapped = make()
    expert = Qwen3ExpertMLP(16, 32).to(device)
    expert.load_state_dict(wrapped.expert_module.state_dict())
    refs.append(expert)
    cache.add_expert((1, idx), wrapped, eviction_group=1, offload=idx >= 2)
module = DeepseekV2CachedExperts(1, cache)
for count in [7, 1, 1, 7]:
    x = torch.randn(count, 16, device=device)
    ids = torch.stack([torch.randperm(6, device=device)[:3] for _ in range(count)])
    weights = torch.rand(count, 3, device=device) * 0.1  # deliberately NOT normalized
    expected = torch.zeros_like(x)
    for token in range(count):
        for slot in range(3):
            expected[token] += refs[int(ids[token, slot])](x[token]) * weights[token, slot]
    actual = module(x, ids, weights)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
assert cache.group_infos[1].misses > 0
print('PASS: prefill/decode routed sums with unnormalized weights and real LRU cache misses')
