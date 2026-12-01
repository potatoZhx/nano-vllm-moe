"""Untimed resident-weight check after a complete calibrated generation."""
import json
from pathlib import Path

from common import create_llm, request


def check_resident_weights(runner):
    import torch
    runner._flush_pending_prefetch_metadata(block=True)
    runtime = runner.prefetch_runtime
    with runner._prefetch_runtime_lock:
        runtime.drain_direct_active_ready(step_id=runner._prefetch_step_id)
    torch.cuda.synchronize()
    checked = 0
    for layer, cache in runner.layer_caches.items():
        residents = list(cache.slot_to_expert)
        for name, buffer in [('gate_up', cache.gate_up_buffer), ('down', cache.down_buffer)]:
            flat = buffer.reshape(buffer.shape[0], -1)
            index = torch.linspace(0, flat.shape[1] - 1, 33, device='cpu').long()
            actual = flat[:, index.to(flat.device)].cpu()
            for slot, expert in enumerate(residents):
                if expert < 0:
                    continue
                expected = runner.cpu_expert_pool[layer][expert][name].reshape(-1)[index]
                assert torch.equal(actual[slot], expected), (layer, slot, expert, name)
                checked += len(index)
    return dict(layers=len(runner.layer_caches), checked_weight_values=checked,
                pending_transfers=len(runtime.inflight), all_samples_equal=True)


def main():
    llm, tokens, result = create_llm('on')
    try:
        result['request'] = request(llm, tokens)
        result['weight_check'] = check_resident_weights(llm.model_runner)
        result['cost_prior_after_request_reset'] = llm.spec_engine._tpot_draft_cost_ms()
        Path(__file__).with_suffix('.json').write_text(json.dumps(result, indent=2, default=str) + '\n')
        print(result['weight_check'])
    finally:
        llm.exit()


if __name__ == '__main__':
    main()
