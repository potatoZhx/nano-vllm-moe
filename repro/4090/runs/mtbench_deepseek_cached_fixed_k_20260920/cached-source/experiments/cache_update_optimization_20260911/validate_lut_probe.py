"""GPU fault-injection checks for the diagnostic LUT probe (run outside TPOT)."""
import json

import torch
from lut_probe import probe_lut_consistency


@torch.inference_mode()
def main():
    slots = torch.tensor([3, 1], dtype=torch.int32, device='cuda')
    experts = torch.tensor([-1, 1, -1, 0], dtype=torch.int32, device='cuda')
    mask = torch.tensor([False, True, False, True], device='cuda')
    counts = torch.zeros(2, dtype=torch.int64, device='cuda')
    reference = [x.clone() for x in (slots, experts, mask)]

    def reset():
        for target, source in zip((slots, experts, mask), reference):
            target.copy_(source)
        counts.zero_()

    def probe():
        probe_lut_consistency[(1,)](slots, experts, mask, counts, 2, 4, 0, 4)

    cases = {}
    for name, mutation in [
        ('valid', lambda: None),
        ('reverse_mapping', lambda: experts[3].fill_(1)),
        ('forward_mapping', lambda: slots[0].fill_(2)),
        ('cached_mask', lambda: mask[3].fill_(False)),
        ('out_of_bounds_slot', lambda: experts[3].fill_(2)),
        ('out_of_bounds_expert', lambda: slots[0].fill_(4)),
    ]:
        reset()
        mutation()
        probe()
        checked, wrong = counts.cpu().tolist()
        assert checked == 6
        assert (wrong == 0) == (name == 'valid'), (name, checked, wrong)
        cases[name] = wrong
    reset()
    slots.fill_(-1)
    experts.fill_(-1)
    mask.zero_()
    probe()
    assert counts.cpu().tolist() == [6, 0]
    cases['empty'] = 0

    reset()
    capture_stream = torch.cuda.Stream()
    capture_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(capture_stream):
        probe()
    torch.cuda.current_stream().wait_stream(capture_stream)
    counts.zero_()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=capture_stream):
        probe()
    graph.replay()
    assert counts.cpu().tolist() == [6, 0]
    counts.zero_()
    mask[3] = False
    graph.replay()
    checked, wrong = counts.cpu().tolist()
    assert checked == 6 and wrong > 0
    cases['graph_replay_detects_changed_mask'] = wrong
    print(json.dumps(dict(passed=len(cases), failures_by_case=cases), indent=2))


if __name__ == '__main__':
    main()
