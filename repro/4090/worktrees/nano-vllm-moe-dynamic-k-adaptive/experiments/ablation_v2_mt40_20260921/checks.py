"""Outside timing: actual KT BF16 reference, shared experts, graph replay."""
import torch


@torch.inference_mode()
def offload_reference(runner):
    block = next(m for m in runner.model.modules() if getattr(m, "expert_cache", None) is not None)
    backend = block.cpu_backend
    assert block.expert_cache.num_slots == 0 and block.gpu_fallback_workspace is None
    checks = []
    for n in (1, backend.max_tokens * 2 + 3):
        torch.manual_seed(1234 + n)
        hidden = torch.randn(n, backend.hidden_size, device="cuda", dtype=torch.bfloat16)
        logits = block.gate(hidden)
        weights, ids = torch.topk(logits.float().softmax(-1), block.num_selected, dim=-1)
        if block.norm_topk_prob:
            weights /= weights.sum(-1, keepdim=True)
        weights = weights.to(hidden.dtype)
        references = []
        for start in range(0, n, backend.max_tokens):
            h, e, w = (t[start:start+backend.max_tokens] for t in (hidden, ids, weights))
            empty = torch.empty(0, dtype=torch.int64, device="cuda")
            ref = backend.forward(hidden_states=h, flat_weights=w.flatten(), top_k=block.num_selected,
                cpu_indices=torch.arange(e.numel(), device="cuda"), cpu_task_expert_ids=empty,
                cpu_task_offsets=empty, act_fn=block.act_fn, selected_experts=e, routing_weights=w)
            references.append(ref.outputs_cpu.clone())
        routed_reference = torch.cat(references)
        actual = backend.forward_all_cpu(hidden, ids, weights).clone()
        torch.testing.assert_close(actual, routed_reference, rtol=0, atol=0)
        reference = routed_reference
        if hasattr(block, "_add_shared_experts"):
            assert block.shared_experts is not None
            assert all(p.is_cuda for p in block.shared_experts.parameters())
            reference = block._add_shared_experts(hidden, reference)
        eager = block(hidden).clone()
        torch.testing.assert_close(eager, reference, rtol=0.02, atol=0.02)
        result = dict(tokens=n, kt_chunk_capacity=backend.max_tokens,
                      backend_bitwise_equal=True, eager_max_abs=float((eager-reference).abs().max()))
        if n == 1:
            for _ in range(3):
                block.forward_verify_kt_hybrid(hidden)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                graph_output = block.forward_verify_kt_hybrid(hidden).clone()
            for _ in range(3):
                graph.replay()
                torch.cuda.synchronize()
                torch.testing.assert_close(graph_output, reference, rtol=0.02, atol=0.02)
            result["graph_replays"] = 3
            result["graph_max_abs"] = float((graph_output-reference).abs().max())
        checks.append(result)
    return dict(checks=checks, shared_experts_gpu=hasattr(block, "_add_shared_experts"),
                note="Fixed BF16 inputs, real KT forward reference. No generation token-identity requirement.")
