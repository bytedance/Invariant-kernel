# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Narrow post-grad fusion for the Q35 routed/shared output boundary."""


def fuse_qwen35_moe_add_norm(graph):
    """Replace only this MoE's single-use sum feeding its exact residual norm.

    The device implementation retains BOTH BF16 adds and the existing norm
    tree. Extra consumers (including hidden-state taps) retain the ordinary
    materialized output. No global ATen decomposition or precision policy is
    changed. vLLM's CallableInductorPass hashes this function for its cache.
    """
    import operator

    import torch
    from torch._dynamo.utils import counters

    parts_ops = (
        torch.ops.vllm.qwen35_invariant_moe_parts.default,
        torch.ops.vllm.qwen35_invariant_fp8_moe_parts_packed.default,
    )
    norm_op = torch.ops.vllm.qwen35_invariant_add_norm.default
    fused_op = torch.ops.vllm.qwen35_invariant_moe_add_norm.default
    views = (torch.ops.aten.view.default, torch.ops.aten.reshape.default)
    for norm in list(graph.nodes):
        if norm.op != "call_function" or norm.target != norm_op or norm.kwargs:
            continue
        if len(norm.args) != 4:
            continue
        node = norm.args[0]
        chain = []
        while (isinstance(node, torch.fx.Node) and node.op == "call_function"
               and node.target in views and len(node.users) == 1
               and len(node.args) == 2 and not node.kwargs):
            chain.append(node)
            node = node.args[0]
        if (not isinstance(node, torch.fx.Node) or node.op != "call_function"
                or node.target != torch.ops.aten.add.Tensor
                or len(node.users) != 1 or len(node.args) != 2
                or node.kwargs.get("alpha", 1) != 1
                or set(node.kwargs) - {"alpha"}):
            continue
        left, right = node.args
        if not all(isinstance(v, torch.fx.Node) and v.op == "call_function"
                   and v.target == operator.getitem and len(v.args) == 2
                   for v in (left, right)):
            continue
        origin = left.args[0]
        if (origin is not right.args[0] or not isinstance(origin, torch.fx.Node)
                or origin.target not in parts_ops
                or {left.args[1], right.args[1]} != {0, 1}):
            continue
        if not all(getattr(v.meta.get("val"), "dtype", None) == torch.bfloat16
                   for v in (left, right, node)):
            continue
        # Carry reshape metadata onto each same-shaped summand. Both parts are
        # fresh contiguous tensors, so the original view is valid for each.
        with graph.inserting_before(norm):
            for view in reversed(chain):
                new_left = graph.call_function(view.target, (left, view.args[1]))
                new_right = graph.call_function(view.target, (right, view.args[1]))
                new_left.meta = view.meta.copy()
                new_left.meta.pop("eager_input_vals", None)
                new_right.meta = view.meta.copy()
                new_right.meta.pop("eager_input_vals", None)
                left, right = new_left, new_right
            fused = graph.call_function(fused_op, (left, right, *norm.args[1:]))
            fused.meta = norm.meta.copy()
            fused.meta.pop("eager_input_vals", None)
        norm.replace_all_uses_with(fused)
        graph.erase_node(norm)
        for view in chain:
            graph.erase_node(view)
        graph.erase_node(node)
        counters["qwen35_moe_fusion"]["add_norm"] += 1

