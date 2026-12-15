"""Inference-only MoE routing enabled by the released 30B profiles.

The Qwen3 wrapper installs this implementation when OMNI_MOE_ROUTING_EXACT=1.
Preserve the vendor's expert-major, then slot-major/token-major dispatch order.
Only routing indices change; projection shapes and accumulation order stay fixed.
Optional OMNI_MOE_ROUTING_VERIFY=1 compares outputs with the original forward.
"""

import types

import torch
import torch.nn.functional as F


def grouped_routes(selected_experts, num_experts):
    """Return route positions and counts grouped by expert.

    selected_experts: [N, K], where N=batch*sequence and K=experts per token.
    The returned order indexes the flattened [K, N] array, grouped by
    expert ID. counts[e] is the number of routes assigned to expert e.
    """
    # The original where(mask[expert]) returns indices in [K, N] order.
    # Transpose [N, K] before flattening to preserve that traversal order.
    # A flattened position p represents p = slot * N + token.
    slot_major = selected_experts.transpose(0, 1).contiguous().view(-1)
    # Stable sorting preserves slot/token order within each expert.
    # argsort returns positions in the flattened array, rather than expert IDs.
    order = torch.argsort(slot_major, stable=True)
    # Include zero counts for unused experts. tolist() transfers counts to CPU
    # and can cause device synchronization for CUDA inputs.
    counts = torch.bincount(slot_major, minlength=num_experts).tolist()
    return order, counts


def forward_exact(module, hidden_states):
    """Route [B, S, D] inputs and return (output, router logits).

    Each token visits K experts; their outputs are weighted and summed.
    Preserve the original expert order and route order within each expert.
    """
    batch, sequence, dim = hidden_states.shape
    hidden_states = hidden_states.view(-1, dim)
    # Flatten tokens to N=B*S; the gate produces [N, num_experts] logits.
    router_logits = module.gate(hidden_states)
    # Compute probabilities in FP32; both top-k outputs have shape [N, K].
    routing_weights = F.softmax(router_logits, dim=1, dtype=torch.float)
    routing_weights, selected_experts = torch.topk(
        routing_weights, module.top_k, dim=-1
    )
    # Renormalize the K selected probabilities if required by the model.
    if module.norm_topk_prob:
        routing_weights /= routing_weights.sum(dim=-1, keepdim=True)
    routing_weights = routing_weights.to(hidden_states.dtype)
    # Start from zero to accumulate contributions from multiple experts.
    result = torch.zeros(
        (batch * sequence, dim), dtype=hidden_states.dtype, device=hidden_states.device
    )
    order, counts = grouped_routes(selected_experts, module.num_experts)
    # Read contiguous route groups, processing experts in ascending ID order.
    offset = 0
    for expert_idx, count in enumerate(counts):
        if not count:
            continue
        positions = order[offset : offset + count]
        offset += count
        # Recover (top-k slot, token) from each flattened [K, N] position.
        # idx identifies the top-k slot for a token, rather than the expert ID.
        idx = positions // (batch * sequence)
        top_x = positions % (batch * sequence)
        # Gather this expert's tokens into a [count, D] input.
        current_state = hidden_states[None, top_x].reshape(-1, dim)
        current_hidden_states = (
            module.experts[expert_idx](current_state)
            * routing_weights[top_x, idx, None]
        )
        # The [count, 1] routing weights broadcast across the D features.
        # Accumulate at original token positions alongside other experts.
        result.index_add_(0, top_x, current_hidden_states.to(hidden_states.dtype))
    return result.reshape(batch, sequence, dim), router_logits


def install(model, verify=False):
    """Install on 30B thinker MoE blocks; optionally verify each call against the original."""
    # Skip installed blocks and return the number newly replaced by this call.
    count = 0
    for layer in model.thinker.model.layers:
        module = layer.mlp
        if getattr(module, "_exact_routing_installed", False):
            continue
        # Keep the original bound method for optional verification.
        original = module.forward

        # Capture each original method as a default to avoid late loop binding.
        def run(self, hidden_states, original=original):
            candidate = forward_exact(self, hidden_states)
            if verify:
                # Verification runs both implementations and adds computation overhead.
                # Compare output hidden states and router logits with exact equality.
                reference = original(hidden_states)
                if not all(torch.equal(a, b) for a, b in zip(candidate, reference)):
                    raise RuntimeError(
                        "MoE exact-routing output mismatch; stop validation"
                    )
            return candidate

        # Bind run to this module as its forward method.
        # Replace the forward path without modifying model weights.
        module.forward = types.MethodType(run, module)
        module._exact_routing_installed = True
        count += 1
    return count
