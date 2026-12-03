"""Opt-in FSDPTurbo custom dispatcher for a pre-down P1 expert module."""

from types import MethodType


def read_p1_expert_weights(module):
    """Resolve live 3D weights after the BF16 all-gather and keep their autograd edge."""
    import torch
    from torch.distributed.tensor import DTensor

    local = []
    for name in ("gate_up_proj", "down_proj"):
        weight = getattr(module, name)
        weight = weight.to_local() if isinstance(weight, DTensor) else weight
        if weight.ndim != 3 or weight.dtype not in (torch.bfloat16, torch.float32):
            raise ValueError(f"P1 requires a live 3D BF16/FP32 weight for {name}")
        local.append(weight.bfloat16())
    return tuple(local)


def install_p1_dispatcher(module, *, execute, route_weight_placement, read_weights=read_p1_expert_weights):
    """Install the method before FSDPTurbo's expert_parallelize_modules call.

    read_weights resolves the currently materialized [E,2F,H] and [E,H,F]
    tensors. execute receives those original autograd destinations and the EP
    group. It returns routed Y; the model's outer shared branch stays in charge
    of shared Y and its parameter gradients.
    """
    if route_weight_placement != "pre-down":
        raise ValueError("P1 MXFP8 requires the model's pre-down routing contract")
    if not callable(read_weights) or not callable(execute):
        raise TypeError("Supply the framework weight reader and a routed implementation")
    if hasattr(module, "mxfp8_p1_forward"):
        raise ValueError("P1 dispatcher is already installed on this expert module")

    def forward(self, hidden_states, top_k_index, top_k_weights, *, ep_group, fixed_router=False):
        if fixed_router:
            raise ValueError("Provide the P1 debug routing as explicit input IDs and probabilities")
        if top_k_index.is_floating_point() and not top_k_weights.is_floating_point():
            top_k_index, top_k_weights = top_k_weights, top_k_index
        x = hidden_states.flatten(0, -2)
        ids = top_k_index.flatten(0, -2)
        p = top_k_weights.flatten(0, -2)
        w1, w2 = read_weights(self)
        return execute(x, ids, p, w1, w2, ep_group).reshape_as(hidden_states)

    module.mxfp8_p1_forward = MethodType(forward, module)
    return "custom_mxfp8_p1_forward"


def native_p1(buffer, *, clip):
    """Use the existing native autograd boundary for compatible EP8 groups."""
    from .api import mega_moe

    if buffer.num_shared_experts or buffer.fuse_shared_and_redispatch:
        raise ValueError("The custom routed dispatcher requires num_shared_experts=0")

    def execute(x, ids, p, w1, w2, group):
        import torch

        if buffer._runtime.group is not group:
            raise ValueError("The native buffer belongs to a different EP group")
        y, _ = mega_moe(x.contiguous(), ids.to(torch.int32).contiguous(), p.contiguous(),
                        w1, w2, buffer, activation_clamp=clip)
        return y

    return execute


def portable_p1(operator, plan_for):
    """Resolve the saved microbatch plan on forward/recompute through the framework."""
    def execute(x, ids, p, w1, w2, group):
        import numpy as np

        if group is not operator.transport.pager.group:
            raise ValueError("The configured transport belongs to a different EP group")
        plan, replicas = plan_for(ids, group)
        if not np.array_equal(ids.detach().cpu().numpy(), plan.ids):
            raise ValueError("The saved execution plan belongs to different logical routes")
        return operator(x, p, w1, w2, plan, replicas)

    return execute
