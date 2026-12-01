"""Independent CPU placement and owner delivery around the per-expert W8A8 oracle."""
import numpy as np
import torch
import torch.distributed as dist

from deep_ep_experimental.megamoe.balancing_plan import remap_physical_ids


def physical_inputs(inputs, plan, rank, group):
    home, slots = plan.home_experts, plan.physical_slots
    logical = inputs["ids"].reshape(plan.world_size, -1, inputs["ids"].shape[-1])
    mapped = [remap_physical_ids(plan, r, logical[r].numpy()) for r in range(plan.world_size)]
    physical = dict(inputs, ids=torch.from_numpy(np.concatenate(mapped)))
    for key in ("w1", "w2"):
        source = inputs[key]
        result = source.new_zeros((slots, *source.shape[1:]))
        result[:home].copy_(source)
        for logical_id in np.unique(plan.copies[plan.copies >= 0]):
            owner, index = divmod(int(logical_id), home)
            value = source[index] if rank == owner else torch.empty_like(source[0])
            dist.broadcast(value.view(torch.int16), src=owner, group=group)
            for slot in np.flatnonzero(plan.copies[rank] == logical_id):
                result[home + slot].copy_(value)
        physical[key] = result
    return physical


def owner_gradients(partial, plan, rank, group):
    home = plan.home_experts
    for key in ("dw1", "dw2"):
        physical = partial[key]
        result = physical[:home].clone()
        for logical_id in np.unique(plan.copies[plan.copies >= 0]):
            owner, index = divmod(int(logical_id), home)
            total = physical[index].float() if rank == owner else None
            for peer, replica in np.argwhere(plan.copies == logical_id):
                peer = int(peer)
                if rank == peer:
                    dist.send(physical[home + replica].view(torch.int16), dst=owner, group=group)
                if rank == owner:
                    received = torch.empty_like(result[index])
                    dist.recv(received.view(torch.int16), src=peer, group=group)
                    total.add_(received)
            if rank == owner:
                result[index].copy_(total)
        partial[key] = result
    begin = rank * home
    partial["counts"] = torch.from_numpy(plan.source_counts[:, begin:begin + home].sum(0))
