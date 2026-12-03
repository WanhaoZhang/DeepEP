"""Autograd reference using paged EP transport and small MXFP8 operations.

The native EP8 kernel remains the performance path. This executor exercises
sparse physical plans without the native planner's EP8 layout assumptions.
"""

from dataclasses import dataclass
from hashlib import blake2b
from threading import RLock

import numpy as np
import torch
from torch.autograd.function import once_differentiable

from .mx_expert import MxRows, block_weight, expert_backward, expert_forward, feature_quant
from .topology_plan import group_packets


@dataclass(frozen=True)
class WeightLease:
    """Operator-owned packed weights. Their lifetime can outlast FSDP's live views."""

    version: int
    replicas: tuple
    gate_up: dict
    down: dict


class PortableMegaMoe:
    def __init__(self, transport, hidden, ffn, *, hierarchical=True, mx_wire=True, replay_x=True, clip=10.0):
        if min(hidden, ffn) <= 0 or hidden % 64 or ffn % 64 or not 0 <= clip < float("inf"):
            raise ValueError("Portable MXFP8 requires H/F aligned to 64 and a finite nonnegative clip")
        self.transport, self.hidden, self.ffn = transport, hidden, ffn
        self.hierarchical, self.mx_wire, self.replay_x, self.clip = hierarchical, mx_wire, replay_x, clip
        self.rank = transport.rank
        self.home = tuple(expert for expert, rank in enumerate(transport.topology.homes) if rank == self.rank)
        self.home_slot = {expert: index for index, expert in enumerate(self.home)}
        self._weights = None
        self._lock = RLock()

    def __call__(self, x, p, w1, w2, plan, replicas=()):
        replicas = tuple(sorted(set(replicas)))
        homes = self.transport.topology.homes
        rank = self.rank
        error = None
        if plan.source != rank or tuple(x.shape) != (len(plan.ids), self.hidden) or tuple(p.shape) != plan.ids.shape:
            error = "Source tensors must match their local route plan"
        if (tuple(w1.shape) != (len(self.home), 2 * self.ffn, self.hidden)
                or tuple(w2.shape) != (len(self.home), self.hidden, self.ffn)):
            error = "Wrong local expert matrices for the explicit home directory"
        if (x.dtype != torch.bfloat16 or w1.dtype != x.dtype or w2.dtype != x.dtype
                or p.dtype not in (torch.bfloat16, torch.float32)
                or any(t.device != x.device for t in (p, w1, w2))):
            error = "Expected BF16 activations and weights and BF16/FP32 probabilities on one device"
        if any(not 0 <= e < len(homes) or not 0 <= r < self.transport.topology.world or homes[e] == r
               for e, r in replicas):
            error = "Invalid physical replica directory"
        elif np.any(plan.ids >= len(homes)) or np.any(plan.workers >= self.transport.topology.world):
            error = "Invalid route index"
        else:
            _, _, ids, workers = plan.slots()
            allowed = set(replicas)
            is_replica = np.asarray(homes, dtype=np.int32)[ids] != workers
            pairs = np.unique(np.column_stack((ids[is_replica], workers[is_replica])), axis=0).tolist()
            if any(tuple(pair) not in allowed for pair in pairs):
                error = "Local route uses a replica absent from the directory"
        with self._lock:
            self._admit(x, p, plan, replicas, error, "forward")
            return _PortableFunction.apply(x, p, w1, w2, self, plan, replicas)

    def _admit(self, x, p, plan, replicas, error, phase):
        # A small fixed-size agreement avoids entering different collectives
        # when replay or the optimizer gives one rank a different epoch.
        topo = self.transport.topology
        ordered = (phase, plan.key, plan.ids.shape[1], replicas, self.hidden, self.ffn, self.hierarchical,
                   self.mx_wire, self.replay_x, self.clip, str(p.dtype), topo.domains, topo.homes)
        tag = int.from_bytes(blake2b(repr(ordered).encode(), digest_size=8).digest(), "little") % (2**63 - 1)
        check = torch.tensor((int(error is None), tag, -tag), dtype=torch.int64, device=x.device)
        torch.distributed.all_reduce(check, op=torch.distributed.ReduceOp.MIN, group=self.transport.pager.group)
        valid, low, negative_high = check.tolist()
        if not valid:
            raise ValueError(error or "Another EP rank rejected the MXFP8 invocation")
        if low != -negative_high:
            raise ValueError("EP ranks disagree on the MXFP8 invocation or weight version")

    def release_weights(self):
        """Drop the cache's reference. In-flight autograd nodes retain their own leases."""
        with self._lock:
            self._weights = None

    def _weights_for(self, w1, w2, key, replicas):
        previous = self._weights
        # Cache only operator-owned tensors. All EP ranks make the same
        # collective admission decision even when one local cache was dropped.
        device = w1.device
        miss = previous is None or previous.version != key.weight_version or previous.replicas != replicas
        ready = torch.tensor([int(miss)], dtype=torch.int32, device=device)
        torch.distributed.all_reduce(ready, op=torch.distributed.ReduceOp.MAX, group=self.transport.pager.group)
        if not ready.item():
            return previous
        lease = WeightLease(key.weight_version, replicas, self._publish(w1, replicas), self._publish(w2, replicas))
        self._weights = lease
        return lease

    def _publish(self, weights, replicas):
        """Reference publishes BF16 rows then generates both MX layouts on the worker."""
        homes = self.transport.topology.homes
        count, rows, cols = weights.shape
        resident = {expert: block_weight(weights[slot]) for expert, slot in self.home_slot.items()}
        incoming = {expert: weights.new_empty((rows, cols)) for expert, worker in replicas if worker == self.rank}
        token = np.arange(rows, dtype=np.int64)
        edges = [(e, peer) for e, peer in replicas if homes[e] == self.rank]
        peer = np.repeat([worker for _, worker in edges], rows).astype(np.int64)
        indices = np.concatenate([self.home_slot[e] * rows + token for e, _ in edges]) if edges else token[:0]
        metadata = np.column_stack((np.repeat([e for e, _ in edges], rows).astype(np.int64),
                                    np.tile(token, len(edges))))
        packets = group_packets(peer, indices, metadata)

        def store(peer, meta, data):
            meta = meta.cpu().numpy()
            for expert in np.unique(meta[:, 0]):
                selected = np.flatnonzero(meta[:, 0] == expert)
                if expert not in incoming or homes[expert] != peer:
                    raise ValueError("Weight page from an unexpected parameter home")
                dst = torch.as_tensor(meta[selected, 1], device=data.device)
                incoming[expert].index_copy_(0, dst, data.index_select(0, torch.as_tensor(selected, device=data.device)))

        self.transport.pager.exchange(weights.reshape(count * rows, cols), packets, 2, store)
        resident.update((expert, block_weight(weight)) for expert, weight in incoming.items())
        return resident

    def _dispatch_operand(self, x, plan):
        payload = feature_quant(x).pack() if self.mx_wire else x
        values, receipt = self.transport.dispatch(payload, plan, hierarchical=self.hierarchical)
        return values, receipt

    def _projection_operand(self, rows):
        if self.mx_wire:
            mx = MxRows.unpack(rows, self.hidden)
            return mx, mx.decode().bfloat16()
        return feature_quant(rows), rows

    def _return_gradients(self, partials, replicas, like, rows, cols):
        """Accumulate tile pages once. Home local contribution is always first."""
        homes = self.transport.topology.homes
        accum = like.new_zeros((len(self.home), rows, cols), dtype=torch.float32)
        for expert, slot in self.home_slot.items():
            if expert in partials:
                accum[slot].copy_(partials[expert])
        sends = [e for e, rank in replicas if rank == self.rank and e in partials]
        payload = (torch.cat([partials[e] for e in sends], dim=0) if sends
                   else like.new_empty((0, cols)))
        expert_rows = np.column_stack((np.repeat(sends, rows).astype(np.int64),
                                       np.tile(np.arange(rows, dtype=np.int64), len(sends))))
        peers = np.repeat([homes[e] for e in sends], rows).astype(np.int64)
        packets = group_packets(peers, np.arange(len(peers), dtype=np.int64), expert_rows)

        def reduce(peer, meta, data):
            expert, tile = meta.cpu().numpy().T
            if any((int(e), peer) not in replicas for e in np.unique(expert)):
                raise ValueError("Unexpected replica gradient page")
            dst = np.asarray([self.home_slot[int(e)] for e in expert]) * rows + tile
            index = torch.as_tensor(dst, device=data.device)
            flattened = accum.view(-1, cols)
            # Rows from a single peer page are unique. Pairwise rounds give an
            # arrival-independent order for different senders.
            flattened.index_copy_(0, index, flattened.index_select(0, index) + data.float())

        self.transport.pager.exchange(payload, packets, 2, reduce)
        return accum.to(like.dtype)


def _expert_ranges(meta):
    expert = meta[:, 3]
    cuts = np.r_[0, np.flatnonzero(np.diff(expert)) + 1, len(meta)]
    return [(int(expert[first]), slice(first, end)) for first, end in zip(cuts, cuts[1:]) if first < end]


def _sum_slots(values):
    total = values[:, 0].float()
    for slot in range(1, values.size(1)):
        total = total + values[:, slot].float()
    return total.to(values.dtype)


class _PortableFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, p, w1, w2, operator, plan, replicas):
        lease = operator._weights_for(w1, w2, plan.key, replicas)
        x_rows, receipt = operator._dispatch_operand(x, plan)
        prob, p_receipt = operator.transport.dispatch_route_values(p.unsqueeze(-1), plan)
        p_receipt.check_replay(receipt)
        y = x.new_empty((len(x_rows), operator.hidden))
        saved = {}
        for expert, band in _expert_ranges(receipt.metadata):
            operand, _ = operator._projection_operand(x_rows[band])
            y[band], saved[expert] = expert_forward(
                operand, prob[band], lease.gate_up[expert][0], lease.down[expert][0], operator.clip,
            )
        ctx.operator, ctx.plan, ctx.receipt, ctx.lease, ctx.saved = operator, plan, receipt, lease, saved
        ctx.save_for_backward(x if operator.replay_x else x_rows, prob)
        return _sum_slots(operator.transport.combine_routes(y, receipt, plan))

    @staticmethod
    @once_differentiable
    def backward(ctx, dy):
        with ctx.operator._lock:
            return _portable_backward(ctx, dy)


def _portable_backward(ctx, dy):
    operator, plan, original, lease = ctx.operator, ctx.plan, ctx.receipt, ctx.lease
    x_rows, prob = ctx.saved_tensors
    operator._admit(dy, prob, plan, lease.replicas, None, "backward")
    dy_rows, receipt = operator._dispatch_operand(dy, plan)
    receipt.check_replay(original)
    if operator.replay_x:
        x_rows, replay = operator._dispatch_operand(x_rows, plan)
        replay.check_replay(original)
    dx = dy.new_empty((len(dy_rows), operator.hidden))
    dp = prob.new_empty((len(dy_rows), 1))
    d1, d2 = {}, {}
    for expert, band in _expert_ranges(receipt.metadata):
        d_feature, d_token = operator._projection_operand(dy_rows[band])
        _, x_token = operator._projection_operand(x_rows[band])
        dx[band], dp[band], d1[expert], d2[expert] = expert_backward(
            d_feature, x_token, d_token, prob[band], lease.gate_up[expert][1],
            lease.down[expert][1], ctx.saved[expert], operator.clip,
        )
    dx_local = _sum_slots(operator.transport.combine_routes(dx, receipt, plan))
    dp_local = operator.transport.combine_routes(dp, receipt, plan).squeeze(-1)
    dw1 = operator._return_gradients(d1, lease.replicas, dy, 2 * operator.ffn, operator.hidden)
    dw2 = operator._return_gradients(d2, lease.replicas, dy, operator.hidden, operator.ffn)
    return dx_local, dp_local, dw1, dw2, None, None, None
