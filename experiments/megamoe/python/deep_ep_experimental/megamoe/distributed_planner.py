"""Online sparse quota assignment for the portable EP runtime."""

from collections import Counter, defaultdict
from math import ceil

import numpy as np
import torch
import torch.distributed as dist

from .topology_plan import Quota, bind_source, group_packets


def _summaries(transport, rows):
    by_rank = [torch.empty_like(rows) for _ in range(transport.topology.world)]
    dist.all_gather(by_rank, rows, group=transport.pager.group)
    return torch.stack(by_rank).cpu().numpy()


def _choose_moves(topology, summaries, model, replica_budget, min_rows, margin_us, cached):
    # Reserve both directions and dense gradient bytes. Communication can
    # overlap at the two ends, but repeated transfers share their endpoints.
    cube_per_row = sum(model.gemm_us(1, stage) for stage in range(6))
    loads = summaries[:, 0].copy()
    target = ceil(int(loads.sum()) / topology.world)
    tx = np.zeros(topology.world)
    rx = np.zeros(topology.world)
    cut_out, cut_in = Counter(), Counter()
    expert_rows = {int(e): int(rows) for _, row in enumerate(summaries)
                   for e, rows in row[1:].reshape(-1, 2) if e >= 0}
    for _ in range(replica_budget):
        current = float(np.max(loads * cube_per_row + np.maximum(tx, rx)))
        best = (current - margin_us, None)
        for expert, left in expert_rows.items():
            home = topology.homes[expert]
            if min(left, loads[home] - target) < min_rows:
                continue
            for worker, available in enumerate(target - loads):
                rows = int(min(left, available, loads[home] - target))
                if rows < min_rows:
                    continue
                src, dst = topology.domains[home], topology.domains[worker]
                remote = src != dst
                rate = model.inter_gbs if remote else model.intra_gbs
                fwd = 0.0 if (worker, expert) in cached else model.weight_bytes / (rate * 1e3) + model.issue_us
                bwd = model.grad_bytes / (rate * 1e3) + model.issue_us
                new_home = (loads[home] - rows) * cube_per_row + max(tx[home] + fwd, rx[home] + bwd)
                new_worker = (loads[worker] + rows) * cube_per_row + max(tx[worker] + bwd, rx[worker] + fwd)
                others = loads * cube_per_row + np.maximum(tx, rx)
                others[home] = others[worker] = 0
                score = max(new_home, new_worker, float(others.max()))
                if remote:
                    score = max(score, (cut_out[src] + fwd * rate * 1e3) / (model.cut_gbs * 1e3),
                                (cut_in[dst] + fwd * rate * 1e3) / (model.cut_gbs * 1e3),
                                (cut_out[dst] + bwd * rate * 1e3) / (model.cut_gbs * 1e3),
                                (cut_in[src] + bwd * rate * 1e3) / (model.cut_gbs * 1e3))
                if score < best[0]:
                    best = score, (expert, home, worker, rows, fwd, bwd, rate)
        if best[1] is None:
            break
        expert, home, worker, rows, fwd, bwd, rate = best[1]
        expert_rows[expert] -= rows
        loads[home] -= rows
        loads[worker] += rows
        tx[home] += fwd
        rx[worker] += fwd
        tx[worker] += bwd
        rx[home] += bwd
        src, dst = topology.domains[home], topology.domains[worker]
        if src != dst:
            cut_out[src] += fwd * rate * 1e3
            cut_in[dst] += fwd * rate * 1e3
            cut_out[dst] += bwd * rate * 1e3
            cut_in[src] += bwd * rate * 1e3
        yield expert, home, worker, rows


def plan_local(transport, ids, key, model, device, *, replica_budget=7, min_rows=64,
               hot_per_home=4, margin_us=100.0, cached=()):
    """Source counts go to homes. Only bounded hot-expert summaries go to all ranks.

    The predictor is deliberately conservative. Calibrate the six GEMM rates
    and endpoint bandwidths before using it as a production admission policy.
    """
    topology, rank = transport.topology, transport.rank
    if min(hot_per_home, min_rows) < 1 or replica_budget < 0 or margin_us < 0:
        raise ValueError("Invalid replica policy")
    ids = np.asarray(ids)
    # Validate common configuration and the source IDs before starting peers.
    valid = (ids.ndim == 2 and ids.shape[1] > 0 and ids.dtype.kind in "iu"
             and np.all(ids >= -1) and np.all(ids < len(topology.homes)))
    admission = torch.tensor((int(valid),), dtype=torch.int32, device=device)
    dist.all_reduce(admission, op=dist.ReduceOp.MIN, group=transport.pager.group)
    if not admission.item():
        raise ValueError("An EP source supplied invalid routes")
    active, counts = np.unique(ids[ids >= 0], return_counts=True)
    homes = np.asarray(topology.homes)
    packets = group_packets(homes[active], np.arange(len(active), dtype=np.int64), active[:, None].astype(np.int64))
    local = defaultdict(Counter)

    def count_source(source, meta, payload):
        for expert, count in zip(meta[:, 0].cpu().tolist(), payload[:, 0].cpu().tolist()):
            local[expert][source] += count

    values = torch.as_tensor(counts[:, None], dtype=torch.int64, device=device)
    transport.pager.exchange(values, packets, 1, count_source)
    by_expert = Counter({expert: sum(rows.values()) for expert, rows in local.items()})
    summary = [sum(by_expert.values())]
    hot = sorted(by_expert.items(), key=lambda pair: (-pair[1], pair[0]))[:hot_per_home]
    for expert, rows in hot:
        summary.extend((expert, rows))
    summary.extend([-1, 0] * (hot_per_home - len(hot)))
    summaries = _summaries(transport, torch.tensor(summary, dtype=torch.int64, device=device))
    moves = list(_choose_moves(topology, summaries, model, replica_budget, min_rows, margin_us, set(cached)))
    replicas = tuple(sorted({(expert, worker) for expert, _, worker, _ in moves}))
    output = []
    for expert, home, worker, rows in moves:
        if home != rank:
            continue
        counts = local[expert]
        # Prefer tokens already inside the helper's domain. Preserve the
        # original per-source route order when the quota is expanded.
        for source in sorted(counts, key=lambda src: (topology.domains[src] != topology.domains[worker], src)):
            take = min(rows, counts[source])
            if take:
                output.append((source, expert, worker, take))
                counts[source] -= take
                rows -= take
            if not rows:
                break
        if rows:
            raise RuntimeError("Quota exceeds retained home rows")
    output = np.asarray(output, dtype=np.int64).reshape(-1, 4)
    packets = group_packets(output[:, 0], np.arange(len(output), dtype=np.int64), output[:, 1:3])
    quotas = []

    def receive_quota(_peer, meta, payload):
        quotas.extend(Quota(rank, expert, worker, rows)
                      for (expert, worker), (rows,) in zip(meta.cpu().tolist(), payload.cpu().tolist()))

    transport.pager.exchange(torch.as_tensor(output[:, 3:].copy(), dtype=torch.int64, device=device),
                             packets, 2, receive_quota)
    return bind_source(topology, rank, ids, quotas, key), replicas
