"""Compute, payload and critical-path estimates for sparse MXFP8 EP plans."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from heapq import heappop, heappush
from bisect import bisect_left
from math import ceil, isfinite

import numpy as np

from .topology_plan import Quota, bind_source


@dataclass(frozen=True)
class Model:
    hidden: int
    ffn: int
    # GMM1, GMM2, DGrad2, DGrad1, WGrad2, WGrad1. Rates are in TFLOP/s.
    cube: tuple[float, ...]
    intra_gbs: float
    inter_gbs: float
    cut_gbs: float
    hbm_gbs: float
    vector_gbs: float
    issue_us: float
    mx_wire: bool = True
    shared: bool = True
    replay_x: bool = True
    window: int = 1024
    cube_curves: tuple[tuple[int, tuple[float, ...]], ...] = ()

    def __post_init__(self):
        rates = (*self.cube, self.intra_gbs, self.inter_gbs, self.cut_gbs, self.hbm_gbs, self.vector_gbs)
        if (len(self.cube) != 6 or not all(isfinite(rate) and rate > 0 for rate in rates)
                or min(self.window, self.hidden, self.ffn) <= 0 or self.hidden % 32 or self.ffn % 32
                or self.window % 64 or not isfinite(self.issue_us) or self.issue_us < 0):
            raise ValueError("Invalid MXFP8 shape or calibration")
        previous = 0
        for rows, samples in self.cube_curves:
            if rows <= previous or len(samples) != 6 or not all(isfinite(x) and x > 0 for x in samples):
                raise ValueError("MXFP8 calibration rows must be increasing with six positive rates")
            previous = rows

    @property
    def expert_elements(self):
        return 3 * self.hidden * self.ffn

    @property
    def activation_bytes(self):
        return self.hidden * 33 // 32 if self.mx_wire else 2 * self.hidden

    @property
    def grad_bytes(self):
        return 2 * self.expert_elements

    @property
    def weight_bytes(self):
        # Both orientations are packed into the worker's layout, including scales.
        return 2 * self.expert_elements * 33 // 32

    def factor_bytes(self, rows, *, x_resident=False, dy_resident=False):
        width = (2 - int(x_resident) - int(dy_resident)) * self.hidden + 3 * self.ffn
        return ceil(rows / 32) * 33 * width

    def gemm_us(self, rows, stage):
        multiplier = (4, 2, 2, 4, 2, 4)[stage]
        rate = self.cube[stage]
        if self.cube_curves:
            after = bisect_left(self.cube_curves, rows, key=lambda point: point[0])
            if after == 0 or after == len(self.cube_curves):
                rate = self.cube_curves[0 if after == 0 else -1][1][stage]
            else:
                lower, low_rates = self.cube_curves[after - 1]
                upper, high_rates = self.cube_curves[after]
                rate = low_rates[stage] + (high_rates[stage] - low_rates[stage]) * (rows - lower) / (upper - lower)
        return multiplier * self.hidden * self.ffn * rows / (rate * 1e6)


@dataclass(frozen=True)
class Routes:
    # Sparse (source, worker) traffic and (worker, logical expert) execution.
    input_links: Counter
    ingress_links: Counter
    fanout_links: Counter
    return_links: Counter
    execution: Counter
    rank_dedup_remote: int
    rank_route_remote: int
    domain_vectors: int
    domain_routes: int


def route_counts(plans, topology, hierarchical):
    inputs, ingress_links, fanout_links = Counter(), Counter(), Counter()
    returns, execution = Counter(), Counter()
    rank_dedup = rank_routes = domain_vectors = domain_routes = 0
    domains = np.asarray(topology.domains)
    domain_labels, domain_id = np.unique(domains, return_inverse=True)
    width = len(topology.homes)
    for plan in plans:
        token, _, expert, worker = plan.slots()
        source = plan.source
        if not len(token):
            continue
        remote = worker != source
        cross = domains[worker] != domains[source]
        rank_routes += int(remote.sum())
        domain_routes += int(cross.sum())
        rank_dedup += np.unique(token[remote] * topology.world + worker[remote]).size
        domain_vectors += np.unique(token[cross] * len(domain_labels) + domain_id[worker[cross]]).size
        peers, counts = np.unique(worker[remote], return_counts=True)
        returns.update({(int(peer), source): int(count) for peer, count in zip(peers, counts)})
        slots, counts = np.unique(worker.astype(np.int64) * width + expert, return_counts=True)
        execution.update({divmod(int(slot), width): int(count) for slot, count in zip(slots, counts)})
        entry = topology.entry_ranks(source, hierarchical)[worker]
        unique = np.unique(token * topology.world + entry) % topology.world
        gateways, counts = np.unique(unique, return_counts=True)
        for gateway, count in zip(gateways.tolist(), counts.tolist()):
            if gateway != source:
                inputs[source, gateway] += count
                ingress_links[source, gateway] += count
        if hierarchical:
            forward = entry != worker
            pairs = entry[forward] * np.int64(topology.world) + worker[forward]
            unique, counts = np.unique(pairs, return_counts=True)
            for pair, count in zip(unique.tolist(), counts.tolist()):
                ingress, dest = divmod(pair, topology.world)
                inputs[ingress, dest] += count
                fanout_links[source, ingress, dest] += count
    return Routes(inputs, ingress_links, fanout_links, returns, execution, rank_dedup, rank_routes,
                  domain_vectors, domain_routes)


@dataclass(frozen=True)
class Task:
    stage: str
    rank: int
    time_us: float
    resources: tuple
    after: tuple
    priority: int


@dataclass(frozen=True)
class Span:
    stage: str
    rank: int
    start_us: float
    end_us: float


def schedule(tasks):
    """List scheduling with simultaneous resource reservations and dependency releases."""
    next_tasks = defaultdict(list)
    pending = [len(task.after) for task in tasks]
    for index, task in enumerate(tasks):
        for parent in task.after:
            next_tasks[parent].append(index)
    ready, complete = [], []
    for index, task in enumerate(tasks):
        if not pending[index]:
            heappush(ready, (0.0, task.priority, index))
    free = defaultdict(float)
    spans = [None] * len(tasks)
    while ready or complete:
        if complete and (not ready or complete[0][0] <= ready[0][0]):
            end, index = heappop(complete)
            for child in next_tasks[index]:
                pending[child] -= 1
                if not pending[child]:
                    heappush(ready, (end, tasks[child].priority, child))
            continue
        start, priority, index = heappop(ready)
        task = tasks[index]
        available = max((free[resource] for resource in task.resources), default=0)
        if available > start:
            heappush(ready, (available, priority, index))
            continue
        end = start + task.time_us
        for resource in task.resources:
            free[resource] = end
        spans[index] = Span(task.stage, task.rank, start, end)
        heappush(complete, (end, index))
    if any(span is None for span in spans):
        raise ValueError("Simulation contains an unsatisfied task dependency")
    return spans


def simulate(plans, topology, model, *, hierarchical=False, cached=(), factor_workers=(), planner_us=0.0):
    """Window-level approximation. Use measured stage rates to compare feasible placements."""
    traffic = route_counts(plans, topology, hierarchical)
    tasks = []
    cut, service = Counter(), Counter()
    cached = set(cached)
    factor_workers = set(factor_workers)
    weights, exec_ready, send_after, phase = {}, defaultdict(list), defaultdict(list), {}

    def add(stage, rank, usec, resources=(), after=(), priority=0):
        task = len(tasks)
        tasks.append(Task(stage, rank, usec, tuple(resources), tuple(after), priority))
        for resource in resources:
            service[resource] += usec
        return task

    def transfer(stage, src, dst, size, after=(), priority=0):
        if src == dst:
            return add(stage, dst, 0.0, after=after, priority=priority)
        src_domain = topology.domains[src]
        dst_domain = topology.domains[dst]
        resources = [("tx", src), ("rx", dst), ("hbm", src), ("hbm", dst)]
        rate = min(model.intra_gbs, model.hbm_gbs)
        if src_domain != dst_domain:
            cut[src_domain, "out"] += size
            cut[dst_domain, "in"] += size
            resources.extend((("out", src_domain), ("in", dst_domain)))
            rate = min(model.inter_gbs, model.cut_gbs, model.hbm_gbs)
        return add(stage, dst, model.issue_us + size / (rate * 1e3), resources, after, priority)

    def cube(rank, name, rows, stage, after, priority=0):
        return add(name, rank, model.gemm_us(rows, stage), [("cube", rank)], after, priority)

    def vector(rank, name, size, after, priority=0):
        return add(name, rank, size / (min(model.vector_gbs, model.hbm_gbs) * 1e3),
                   [("vector", rank), ("hbm", rank)], after, priority)

    root = add("planner", 0, planner_us)
    # Receive readiness is conservative: it includes all fragments for a rank.
    # The ingress/fanout dependency is kept even when link payload is aggregated.
    def receive(name, root_dep):
        ingress = {}
        for (src, dst), rows in traffic.ingress_links.items():
            ingress[src, dst] = transfer(name, src, dst, rows * model.activation_bytes, (root_dep,))
            exec_ready[name, dst].append(ingress[src, dst])
        for (src, relay, dst), rows in traffic.fanout_links.items():
            move = transfer(name + "_fanout", relay, dst, rows * model.activation_bytes,
                            (ingress.get((src, relay), root_dep),))
            exec_ready[name, dst].append(move)
        for rank in range(topology.world):
            edges = exec_ready[name, rank]
            if edges:
                exec_ready[name, rank] = [add(name + "_ready", rank, 0.0, after=edges)]

    for (src, dst), rows in traffic.return_links.items():
        payload = rows * 2 * model.hidden
        for stage in ("y", "dx"):
            phase.setdefault(stage, []).append((src, dst, payload))
    receive("dispatch", root)
    for (rank, expert), rows in sorted(traffic.execution.items()):
        home = topology.homes[expert]
        if home != rank and (rank, expert) not in cached:
            weights[rank, expert] = transfer("publish_weight", home, rank, model.weight_bytes, (root,))
        after = exec_ready["dispatch", rank] + ([weights[rank, expert]] if (rank, expert) in weights else [])
        for first in range(0, rows, model.window):
            live = min(model.window, rows - first)
            count = ceil(live / 64) * 64
            prepared = vector(rank, "quant_x", 2 * model.hidden * live, after or (root,))
            up = cube(rank, "gmm1", count, 0, (prepared,))
            act = vector(rank, "swiglu_quant", 6 * model.ffn * live, (up,), -1)
            down = cube(rank, "gmm2", count, 1, (act,), -1)
            send_after["y", rank].append(down)
    if model.shared:
        for plan in plans:
            rank, rows = plan.source, len(plan.ids)
            if rows:
                up = cube(rank, "shared_gmm1", rows, 0, (root,), -2)
                act = vector(rank, "shared_swiglu", 6 * model.ffn * rows, (up,), -2)
                send_after["y", rank].append(cube(rank, "shared_gmm2", rows, 1, (act,), -2))
    def outputs(name):
        return {rank: add(name + "_ready", rank, 0.0, after=values)
                for (stage, rank), values in send_after.items() if stage == name}

    y_ready = outputs("y")
    y = list(y_ready.values())
    y.extend(transfer("y", src, dst, size, (y_ready[src],)) for src, dst, size in phase.get("y", ()))
    forward_end = add("forward_end", 0, 0.0, after=y or (root,))

    receive("dy", forward_end)
    if model.replay_x:
        receive("replay", forward_end)
    contributions = defaultdict(list)
    for (rank, expert), rows in sorted(traffic.execution.items()):
        home = topology.homes[expert]
        ready_2, ready_1 = [], []
        for first in range(0, rows, model.window):
            live = min(model.window, rows - first)
            count = ceil(live / 64) * 64
            dy_ready = exec_ready["dy", rank] or (forward_end,)
            dact = cube(rank, "dgrad2", count, 2, dy_ready, -2)
            dz = vector(rank, "swiglu_grad", 8 * model.ffn * live, (dact,), -2)
            send_after["dp", rank].append(vector(rank, "dp", 4 * model.ffn * live, (dact,), -2))
            send_after["dx", rank].append(cube(rank, "dgrad1", count, 3, (dz,), -2))
            ready_2.append(vector(rank, "wgrad2_inputs", 2 * live * (model.ffn + model.hidden), dy_ready))
            ready_1.append(vector(rank, "wgrad1_inputs", 2 * live * (2 * model.ffn + model.hidden),
                                  (dz, *exec_ready["replay", rank])))
        wgrad_rank = rank
        if (rank, expert) in factor_workers and rank != home:
            move = transfer("factors", rank, home, model.factor_bytes(rows), (*ready_1, *ready_2))
            ready_1 = ready_2 = [move]
            wgrad_rank = home
        # Each worker materializes one logical partial per parameter output,
        # after accumulating over all its token windows.
        count = ceil(rows / 64) * 64
        for name, stage, stage_inputs, dims in (("dw2", 4, ready_2, (model.hidden, model.ffn)),
                                                 ("dw1", 5, ready_1, (2 * model.ffn, model.hidden))):
            # A stripe still reduces over all rows. Only its parameter output
            # is split, so these early sends do not replicate dense dW writes.
            for stripe, first in enumerate(range(0, dims[0], 1024)):
                stripe_rows = min(1024, dims[0] - first)
                priority = -1 if rank != home else 0
                grad = add(name, wgrad_rank, model.gemm_us(count, stage) * stripe_rows / dims[0],
                           [("cube", wgrad_rank)], stage_inputs, priority)
                size = stripe_rows * dims[1] * 2
                store = vector(wgrad_rank, "partial_store", size, (grad,))
                returned = (transfer("grad_return", wgrad_rank, home, size, (store,), -1)
                            if wgrad_rank != home else store)
                contributions[expert, name, stripe, size].append(returned)
    gradients = []
    for (expert, _name, _stripe, size), values in contributions.items():
        if len(values) > 1:
            gradients.append(vector(topology.homes[expert], "owner_sum", size * (len(values) + 1), values))
        else:
            gradients.extend(values)
    if model.shared:
        for plan in plans:
            rank, rows = plan.source, len(plan.ids)
            if rows:
                dact = cube(rank, "shared_dgrad2", rows, 2, (forward_end,))
                dz = vector(rank, "shared_swiglu_grad", 8 * model.ffn * rows, (dact,))
                send_after["dx", rank].append(cube(rank, "shared_dgrad1", rows, 3, (dz,)))
                gradients.append(cube(rank, "shared_dw2", rows, 4, (forward_end,)))
                gradients.append(cube(rank, "shared_dw1", rows, 5, (dz,)))
    dx_ready, dp_ready = outputs("dx"), outputs("dp")
    dx = list(dx_ready.values())
    dx.extend(transfer("dx", src, dst, size, (dx_ready[src],), -2)
              for src, dst, size in phase.get("dx", ()))
    dp = list(dp_ready.values())
    dp.extend(transfer("dp_return", src, dst, count * 2, (dp_ready[src],), -2)
              for (src, dst), count in traffic.return_links.items())
    spans = schedule(tasks)
    end_of = lambda items: max((spans[index].end_us for index in items), default=spans[forward_end].end_us)
    cut_key = max(cut, key=cut.get, default=None)
    receive_rows = Counter()
    for (rank, _expert), rows in traffic.execution.items():
        receive_rows[rank] += rows
    # Payload floor retained from one invocation. Live workspaces and
    # activations of other microbatches must be added by the caller.
    retained_row_bytes = 2 * model.ffn * 33 // 32 + 2 + 16
    if not model.replay_x:
        retained_row_bytes += model.activation_bytes
    return {
        "forward_us": spans[forward_end].end_us,
        "dx_us": end_of(dx) - spans[forward_end].end_us,
        "dp_us": end_of(dp) - spans[forward_end].end_us,
        "dw_us": end_of(gradients) - spans[forward_end].end_us,
        "complete_us": max(span.end_us for span in spans),
        "slow_rank": max(spans, key=lambda span: span.end_us).rank,
        "max_cut_bytes": cut.get(cut_key, 0),
        "busiest_cut": cut_key,
        "resource_floor_us": max(service.values(), default=0),
        "retained_activation_floor_bytes": max(receive_rows.values(), default=0) * retained_row_bytes,
        "spans": spans,
    }


def quota_candidates(topology, ids, replica_budget, *, minimum_rows=64):
    """Choose topology-local helpers from actual source counts, then explore deeper splits."""
    homes = topology.homes
    counts = []
    expert_rows = np.zeros(len(homes), dtype=np.int64)
    for value in ids:
        value = np.asarray(value)
        if value.ndim != 2 or value.dtype.kind not in "iu" or np.any(value < -1) or np.any(value >= len(homes)):
            raise ValueError("Invalid source routing input")
        experts, sizes = np.unique(value[value >= 0], return_counts=True)
        expert_rows[experts] += sizes
        counts.append(dict(zip(experts.tolist(), sizes.tolist())))
    loads = np.zeros(topology.world, dtype=np.int64)
    np.add.at(loads, np.asarray(homes), expert_rows)
    target = ceil(int(loads.sum()) / topology.world)
    current = []
    pairs = set()
    yield tuple(current)
    for _ in range(replica_budget):
        choices = []
        for expert, owner in enumerate(homes):
            if min(loads[owner] - target, expert_rows[expert]) < minimum_rows:
                continue
            for worker in range(topology.world):
                rows = min(loads[owner] - target, target - loads[worker], expert_rows[expert])
                if rows >= minimum_rows and (worker, expert) not in pairs:
                    # A domain crossing is a last resort for an otherwise equally useful helper.
                    choices.append((loads[owner], int(topology.domains[worker] == topology.domains[owner]),
                                    rows, -expert, -worker))
        if not choices:
            break
        _, _, remain, expert, worker = max(choices)
        expert, worker = -expert, -worker
        owner = homes[expert]
        for source in sorted(range(topology.world), key=lambda s: (topology.domains[s] != topology.domains[worker], s)):
            rows = min(int(remain), counts[source].get(expert, 0))
            if rows:
                counts[source][expert] -= rows
                loads[owner] -= rows
                loads[worker] += rows
                expert_rows[expert] -= rows
                remain -= rows
                current.append(Quota(source, expert, worker, rows))
            if not remain:
                break
        pairs.add((worker, expert))
        yield tuple(current)


def select_plan(topology, ids, model, *, replica_budget=7, hierarchical=False, cached=(),
                planner_us=0.0, margin_us=0.0):
    """Compare fixed home, sparse M splits and explicit WGrad assignment costs."""
    if len(ids) != topology.world or replica_budget < 0 or min(planner_us, margin_us) < 0:
        raise ValueError("Invalid planning limits or source list")
    best = None
    evaluations = []
    for quotas in quota_candidates(topology, ids, replica_budget):
        by_source = defaultdict(list)
        by_worker = Counter()
        for quota in quotas:
            by_source[quota.source].append(quota)
            by_worker[quota.worker, quota.expert] += quota.rows
        plans = tuple(bind_source(topology, source, routes, by_source[source]) for source, routes in enumerate(ids))
        factors = tuple(key for key, rows in by_worker.items() if model.factor_bytes(rows) < model.grad_bytes)
        for workers in ((), factors) if factors else ((),):
            outcome = simulate(plans, topology, model, hierarchical=hierarchical, cached=cached, factor_workers=workers,
                               planner_us=planner_us if quotas else 0)
            duration = outcome["complete_us"]
            evaluations.append((len(by_worker), len(workers), duration))
            if best is None or duration < best[0] - margin_us:
                best = duration, plans, quotas, workers, outcome
    return best[1:], evaluations


def ffn_stripe_cost(model, live_rows, ranks, *, ingress_copies=True):
    """Local stripe comparison used before committing to persistent expert TP."""
    if ranks < 1 or model.ffn % (64 * ranks) or live_rows < 0:
        raise ValueError("Each FFN stripe requires a nonnegative row count and 64-aligned width")
    return {
        "shard_ffn": model.ffn // ranks,
        "cube_per_rank_us": sum(model.gemm_us(live_rows, i) for i in range(6)) / ranks,
        "additional_input_bytes": (ranks - 1) * live_rows * 2 * model.activation_bytes if ingress_copies else 0,
        "reduction_payload_bytes": (ranks - 1) * live_rows * (2 * model.hidden * 2 + 4),
        "weight_bytes_per_rank": model.weight_bytes // ranks,
        "gradient_bytes_per_rank": model.grad_bytes // ranks,
    }
