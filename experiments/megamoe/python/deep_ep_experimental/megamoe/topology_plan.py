"""Sparse routing plans shared by the planner and the hierarchical transport."""

from dataclasses import dataclass
from functools import cached_property

import numpy as np


@dataclass(frozen=True)
class Invocation:
    step: int
    layer: int
    microbatch: int
    invocation: int
    weight_version: int


@dataclass(frozen=True)
class Topology:
    """Ranks are local to the expert process group. A domain label is not a node ID."""

    domains: tuple[int, ...]
    homes: tuple[int, ...]

    def __post_init__(self):
        if not self.domains or not self.homes or not all(0 <= rank < len(self.domains) for rank in self.homes):
            raise ValueError("Topology requires a valid home rank for each expert")

    @property
    def world(self):
        return len(self.domains)

    @cached_property
    def ranks_by_domain(self):
        ranks = {}
        for rank, domain in enumerate(self.domains):
            ranks.setdefault(domain, []).append(rank)
        return {key: tuple(value) for key, value in ranks.items()}

    def members(self, domain):
        return self.ranks_by_domain[domain]

    def entry_ranks(self, source, hierarchical):
        """Return the first hop for each worker. Spread ingress over all domain members."""
        entries = np.arange(self.world, dtype=np.int32)
        if hierarchical:
            for domain, members in self.ranks_by_domain.items():
                if domain != self.domains[source]:
                    entries[list(members)] = members[source % len(members)]
        return entries


@dataclass(frozen=True, order=True)
class Quota:
    source: int
    expert: int
    worker: int
    rows: int


@dataclass(frozen=True)
class LocalPlan:
    source: int
    key: Invocation
    ids: np.ndarray
    workers: np.ndarray

    def __post_init__(self):
        ids = np.asarray(self.ids)
        workers = np.asarray(self.workers)
        if ids.ndim != 2 or not ids.shape[1] or ids.shape != workers.shape:
            raise ValueError("Expected matching [tokens, topk] IDs and workers")
        if ids.dtype.kind not in "iu" or workers.dtype.kind not in "iu":
            raise ValueError("Route IDs and workers must be integers")
        if np.any(ids < -1) or np.any(workers < -1) or not np.array_equal(ids >= 0, workers >= 0):
            raise ValueError("Masked routes require both ID and worker to be -1")
        for name, value in (("ids", ids), ("workers", workers)):
            if np.any(value > np.iinfo(np.int32).max):
                raise ValueError(f"{name} must fit int32")
            frozen = np.array(value, dtype=np.int32, copy=True, order="C")
            frozen.setflags(write=False)
            object.__setattr__(self, name, frozen)

    def slots(self):
        """Source token, TopK slot, logical expert, execution rank in source order."""
        token, slot = np.nonzero(self.ids >= 0)
        return token, slot, self.ids[token, slot], self.workers[token, slot]


def bind_source(topology, source, ids, quotas=(), key=Invocation(0, 0, 0, 0, 0)):
    """Apply only this source's sparse quotas. Home covers every remaining route."""
    ids = np.asarray(ids)
    if not 0 <= source < topology.world or ids.ndim != 2 or ids.dtype.kind not in "iu":
        raise ValueError("Invalid source or route array")
    if np.any(ids < -1) or np.any(ids >= len(topology.homes)):
        raise ValueError("Invalid logical expert ID")
    workers = np.full(ids.shape, -1, dtype=np.int32)
    valid = ids >= 0
    workers[valid] = np.asarray(topology.homes, dtype=np.int32)[ids[valid]]
    assigned = {}
    for quota in sorted(quotas):
        if (quota.source != source or not 0 <= quota.expert < len(topology.homes)
                or not 0 <= quota.worker < topology.world or quota.rows <= 0
                or quota.worker == topology.homes[quota.expert]):
            raise ValueError("Invalid source quota")
        assigned.setdefault(quota.expert, []).append(quota)
    for expert, moves in assigned.items():
        candidates = np.flatnonzero(ids.ravel() == expert)
        offset = 0
        for move in moves:
            end = offset + move.rows
            if end > candidates.size:
                raise ValueError("Replica quota exceeds this source's expert rows")
            workers.ravel()[candidates[offset:end]] = move.worker
            offset = end
    return LocalPlan(source, key, ids, workers)


@dataclass(frozen=True)
class PacketRows:
    """One row per payload, with the indices used to gather that payload lazily."""

    indices: np.ndarray
    metadata: np.ndarray


def group_packets(peer, indices, metadata):
    order = np.argsort(peer, kind="stable")
    edges = np.r_[0, np.flatnonzero(np.diff(peer[order])) + 1, len(order)]
    return {
        int(peer[order[first]]): PacketRows(indices[order[first:end]], metadata[order[first:end]])
        for first, end in zip(edges, edges[1:]) if end > first
    }


def input_packets(plan, topology, hierarchical):
    """An entry rank gets one X or dY per source token and a list of route slots."""
    token, slot, expert, worker = plan.slots()
    if not len(token):
        return {}
    entry = topology.entry_ranks(plan.source, hierarchical)[worker]
    order = np.lexsort((slot, token, entry))
    token, slot, expert, worker, entry = (value[order] for value in (token, slot, expert, worker, entry))
    changes = np.r_[True, (token[1:] != token[:-1]) | (entry[1:] != entry[:-1])]
    starts = np.flatnonzero(changes)
    rows = np.cumsum(changes) - 1
    positions = np.arange(len(rows)) - starts[rows]
    meta = np.full((len(starts), 1 + 3 * plan.ids.shape[1]), -1, dtype=np.int64)
    meta[:, 0] = token[starts]
    meta[rows, 1 + 3 * positions] = worker
    meta[rows, 2 + 3 * positions] = slot
    meta[rows, 3 + 3 * positions] = expert
    return group_packets(entry[starts], token[starts], meta)


def expand_packets(source, metadata):
    """Reconstruct route fragments inside the ingress domain."""
    triples = metadata[:, 1:].reshape(len(metadata), (metadata.shape[1] - 1) // 3, 3)
    row, fragment = np.nonzero(triples[:, :, 0] >= 0)
    worker, slot, expert = triples[row, fragment].T
    route = np.column_stack((np.full(len(row), source, dtype=np.int64), metadata[row, 0], slot, expert))
    return group_packets(worker, row, route)


def canonical_order(metadata):
    """Worker order for the token-axis MX blocks, independent of network arrival order."""
    return np.lexsort((metadata[:, 2], metadata[:, 1], metadata[:, 0], metadata[:, 3]))
