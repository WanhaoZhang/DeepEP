"""Bounded, blocking torch.distributed transport for the MXFP8 EP prototype.

Counts are one word per peer. Each active round owns one send and one receive
page. A domain ingress forwards its current page before accepting a new page.
"""

from dataclasses import dataclass

import numpy as np
import torch
import torch.distributed as dist

from .topology_plan import canonical_order, expand_packets, group_packets, input_packets


def matching_peers(rank, size):
    """Self followed by the round-robin perfect matchings, with a bye for odd sizes."""
    ring = size - 1 if size % 2 == 0 else size
    peers = [rank]
    for turn in range(ring):
        peer = turn if rank == ring else ring if rank == turn else (2 * turn - rank) % ring
        peers.append(peer if peer < size else None)
    return peers


@dataclass
class ExchangeStats:
    sent_payload_bytes: int = 0
    sent_metadata_bytes: int = 0
    sent_pages: int = 0
    largest_page_bytes: int = 0

    def add(self, rows, payload_bytes, metadata_bytes):
        self.sent_payload_bytes += rows * payload_bytes
        self.sent_metadata_bytes += rows * metadata_bytes
        self.sent_pages += rows > 0
        self.largest_page_bytes = max(self.largest_page_bytes, rows * (payload_bytes + metadata_bytes))


class PeerPager:
    def __init__(self, group, page_bytes):
        self.group = group
        self.ranks = tuple(dist.get_process_group_ranks(group))
        self.rank = dist.get_rank(group)
        self.page_bytes = int(page_bytes)
        if self.rank < 0 or self.page_bytes <= 0:
            raise ValueError("Page exchange requires membership and positive page_bytes")

    def exchange(self, values, packets, meta_width, sink, *, every_round=False, stats=None):
        """Send packets keyed by group rank and consume incoming pages synchronously."""
        peers = matching_peers(self.rank, len(self.ranks))
        payload_bytes = values.size(1) * values.element_size()
        metadata_bytes = meta_width * 8
        capacity = self.page_bytes // (payload_bytes + metadata_bytes)
        if capacity < 1:
            raise ValueError("A page must hold at least one payload and its metadata")
        if any(peer < 0 or peer >= len(self.ranks) for peer in packets):
            raise ValueError("Packet recipient is outside the process group")

        sends = [len(packets[i].indices) if i in packets else 0 for i in range(len(self.ranks))]
        send_counts = torch.tensor(sends, dtype=torch.int64, device=values.device)
        recv_counts = torch.empty_like(send_counts)
        dist.all_to_all_single(recv_counts, send_counts, group=self.group)
        receives = recv_counts.cpu().tolist()
        rounds = [
            (max(sends[peer], receives[peer]) + capacity - 1) // capacity if peer is not None else 0
            for peer in peers
        ]
        if every_round:
            # Every rank, including a bye or a zero-row participant, must enter
            # the same number of nested domain exchanges.
            rounds_device = torch.tensor(rounds, dtype=torch.int64, device=values.device)
            dist.all_reduce(rounds_device, op=dist.ReduceOp.MAX, group=self.group)
            rounds = rounds_device.cpu().tolist()

        for peer, count in zip(peers, rounds):
            for page in range(count):
                first = page * capacity
                outgoing = max(0, min(capacity, sends[peer] - first)) if peer is not None else 0
                incoming = max(0, min(capacity, receives[peer] - first)) if peer is not None else 0
                if outgoing:
                    packet = packets[peer]
                    indices = torch.as_tensor(packet.indices[first:first + outgoing], device=values.device)
                    payload = values.index_select(0, indices)
                    metadata = torch.from_numpy(packet.metadata[first:first + outgoing]).to(values.device)
                if peer == self.rank:
                    if outgoing:
                        sink(peer, metadata, payload)
                        del metadata, payload
                    elif every_round:
                        sink(None, None, None)
                    continue

                recv_ops, send_ops = [], []
                if incoming:
                    meta_in = torch.empty((incoming, meta_width), dtype=torch.int64, device=values.device)
                    payload_in = values.new_empty((incoming, values.size(1)))
                    recv_ops = [dist.P2POp(dist.irecv, tensor, self.ranks[peer], group=self.group)
                                for tensor in (meta_in, payload_in)]
                if outgoing:
                    send_ops = [dist.P2POp(dist.isend, tensor, self.ranks[peer], group=self.group)
                                for tensor in (metadata, payload)]
                    if stats is not None:
                        stats.add(outgoing, payload_bytes, metadata_bytes)
                ops = send_ops + recv_ops if peer is not None and self.rank < peer else recv_ops + send_ops
                if ops:
                    for request in dist.batch_isend_irecv(ops):
                        request.wait()
                if incoming:
                    sink(peer, meta_in, payload_in)
                elif every_round:
                    sink(None, None, None)
                # The sink retires the previous receive page before exchange resumes.
                if outgoing:
                    del metadata, payload
                if incoming:
                    del meta_in, payload_in


@dataclass(frozen=True)
class DispatchReceipt:
    key: object
    metadata: np.ndarray

    def check_replay(self, original):
        if self.key != original.key or not np.array_equal(self.metadata, original.metadata):
            raise ValueError("Replay changed the invocation or the physical token order")


def _ordered_rows(values, key, rows, fragments):
    if not fragments:
        metadata = np.empty((0, 4), dtype=np.int64)
        output = values.new_empty((0, values.size(1)))
    else:
        metadata = np.concatenate(fragments)
        order = canonical_order(metadata)
        output = torch.cat(rows).index_select(0, torch.as_tensor(order, device=values.device))
        metadata = metadata[order]
    metadata.setflags(write=False)
    return output, DispatchReceipt(key, metadata)


class HierarchicalTransport:
    def __init__(self, topology, group, domain_group=None, *, page_bytes=2**20):
        """The caller creates domain groups in common order before entering this transport."""
        self.topology = topology
        self.pager = PeerPager(group, page_bytes)
        self.rank = self.pager.rank
        if topology.world != len(self.pager.ranks):
            raise ValueError("Topology size must match the expert process group")
        domain = topology.members(topology.domains[self.rank])
        self.domain = PeerPager(domain_group, page_bytes) if domain_group is not None else None
        if self.domain and self.domain.ranks != tuple(self.pager.ranks[index] for index in domain):
            raise ValueError("Ingress group must match this rank's topology domain in EP order")
        self.local_rank = {rank: index for index, rank in enumerate(domain)}

    def dispatch(self, values, plan, *, hierarchical, statistics=None):
        """Return worker rows and immutable [source, token, slot, expert] metadata."""
        if plan.source != self.rank or values.ndim != 2 or values.size(0) != len(plan.ids):
            raise ValueError("Local plan does not match the source or its payload")
        if (np.any(plan.workers >= self.topology.world) or np.any(plan.ids >= len(self.topology.homes))):
            raise ValueError("Local plan has an invalid destination or expert")
        if hierarchical and self.domain is None:
            raise ValueError("A domain process group is required for hierarchical exchange")
        ingress_stats, fanout_stats = statistics if statistics is not None else (None, None)
        rows, fragments = [], []

        def append_final(_peer, meta, data):
            rows.append(data)
            fragments.append(meta.cpu().numpy())

        def ingress(peer, meta, data):
            if meta is None:
                outgoing = {}
                data = values.new_empty((0, values.size(1)))
            else:
                outgoing = expand_packets(peer, meta.cpu().numpy())
            if hierarchical:
                outgoing = {self.local_rank[rank]: items for rank, items in outgoing.items()}
                self.domain.exchange(data, outgoing, 4, append_final, stats=fanout_stats)
            elif self.rank in outgoing:
                local = outgoing[self.rank]
                append_final(peer, torch.from_numpy(local.metadata),
                             data.index_select(0, torch.as_tensor(local.indices, device=data.device)))

        packets = input_packets(plan, self.topology, hierarchical)
        self.pager.exchange(values, packets, 1 + 3 * plan.ids.shape[1], ingress,
                            every_round=hierarchical, stats=ingress_stats)
        return _ordered_rows(values, plan.key, rows, fragments)

    def dispatch_route_values(self, values, plan):
        """Send distinct values such as p that cannot be deduplicated per source token."""
        if values.ndim != 3 or tuple(values.shape[:2]) != plan.ids.shape or plan.source != self.rank:
            raise ValueError("Expected one value for every source route slot")
        token, slot, expert, worker = plan.slots()
        metadata = np.column_stack((np.full(len(token), self.rank), token, slot, expert))
        packets = group_packets(worker, token * plan.ids.shape[1] + slot, metadata)
        rows, fragments = [], []

        def append(_peer, meta, data):
            rows.append(data)
            fragments.append(meta.cpu().numpy())

        values = values.reshape(-1, values.size(2))
        self.pager.exchange(values, packets, 4, append)
        return _ordered_rows(values, plan.key, rows, fragments)

    def combine_routes(self, values, receipt, plan, *, statistics=None):
        """Restore one result for each live source slot, preserving TopK summation order."""
        if (receipt.key != plan.key or plan.source != self.rank or values.ndim != 2
                or values.size(0) != len(receipt.metadata)):
            raise ValueError("Return payload does not match the dispatch receipt or invocation")
        source, token, slot, _ = receipt.metadata.T
        packets = group_packets(source, np.arange(len(source), dtype=np.int64), np.column_stack((token, slot)))
        output = values.new_zeros((*plan.ids.shape, values.size(1)))
        visited = np.zeros(plan.ids.shape, dtype=bool)

        def restore(peer, meta, data):
            dest_token, dest_slot = meta.cpu().numpy().T
            if (np.any(dest_token < 0) or np.any(dest_token >= visited.shape[0])
                    or np.any(dest_slot < 0) or np.any(dest_slot >= visited.shape[1])):
                raise ValueError("Return packet slot out of range")
            offsets = dest_token * visited.shape[1] + dest_slot
            if (np.unique(offsets).size != len(offsets) or visited[dest_token, dest_slot].any()
                    or not np.all(plan.workers[dest_token, dest_slot] == peer)):
                raise ValueError("Unexpected or duplicate route return")
            visited[dest_token, dest_slot] = True
            output.view(-1, values.size(1)).index_copy_(
                0, torch.as_tensor(offsets, device=values.device), data,
            )

        self.pager.exchange(values, packets, 2, restore, stats=statistics)
        if not np.array_equal(visited, plan.ids >= 0):
            raise ValueError("Missing route return")
        return output
