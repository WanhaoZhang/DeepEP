"""Exercise the portable EP protocol on one allocated 950DT node."""

import argparse
import datetime
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch_npu  # Registers the HCCL backend and the NPU device.

from deep_ep_experimental.megamoe.paged_transport import ExchangeStats, HierarchicalTransport
from deep_ep_experimental.megamoe.portable_mxfp8 import PortableMegaMoe
from deep_ep_experimental.megamoe.topology_plan import Invocation, Quota, Topology, bind_source


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--transport-only", action="store_true")
    args = parser.parse_args()
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("hccl", timeout=datetime.timedelta(seconds=75))
    try:
        rank, world = dist.get_rank(), dist.get_world_size()
        if world != 4:
            raise ValueError("The smoke fixture uses four ranks and two local communication domains")
        device = torch.device("npu", int(os.environ["LOCAL_RANK"]))
        topology = Topology((0, 0, 1, 1), (0, 1, 2, 3))
        domain = None
        for members in topology.ranks_by_domain.values():
            group = dist.new_group(list(members), timeout=datetime.timedelta(seconds=75))
            if rank in members:
                domain = group
        transport = HierarchicalTransport(topology, dist.group.WORLD, domain, page_bytes=8192)
        rank_ids = ([[2, 3], [2, 0], [3, 1]], [], [[0, 1]], [[2, 1], [2, 3]])[rank]
        ids = np.asarray(rank_ids, dtype=np.int32).reshape(-1, 2)
        key = Invocation(0, 0, 0, 0, 0)
        quota = (Quota(0, 2, 1, 1),) if rank == 0 else ()
        plan = bind_source(topology, rank, ids, quota, key)
        stats = ExchangeStats(), ExchangeStats()
        hidden = ffn = 256
        x = torch.linspace(-1.0, 1.0, max(1, len(ids) * hidden), device=device)[:len(ids) * hidden]
        x = x.reshape(len(ids), hidden).bfloat16()
        encoded, receipt = transport.dispatch(x, plan, hierarchical=True, statistics=stats)
        direct, direct_receipt = transport.dispatch(x, plan, hierarchical=False)
        receipt.check_replay(direct_receipt)
        assert torch.equal(encoded, direct)
        recovered = transport.combine_routes(encoded, receipt, plan)
        assert torch.equal(recovered, x.unsqueeze(1).expand(-1, 2, -1))
        report = {
            "rank": rank, "routed_rows": len(encoded), "ep": world, "domains": list(topology.domains),
            "transport": "HCCL", "page_bytes": transport.pager.page_bytes,
            "ingress": vars(stats[0]), "fanout": vars(stats[1]),
        }
        if not args.transport_only:
            torch.manual_seed(20261203 + rank)
            w1 = (torch.randn(1, 2 * ffn, hidden, device=device) * 0.1).bfloat16().requires_grad_()
            w2 = (torch.randn(1, hidden, ffn, device=device) * 0.1).bfloat16().requires_grad_()
            x.requires_grad_()
            p = x.new_full(ids.shape, 0.7).requires_grad_()
            replicas = ((2, 1),)
            results = []
            for hierarchical in (False, True):
                layer = PortableMegaMoe(transport, hidden, ffn, hierarchical=hierarchical, mx_wire=True)
                out = layer(x, p, w1, w2, plan, replicas)
                result = (out, *torch.autograd.grad(out, (x, p, w1, w2), torch.ones_like(out)))
                assert all(torch.isfinite(value).all().item() for value in result)
                results.append(result)
            assert all(torch.equal(a, b) for a, b in zip(*results))
            report["training"] = "Y/dX/dP/dW1/dW2 bitwise against the same physical direct plan"
        dist.barrier()
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / f"rank-{rank}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
