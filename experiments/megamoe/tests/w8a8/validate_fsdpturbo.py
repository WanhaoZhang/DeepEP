"""Check the real FSDPTurbo dispatcher and eFSDP against unsharded EP training."""

import argparse
import json
from datetime import timedelta
from os import environ
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch_npu
from torch.distributed.tensor import DTensor
from torch.distributed.device_mesh import init_device_mesh
from torch.utils.checkpoint import checkpoint

from deep_ep_experimental.megamoe.fsdpturbo_adapter import install_p1_dispatcher, portable_p1
from deep_ep_experimental.megamoe.paged_transport import HierarchicalTransport
from deep_ep_experimental.megamoe.portable_mxfp8 import PortableMegaMoe
from deep_ep_experimental.megamoe.topology_plan import Invocation, Quota, Topology, bind_source
from fsdp_turbo.distributed.expert_parallel.expert_fully_shard_parallel import expert_fully_shard_modules
from fsdp_turbo.distributed.expert_parallel.expert_parallel import expert_parallelize_modules
from fsdp_turbo.fsdp_turbo_config import EPPlanConfig, FSDPPlanConfig


class Model(torch.nn.Module):
    def __init__(self, w1, w2):
        super().__init__()
        self.experts = torch.nn.Module()
        self.experts.num_experts = w1.shape[0]
        self.experts.gate_up_proj = torch.nn.Parameter(w1.clone())
        self.experts.down_proj = torch.nn.Parameter(w2.clone())

    def forward(self, x, ids, p):
        return self.experts(x, ids, p) + x * 0.125


def install(model, mesh, version):
    group = mesh.get_group()
    rank = dist.get_rank(group)
    topology = Topology((0, 0), (0, 0, 1, 1))
    transport = HierarchicalTransport(topology, group, page_bytes=8192)
    operator = PortableMegaMoe(transport, 64, 64, hierarchical=False, clip=2.0)

    def plan_for(ids, _group):
        quotas = (Quota(rank, 0, 1, 2),)
        key = Invocation(version[0], 0, 0, 0, version[0])
        return bind_source(topology, rank, ids.cpu().numpy(), quotas, key), ((0, 1),)

    name = install_p1_dispatcher(model.experts, execute=portable_p1(operator, plan_for),
                                 route_weight_placement="pre-down")
    plan = EPPlanConfig(apply_modules=["experts"], apply_efsdp_modules=["experts"],
                        dispatcher=name, gradient_divide_factor=2.0, enable_efsdp_prefetch=False)
    expert_parallelize_modules(model, mesh, plan)
    return plan


def full(tensor):
    return tensor.full_tensor() if isinstance(tensor, DTensor) else tensor


def check(args):
    index = int(environ["LOCAL_RANK"])
    torch.npu.set_device(index)
    device = torch.device("npu", index)
    dist.init_process_group("hccl", timeout=timedelta(seconds=100))
    rank = dist.get_rank()
    try:
        assert dist.get_world_size() == 4
        mesh = init_device_mesh("npu", (2, 2), mesh_dim_names=("efsdp", "ep"))
        efsdp_group = mesh["efsdp"].get_group()
        generator = torch.Generator().manual_seed(20261203)
        w1 = (0.13 * torch.randn(4, 128, 64, generator=generator)).to(device, torch.bfloat16)
        w2 = (0.13 * torch.randn(4, 64, 64, generator=generator)).to(device, torch.bfloat16)
        reference, model = Model(w1, w2), Model(w1, w2)
        version = [0]
        install(reference, mesh["ep"], version)
        plan = install(model, mesh["ep"], version)
        fully_shard = FSDPPlanConfig(param_dtype="bfloat16", reduce_dtype="float32")
        expert_fully_shard_modules(model, mesh["efsdp"], plan, fully_shard)
        reference_opt = torch.optim.SGD(reference.parameters(), lr=0.015625, foreach=False)
        actual_opt = torch.optim.SGD(model.parameters(), lr=0.015625, foreach=False)

        results = []
        for step in range(2):
            version[0] = step
            rng = torch.Generator().manual_seed(37 + 7 * rank + step)
            ids = torch.as_tensor(np.tile([[0, 2], [0, 3], [1, 2], [1, 3]], (1, 2, 1)), device=device)
            x = torch.randn((1, 8, 64), generator=rng).to(device, torch.bfloat16).requires_grad_()
            p = torch.rand((1, 8, 2), generator=rng).to(device, torch.bfloat16).requires_grad_()
            x_ref, p_ref = x.detach().clone().requires_grad_(), p.detach().clone().requires_grad_()
            y_ref = reference(x_ref, ids, p_ref)
            replay = args.recompute and step == 1
            y = checkpoint(model, x, ids, p, use_reentrant=False) if replay else model(x, ids, p)
            dy = torch.randn((1, 8, 64), generator=rng).to(device, torch.bfloat16) / 16
            torch.testing.assert_close(y, y_ref, atol=0, rtol=0)
            y_ref.backward(dy)
            y.backward(dy)
            torch.testing.assert_close(x.grad, x_ref.grad, atol=0, rtol=0)
            torch.testing.assert_close(p.grad, p_ref.grad, atol=0, rtol=0)
            errors = []
            for expected, observed in zip(reference.parameters(), model.parameters()):
                local = expected.grad.to_local()
                summed = local.float()
                dist.all_reduce(summed, group=efsdp_group)
                local.copy_(summed.mul_(0.5))
                expected_grad, observed_grad = full(expected.grad), full(observed.grad)
                errors.append((expected_grad.float() - observed_grad.float()).abs().max().item())
                torch.testing.assert_close(observed_grad, expected_grad, atol=0, rtol=0)
            reference_opt.step()
            actual_opt.step()
            for expected, observed in zip(reference.parameters(), model.parameters()):
                torch.testing.assert_close(full(observed), full(expected), atol=0, rtol=0)
            reference_opt.zero_grad(set_to_none=True)
            actual_opt.zero_grad(set_to_none=True)
            results.append({"step": step, "checkpoint": replay, "gradient_max_abs": errors})

        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / f"rank-{rank}.json").write_text(json.dumps({
            "backend": "hccl", "ep": 2, "efsdp": 2, "fsdp_implementation": "native",
            "torch": torch.__version__, "torch_npu": torch_npu.__version__, "result": results,
        }, indent=2) + "\n")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--recompute", action="store_true")
    check(parser.parse_args())
