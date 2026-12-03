#!/usr/bin/env python3
# Copyright (c) 2026, Lu Lu

"""Check BF16 training with a fused shared expert against independent NPU small ops."""

import argparse
from importlib import import_module
import os
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seq", type=int, default=4096)
    parser.add_argument("--hidden", type=int, default=7168)
    parser.add_argument("--ffn", type=int, default=3072)
    parser.add_argument("--topk", type=int, default=6)
    parser.add_argument("--expert-per-rank", type=int, default=6)
    parser.add_argument("--seed", type=int, default=20260825)
    parser.add_argument("--routing-mode", choices=("balanced", "random"), default="balanced")
    parser.add_argument("--save-gmm1-output", choices=("bf16", "mxfp8", "none"), default="bf16")
    parser.add_argument("--save-shared-gate-up", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--save-dispatched-x", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--output", type=Path, required=True)
    parser.set_defaults(
        data_profile="random", inference=False, topk_weight_dtype="bf16", topk_weight_values="bf16-rounded",
        routed_scaling_factor=1.5, swiglu_limit=10.0,
    )
    return parser.parse_args()


def run_check(args, group, report_group, device):
    import torch
    from cann_ops_nn import clipped_swiglu, clipped_swiglu_grad
    from deep_ep_experimental.megamoe import SymmBuffer, bf16_mega_moe

    from accuracy import combine_baseline
    from npu_baseline import run_baseline, run_shared_bf16_reference
    from precision_metrics import compare_bits
    from test_mega_moe import make_inputs

    swiglu_args = dict(
        group_index=None, dim=-1, alpha=1.0, limit=args.swiglu_limit, bias=0.0, interleaved=False, clamp_mode=0
    )

    class ClippedSwiGLU(torch.autograd.Function):
        @staticmethod
        def forward(ctx, gate_up):
            ctx.save_for_backward(gate_up)
            return clipped_swiglu(gate_up, **swiglu_args)

        @staticmethod
        def backward(ctx, grad):
            (gate_up,) = ctx.saved_tensors
            grad = grad.contiguous()
            try:
                return clipped_swiglu_grad(grad, gate_up, **swiglu_args)
            except TypeError as error:
                if "_clipped_swiglu_grad() takes 2 positional arguments" not in str(error):
                    raise
                # Some CANN wheels expose keyword-only attributes through the implementation.
                op = import_module("cann_ops_nn.ops.activation.clipped_swiglu_grad.clipped_swiglu_grad")
                return op._clipped_swiglu_grad(grad, gate_up, **swiglu_args)

    def activate(gate, up):
        return ClippedSwiGLU.apply(torch.cat((gate, up), dim=-1))

    rank, world = group.rank(), group.size()
    inputs = make_inputs(args, rank, world)
    partial = run_baseline(inputs, device, rank * args.expert_per_rank, args.save_gmm1_output, args.swiglu_limit)
    reference = combine_baseline(partial, args, rank, world, device, group=report_group)
    reference["counts"] = partial["counts"].int()
    capacity = int(inputs["all_counts"].reshape(world, args.expert_per_rank).sum(dim=1).max())
    rows = slice(rank * args.seq, (rank + 1) * args.seq)
    x, ids, p, dy = (inputs[name][rows].to(device) for name in ("x", "ids", "p", "dy"))
    w1, w2 = (inputs[name].to(device) for name in ("w1", "w2"))
    del inputs, partial
    rng = torch.Generator().manual_seed(args.seed + 758)
    shared_w1, shared_w2 = (
        (torch.randn(shape, generator=rng) / shape[-1] ** 0.5).bfloat16().to(device)
        for shape in ((1, 2 * args.ffn, args.hidden), (1, args.hidden, args.ffn))
    )
    leaves = (x, p, w1, w2, shared_w1, shared_w2)
    for tensor in leaves:
        tensor.requires_grad_()

    sy, sdx, sdw1, sdw2 = run_shared_bf16_reference(x, shared_w1, shared_w2, dy, activate)
    reference["y"] = (reference["y"].float() + sy.cpu().float()).bfloat16()
    reference["dx"] = (reference["dx"].float() + sdx.cpu().float()).bfloat16()
    reference.update(shared_dw1=sdw1.cpu(), shared_dw2=sdw2.cpu())

    buffer = SymmBuffer(
        group, args.expert_per_rank * world, args.seq, args.topk, args.hidden, args.ffn,
        mma_type="bf16xbf16", need_grad=True, max_recv_tokens=capacity, num_shared_experts=1,
        gmm1_save_type=args.save_gmm1_output, save_shared_gate_up=args.save_shared_gate_up,
        save_dispatched_x=args.save_dispatched_x, ranks_per_node=int(os.environ["LOCAL_WORLD_SIZE"]),
    )
    buffer.x, buffer.topk_idx, buffer.topk_weights = x, ids, p
    y = torch.empty_like(x)
    counts = torch.zeros(args.expert_per_rank, dtype=torch.int32, device=device)
    bf16_mega_moe(
        y, w1, w2, buffer, shared_w1, shared_w2,
        cumulative_local_expert_recv_stats=counts, activation_clamp=args.swiglu_limit,
    )
    grads = torch.autograd.grad(y, leaves, dy)
    names = ("dx", "dtopk_weights", "dw1", "dw2", "shared_dw1", "shared_dw2")
    outputs = dict(y=y, counts=counts, **dict(zip(names, grads, strict=True)))
    checks = {name: compare_bits(value, reference[name]) for name, value in outputs.items()}
    buffer.destroy()
    return {"rank": rank, "bitwise": checks, "passed": all(check["passed"] for check in checks.values())}


def main():
    args = parse_args()
    import torch
    import torch.distributed as dist
    import torch_npu  # noqa: F401

    from precision_metrics import write_report

    device = torch.device("npu", int(os.environ["LOCAL_RANK"]))
    torch.npu.set_device(device)
    dist.init_process_group("hccl")
    try:
        report_group = dist.new_group(backend="gloo")
        result = run_check(args, dist.group.WORLD, report_group, device)
        ranks = [None] * dist.get_world_size()
        dist.all_gather_object(ranks, result, group=report_group)
        passed = all(rank["passed"] for rank in ranks)
        if dist.get_rank() == 0:
            args.output.mkdir(parents=True, exist_ok=True)
            config = {key: value for key, value in vars(args).items() if key != "output"}
            path = args.output / "report.json"
            write_report(path, {"passed": passed, "world_size": len(ranks), "config": config, "ranks": ranks})
            print(f"BF16 shared bitwise {'PASS' if passed else 'FAIL'} {path}", flush=True)
    finally:
        dist.destroy_process_group()
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
