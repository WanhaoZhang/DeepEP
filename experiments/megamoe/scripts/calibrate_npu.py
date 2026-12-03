"""Measure standalone 950DT MXFP8 GEMM shapes for the frozen P1 POC."""

import argparse
import json
from pathlib import Path
from statistics import median

import torch
import torch_npu


def event_ms(fn, warmup, samples):
    for _ in range(warmup):
        result = fn()
    torch.npu.synchronize()
    elapsed = []
    for _ in range(samples):
        start, end = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
        start.record()
        result = fn()
        end.record()
        end.synchronize()
        elapsed.append(start.elapsed_time(end))
    return elapsed


def quant(value):
    return torch_npu.npu_dynamic_mx_quant(
        value, axis=-1, round_mode="rint", dst_type=torch.float8_e4m3fn,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--hidden", default=7168, type=int)
    parser.add_argument("--ffn", default=2560, type=int)
    parser.add_argument("--rows", default=(256, 1024, 4096), type=int, nargs="+")
    parser.add_argument("--warmup", default=5, type=int)
    parser.add_argument("--samples", default=15, type=int)
    args = parser.parse_args()
    if min(*args.rows, args.hidden, args.ffn, args.samples, args.warmup) < 1 or any(
        value % 64 for value in (*args.rows, args.hidden, args.ffn)
    ):
        raise ValueError("Use positive 64-aligned shapes and positive warmup/sample counts")
    torch.npu.set_device(0)
    torch.manual_seed(20261203)
    h, f = args.hidden, args.ffn
    dtype = torch_npu.float8_e8m0fnu
    curves = {}
    for rows in args.rows:
        specs = {
            "gmm1": (rows, 2 * f, h), "gmm2": (rows, h, f),
            "dgrad2": (rows, f, h), "dgrad1": (rows, h, 2 * f),
            "wgrad2": (h, f, rows), "wgrad1": (2 * f, h, rows),
        }
        row = {}
        for name, (m, n, k) in specs.items():
            a, sa = quant(torch.randn((m, k), device="npu", dtype=torch.bfloat16))
            b, sb = quant(torch.randn((n, k), device="npu", dtype=torch.bfloat16))
            elapsed = event_ms(lambda: torch_npu.npu_quant_matmul(
                a, b.T, sb.transpose(0, 1), pertoken_scale=sa, output_dtype=torch.bfloat16,
                scale_dtype=dtype, pertoken_scale_dtype=dtype, group_sizes=[1, 1, 32],
            ), args.warmup, args.samples)
            row[name] = dict(mnk=[m, n, k], event_ms=elapsed,
                             p50_tflops=(2 * m * n * k) / (median(elapsed) * 1e9))
        value = torch.randn((rows, h), device="npu", dtype=torch.bfloat16)
        row["feature_quant_ms"] = event_ms(lambda: quant(value), args.warmup, args.samples)
        row["token_quant_with_transpose_ms"] = event_ms(
            lambda: quant(value.T.contiguous()), args.warmup, args.samples,
        )
        row["tensor_copy_ms"] = event_ms(lambda: value.clone(), args.warmup, args.samples)
        curves[str(rows)] = row
    args.output.write_text(json.dumps({
        "hidden": h, "ffn": f, "torch": torch.__version__, "torch_npu": torch_npu.__version__,
        "device": torch.npu.get_device_name(0), "gemm": "standalone dense with resident MX operands",
        "warmup": args.warmup, "samples": args.samples, "curves": curves,
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
