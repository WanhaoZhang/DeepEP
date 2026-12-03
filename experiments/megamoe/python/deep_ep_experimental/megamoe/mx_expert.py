"""Unfused P1 expert math for the portable transport and its CPU reference."""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class MxRows:
    data: torch.Tensor
    scales: torch.Tensor  # Raw E8M0 bytes in [rows, K/64, 2] order.

    def decode(self):
        exponent = self.scales.flatten(1).float() - 127.0
        return self.data.float() * torch.exp2(exponent).repeat_interleave(32, dim=1)

    def pack(self):
        return torch.cat((self.data.view(torch.uint8), self.scales.flatten(1)), dim=1)

    @classmethod
    def unpack(cls, wire, width):
        return cls(wire[:, :width].contiguous().view(torch.float8_e4m3fn),
                   wire[:, width:].contiguous().reshape(len(wire), width // 64, 2))


def _cpu_encode(values, maximum, *, round_bf16=False):
    exponent = maximum.clamp_min(torch.finfo(torch.float32).tiny).log2().floor().sub(8).clamp(-127, 127)
    exponent = torch.where(maximum == 0, -127, exponent)
    normalized = values.float() * (torch.exp2(-exponent).bfloat16().float()
                                   if round_bf16 else torch.exp2(-exponent))
    if round_bf16:
        normalized = normalized.bfloat16().float()
    return normalized.clamp(-448, 448).to(torch.float8_e4m3fn), (exponent + 127).to(torch.uint8)


def feature_quant(value, *, saved_state=False):
    rows, width = value.shape
    if value.device.type == "npu" and rows and not saved_state:
        import torch_npu

        data, scale = torch_npu.npu_dynamic_mx_quant(
            value.contiguous(), axis=-1, round_mode="rint", dst_type=torch.float8_e4m3fn,
        )
        return MxRows(data, scale.view(torch.uint8))
    blocks = value.reshape(rows, width // 32, 32)
    data, scale = _cpu_encode(blocks, blocks.float().abs().amax(-1, keepdim=True), round_bf16=saved_state)
    return MxRows(data.reshape_as(value), scale.reshape(rows, width // 64, 2))


def token_quant(value):
    pad = (-len(value)) % 64
    return feature_quant(torch.nn.functional.pad(value.T.contiguous(), (0, pad)))


def block_weight(weight):
    rows, cols = weight.shape
    if weight.device.type == "npu":
        import torch_npu

        data, scale, transposed_scale = torch_npu.npu_dynamic_block_mx_quant(
            weight.contiguous(), dst_type=torch.float8_e4m3fn, round_mode="rint",
        )
        scales = scale.view(torch.uint8).reshape(rows, cols // 64, 2)
        scales_t = transposed_scale.transpose(-3, -2).contiguous().view(torch.uint8).reshape(cols, rows // 64, 2)
    else:
        blocks = weight.reshape(rows // 32, 32, cols // 32, 32)
        data, scale = _cpu_encode(blocks, blocks.float().abs().amax((1, 3), keepdim=True))
        data = data.reshape_as(weight)
        scale = scale[:, 0, :, 0]
        scales = scale.repeat_interleave(32, 0).reshape(rows, cols // 64, 2)
        scales_t = scale.T.repeat_interleave(32, 0).reshape(cols, rows // 64, 2)
    data_t = data.view(torch.uint8).T.contiguous().view(data.dtype)
    return MxRows(data, scales), MxRows(data_t, scales_t)


def gemm(a, b):
    if a.data.device.type == "npu":
        import torch_npu

        dtype = torch_npu.float8_e8m0fnu
        return torch_npu.npu_quant_matmul(
            a.data, b.data.T, b.scales.view(torch.float8_e8m0fnu).transpose(0, 1),
            pertoken_scale=a.scales.view(torch.float8_e8m0fnu), output_dtype=torch.bfloat16,
            scale_dtype=dtype, pertoken_scale_dtype=dtype, group_sizes=[1, 1, 32],
        )
    return (a.decode() @ b.decode().T).bfloat16()


def _silu(gate):
    return gate / (1.0 + torch.exp(-gate))


def expert_forward(x, p, w1, w2, clip):
    raw = gemm(x, w1)
    gate, up = raw.float().chunk(2, dim=-1)
    if clip:
        clipped = (gate > clip, up < -clip, up > clip)
        gate, up = gate.clamp_max(clip), up.clamp(-clip, clip)
    else:
        clipped = None
    v = (_silu(gate) * up * p.float()).bfloat16()
    y = gemm(feature_quant(v), w2)
    return y, (feature_quant(raw, saved_state=True), clipped)


def expert_backward(dy, x_for_wgrad, dy_for_wgrad, p, w1_t, w2_t, state, clip):
    raw, clipped = state
    gate, up = raw.decode().bfloat16().float().chunk(2, dim=-1)
    if clipped is not None:
        gate_hi, up_lo, up_hi = clipped
        gate = torch.where(gate_hi, clip, gate).clamp_max(clip)
        up = torch.where(up_hi, clip, torch.where(up_lo, -clip, up)).clamp(-clip, clip)
    h = _silu(gate)
    a = h * up
    d = gemm(dy, w2_t).float()
    da = d * p.float()
    sigmoid = torch.ones_like(gate) / (1.0 + torch.exp(-gate))
    dg = (da * up) * (sigmoid * (1 + gate * (1 - sigmoid)))
    du = da * h
    if clipped is not None:
        dg, du = dg * ~gate_hi, du * ~(up_lo | up_hi)
    dz = torch.cat((dg, du), -1).bfloat16()
    dp = (d * a).sum(-1, keepdim=True).to(p.dtype)
    dx = gemm(feature_quant(dz), w1_t)
    dw2 = gemm(token_quant(dy_for_wgrad), token_quant((a * p.float()).bfloat16()))
    dw1 = gemm(token_quant(dz), token_quant(x_for_wgrad))
    return dx, dp, dw1, dw2
