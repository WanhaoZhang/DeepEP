# Copyright (c) 2026, Lu Lu
# Modified by xixing 2026

"""Autograd and per-call state for the W8A8 training path."""

import math

import torch
from torch.autograd.function import once_differentiable

from .api import _extension


def _quantize(value):
    import torch_npu

    width = value.shape[-1]
    data, scale = torch_npu.npu_dynamic_mx_quant(
        value.contiguous().view(-1, width), axis=-1, round_mode="rint", dst_type=torch.float8_e4m3fn
    )
    return data.reshape(value.shape), scale.view(torch.float8_e8m0fnu).reshape(*value.shape[:-1], width // 64, 2)


def _shared_operand(value):
    q, s = _quantize(value.reshape(-1, value.shape[-1]))
    return q, s.view(torch.uint8).flatten(1)


def _shared_w1_transposed(w1):
    gate, up = w1[0].chunk(2)
    return _shared_operand(torch.cat((gate.T, up.T)))


def _token_operand(x):
    from torch.nn.functional import pad

    return _shared_operand(pad(x.T.contiguous(), (0, -x.shape[0] % 64)))


def _shared_matmul(left, right):
    import torch_npu

    a, sa = left
    w, sw = right
    return torch_npu.npu_quant_matmul(
        a,
        w.T,
        sw.view(w.shape[0], -1, 2).transpose(0, 1),
        pertoken_scale=sa.view(a.shape[0], -1, 2),
        output_dtype=torch.bfloat16,
        scale_dtype=torch_npu.float8_e8m0fnu,
        pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
        group_sizes=[1, 1, 32],
    )


def shared_expert_backward(x, w1, w2, gate_up, dy, activation):
    """Framework-side MXFP8 adjoint. The caller supplies its SwiGLU and clip gradient."""
    gate_weight, up_weight = w1[0].chunk(2)
    if gate_up is None:
        qx = _shared_operand(x)
        gate, up = (_shared_matmul(qx, _shared_operand(w)) for w in (gate_weight, up_weight))
    else:
        gate, up = gate_up.unbind()
    dh = _shared_matmul(_shared_operand(dy), _shared_operand(w2[0].T))
    with torch.enable_grad():
        gate = gate.detach().requires_grad_()
        up = up.detach().requires_grad_()
        hp = activation(gate.float(), up.float()).bfloat16()
        dg, du = torch.autograd.grad(hp, (gate, up), dh)
    dw2 = _shared_matmul(_token_operand(dy), _token_operand(hp.detach()))
    xt = _token_operand(x)
    dw1 = torch.cat([_shared_matmul(_token_operand(dz), xt) for dz in (dg, du)])
    dxg = _shared_matmul(_shared_operand(dg), _shared_operand(gate_weight.T))
    dxu = _shared_matmul(_shared_operand(du), _shared_operand(up_weight.T))
    return dxg + dxu, dw1.unsqueeze(0), dw2.unsqueeze(0)


def enqueue_shared_backward(stream, activation, x, w1, w2, gate_up, dy):
    caller = torch.npu.current_stream(x.device)
    stream.wait_stream(caller)
    with torch.npu.stream(stream):
        for value in (x, w1, w2, gate_up, dy):
            if value is not None:
                value.record_stream(stream)
        grads = shared_expert_backward(x, w1, w2, gate_up, dy, activation)
        done = stream.record_event()

    def finish():
        caller.wait_event(done)
        for grad in grads:
            grad.record_stream(caller)
        return grads

    return finish


def enqueue_shared_forward(stream, activation, x, w1, w2, save):
    """Run external shared projections, optionally handing Gate/Up to native backward."""
    caller = torch.npu.current_stream(x.device)
    stream.wait_stream(caller)
    with torch.npu.stream(stream):
        for value in (x, w1, w2):
            value.record_stream(stream)
        qx = _shared_operand(x)
        gate, up = (_shared_matmul(qx, _shared_operand(w)) for w in w1[0].chunk(2))
        hp = activation(gate.float(), up.float()).bfloat16()
        y = _shared_matmul(_shared_operand(hp), _shared_operand(w2[0]))
        z = torch.stack((gate, up)) if save else None
        done = stream.record_event()

    def finish():
        caller.wait_event(done)
        y.record_stream(caller)
        if z is not None:
            z.record_stream(caller)
        return y, z

    return finish


def _execution_weights(owner, w1, w2, placement, allocations, *, owner_push=False):
    prepared = getattr(placement, "forward_weights", None)
    if prepared is None:
        q1, q2 = _quantize(w1), _quantize(w2)
    else:
        placement.forward_weights = None
        q1, q2, event = prepared
        caller = torch.npu.current_stream()
        caller.wait_event(event)
        for value in (*q1, *q2):
            value.record_stream(caller)
    if placement is None or placement.is_identity:
        allocations.remember((*q1, *q2))
        return q1, q2, ()
    balance = owner._balance
    if not owner_push:
        balance.publish_mx(q1[0], q2[0], q1[1], q2[1], placement.mapping)
    home = w1.shape[0]
    ready = placement.mapping.new_zeros((2, 2 * home, balance.aic_workers, 16))
    descriptor = balance.make_forward_descriptor(placement.mapping, ready, owner_push)

    def physical(tensor):
        result = tensor.new_empty((2 * home, *tensor.shape[1:]))
        result[:home].copy_(tensor)
        return result

    first = tuple(physical(value) for value in q1)
    second = tuple(physical(value) for value in q2)
    # Newly allocated tensors, the ready lines and descriptor all belong to the
    # current launch stream. Remember their producer for saved-tensor hooks.
    allocations.remember((*first, *second, descriptor, ready))
    placement.mapping.record_stream(torch.npu.current_stream())
    return first, second, (descriptor, ready)


def _launch_forward(owner, x, ids, p, w1, w2, out, limit, save_gate_up, save_dispatch, capture, shared, placement=None):
    allocations = _extension()._StreamAllocations()
    q1, q2, replica = _execution_weights(
        owner, w1, w2, placement, allocations, owner_push=owner.flexbal_owner_push
    )
    state = owner._plan.training_forward(
        x,
        ids,
        p,
        q1[0],
        q2[0],
        q1[1],
        q2[1],
        out,
        limit,
        save_gate_up,
        save_dispatch,
        capture,
        p.dtype == torch.float32,
        allocations,
        shared,
        owner.dispatch_bf16,
        *replica[:1],
    )
    return state, q1, allocations


def _saved_gate_up_planes(raw, rows, ffn, limit):
    # Planes are capacity-strided; autograd keeps their active row prefix.
    capacity = raw.shape[0]
    widths = (ffn, ffn, ffn // 32, ffn // 32) + ((ffn // 8,) * 3 if limit else ())
    pieces = raw.view(-1).split([capacity * width for width in widths])
    gate, up, gs, us, *masks = [plane.view(capacity, width)[:rows] for plane, width in zip(pieces, widths)]
    return (
        gate.view(torch.float8_e4m3fn),
        gs.view(torch.float8_e8m0fnu),
        up.view(torch.float8_e4m3fn),
        us.view(torch.float8_e8m0fnu),
        *masks,
    )


def quantize_dispatched_x(x, expert_counts, recompute):
    """Pack expert-local X for wgrad. Each expert starts a new 32-row scale group."""
    import torch.nn.functional as F

    if x.ndim != 2 or x.dtype != torch.bfloat16 or not x.is_contiguous():
        raise ValueError("Expected contiguous canonical BF16 X [rows, hidden]")
    if sum(expert_counts) != x.shape[0] or any(n < 0 for n in expert_counts):
        raise ValueError("Expert counts must partition the dispatched rows")
    width = x.shape[1]
    data, scales = [], []
    for part in x.split(expert_counts):
        if part.shape[0]:
            padded = F.pad(part.T.contiguous(), (0, -part.shape[0] % 64))
            q, scale = _quantize(padded)
            data.append(q.reshape(-1).view(torch.uint8))
            scales.append(scale.reshape(-1).view(torch.uint8))
    token = (torch.cat(data) if data else x.new_empty(0, dtype=torch.uint8)).view(torch.float8_e4m3fn)
    token_scale = (torch.cat(scales) if scales else x.new_empty(0, dtype=torch.uint8)).view(torch.float8_e8m0fnu)
    h, hs = None, None
    if recompute:
        if x.numel():
            h, hs = _quantize(x)
            hs = hs.reshape(-1, width // 32)
        else:
            h = x.new_empty((0, width), dtype=torch.float8_e4m3fn)
            hs = x.new_empty((0, width // 32), dtype=torch.float8_e8m0fnu)
    return h, hs, token, token_scale


def _validate_rebuilt_dispatch(result, owner, rows, padded_rows, p_dtype, recompute):
    # Framework callbacks may provide raw rows, H-axis packets, or prepared GEMM operands.
    if not isinstance(result, (tuple, list)) or len(result) not in (2, 3, 5):
        raise ValueError("Expected canonical (BF16 X, p) or two MXFP8 directions and p")

    def check(value, name, shape, dtype):
        if (
            not isinstance(value, torch.Tensor)
            or tuple(value.shape) != shape
            or value.dtype != dtype
            or value.device != owner._device
            or not value.is_contiguous()
        ):
            raise ValueError(f"Rebuilt W8A8 {name} must be contiguous {dtype} {shape} on the buffer's NPU")

    hidden = owner.hidden
    p = result[-1]
    check(p, "topk_weight", (rows,), p_dtype)
    if len(result) == 2:
        check(result[0], "BF16 X", (rows, hidden), torch.bfloat16)
        return result[0], None, (), p
    x, scale = result[:2]
    if len(result) == 3 or recompute or x is not None or scale is not None:
        check(x, "H-axis X", (rows, hidden), torch.float8_e4m3fn)
        check(scale, "H-axis scale", (rows, hidden // 32), torch.float8_e8m0fnu)
    if len(result) == 3:
        return x, scale, (), p
    token, ts = result[2:4]
    check(token, "token-axis X", (padded_rows * hidden,), torch.float8_e4m3fn)
    check(ts, "token-axis scale", (padded_rows * hidden // 32,), torch.float8_e8m0fnu)
    return x if x is not None else token, scale, (token, ts), p


class W8A8Function(torch.autograd.Function):
    @staticmethod
    def forward(ctx, owner, limit, x, ids, p, w1, w2, out, sw1, sw2, placement=None, sequence=0):
        ctx.placement, ctx.sequence = placement, sequence
        ctx.rebuild_dispatch = None if owner.save_dispatched_x else owner.dispatch_rebuilder
        factory = getattr(owner, "dispatch_rebuilder_factory", None)
        if not owner.save_dispatched_x and factory is not None:
            ctx.rebuild_dispatch = factory(ids, w1.shape[0] * (2 if placement and not placement.is_identity else 1))
        replay_x = not owner.save_dispatched_x and ctx.rebuild_dispatch is None
        capture = getattr(owner, "_timer_capture", None)
        ctx.capture = capture
        if capture is not None:
            capture.claim()
        recompute = owner.gmm1_save_type == "none"
        external_forward = getattr(owner, "shared_forward", None)
        finish_forward = None
        if sw1 is not None and external_forward is not None:
            finish_forward = external_forward(x, sw1, sw2, owner.save_shared_gate_up)
        shared = () if finish_forward is not None else _shared_forward_inputs(x, sw1, sw2, owner, placement)
        ctx.shared_backward = getattr(owner, "shared_backward", None)
        ctx.shared_mx = sw1 is not None and owner.shared_precision == "mxfp8"
        shared_z = shared[3] if shared and owner.save_shared_gate_up else None
        state, w1_forward, allocations = _launch_forward(
            owner, x, ids, p, w1, w2, out, limit, not recompute, owner.save_dispatched_x, capture is not None, shared,
            *((placement,) if placement is not None else ())
        )
        if placement is not None:
            placement.physical_counts = state.counts
        if finish_forward is not None:
            sy, shared_z = finish_forward()
            out.copy_((out.float() + sy.float()).to(out.dtype))
        if capture is not None:
            capture.forward = state.timer
        offsets = torch.cat((state.counts.new_zeros(1), state.counts.cumsum(0, dtype=torch.int32)))
        ctx.dispatch_bf16 = owner.dispatch_bf16
        ctx.source_replay = replay_x
        routes = state.routes
        buffers = [routes, offsets]
        dispatch = state.dispatch if owner.save_dispatched_x else (x if replay_x else None)
        scales = state.scales if owner.save_dispatched_x else None
        token = ts = None
        ctx.expert_counts = state.counts.to("cpu", non_blocking=True)
        ctx.counts_ready = torch.npu.current_stream().record_event()
        if owner.save_dispatched_x:
            buffers.extend(t for t in (dispatch, scales, token, ts) if t is not None)
        if shared_z is not None:
            buffers.append(shared_z)
        if not recompute:
            buffers.append(state.gate_up)
        allocations.remember(buffers)
        ctx.allocations = allocations
        ctx.owner, ctx.limit, ctx.recompute, ctx.p_dtype = owner, limit, recompute, p.dtype
        ctx.save_for_backward(
            w1,
            w2,
            dispatch,
            scales,
            token,
            ts,
            routes,
            offsets,
            x if sw1 is not None and not replay_x else None,
            sw1,
            sw2,
            shared_z,
            *(w1_forward if recompute else (state.gate_up,)),
        )
        ctx.mark_non_differentiable(state.counts)
        ctx.mark_dirty(out)
        return out, state.counts

    @staticmethod
    @once_differentiable
    def backward(ctx, dy, _counts=None):
        w1, w2, dispatch, scales, token, ts, routes, offsets, shared_x, sw1, sw2, shared_z, *saved = ctx.saved_tensors
        owner = ctx.owner
        capture = ctx.capture
        runtime = owner._runtime
        with owner._lock:
            runtime.ensure_alive()
            caller = runtime.use_caller_stream()
            placement = ctx.placement
            if placement:
                from ._rank_plan import rank_control
                rank_control(owner, "W8A8 backward", None, ctx.sequence)
            source = dispatch if shared_x is None else shared_x
            finish_shared = None
            if sw1 is not None and ctx.shared_backward is not None:
                finish_shared = ctx.shared_backward(source, sw1, sw2, shared_z, dy, ctx.limit)
            counts = ctx.expert_counts
            if isinstance(counts, torch.Tensor):
                ctx.counts_ready.synchronize()
                counts = counts.tolist()
            rows = sum(counts)
            maps = routes[:rows]
            if not ctx.recompute:
                saved = _saved_gate_up_planes(saved[0], rows, owner.intermediate_hidden, ctx.limit)
            token_pair = () if token is None else (token, ts)
            if ctx.rebuild_dispatch is not None:
                padded_rows = sum((n + 63) // 64 * 64 for n in counts)
                rebuilt = ctx.rebuild_dispatch()
                if ctx.dispatch_bf16 and isinstance(rebuilt, (tuple, list)) and len(rebuilt) == 3:
                    raise ValueError("dispatch_bf16 requires raw BF16 X or a directly quantized token-axis X")
                dispatch, scales, token_pair, p = _validate_rebuilt_dispatch(
                    rebuilt, owner, rows, padded_rows, ctx.p_dtype, ctx.recompute
                )
            else:
                p = maps[:, 3].contiguous().view(torch.float32).to(ctx.p_dtype)
                if dispatch is None:
                    dispatch = token
                elif not ctx.source_replay:
                    dispatch = dispatch[:rows]
                    if scales is not None:
                        scales = scales[:rows]
            plan = owner._prepare_w8a8_backward(dy)
            # Hooks can restore the BF16 source weights on a different stream.
            w1.record_stream(caller)
            w2.record_stream(caller)
            contiguous_dy = dy.contiguous()
            if contiguous_dy is not dy:
                dy.record_stream(caller)
            q1, q2, replica = _execution_weights(owner, w1.transpose(-1, -2), w2.transpose(-1, -2),
                                                 placement, ctx.allocations)
            weights = (*q1, *q2)
            ctx.allocations.remember(weights if contiguous_dy is dy else (*weights, contiguous_dy))
            shared = ()
            recompute_shared = sw1 is not None and shared_z is None
            dsw1 = dsw2 = None
            if sw1 is not None and ctx.shared_backward is None:
                if recompute_shared:
                    shared_z = source.new_empty((2, source.shape[0], sw2.shape[-1]))
                dsw1, dsw2 = torch.empty_like(sw1), torch.empty_like(sw2)
                shared = (source, sw1, sw2, shared_z, dsw1, dsw2)
                if ctx.shared_mx:
                    forward_operands = (*_shared_operand(source), *_shared_operand(sw1)) if recompute_shared else ()
                    shared += (
                        *forward_operands,
                        *_shared_operand(contiguous_dy),
                        *_shared_w1_transposed(sw1),
                        *_shared_operand(sw2[0].T),
                        *_token_operand(source),
                        *_token_operand(contiguous_dy),
                    )
            if capture is not None:
                capture.begin_backward()
            if finish_shared is not None:
                shared_dx, dsw1, dsw2 = finish_shared()
            balance_args = ()
            if placement and not placement.is_identity:
                owner._gradient_epoch += 1
                balance_args = (placement.mapping, owner._balance_offset, owner._gradient_epoch, replica[0])
            dx, dp, dw1, dw2, timer = plan.backward(
                contiguous_dy,
                p,
                dispatch,
                scales,
                maps,
                offsets,
                () if ctx.recompute else saved,
                (*weights, *saved) if ctx.recompute else weights,
                ctx.limit,
                capture is not None,
                ctx.allocations,
                shared,
                recompute_shared,
                ctx.source_replay,
                token_pair,
                ctx.dispatch_bf16,
                *balance_args,
            )
            if capture is not None:
                capture.backward = timer
        if finish_shared is not None:
            dx = (dx.float() + shared_dx.float()).to(dx.dtype)
        return None, None, dx, None, dp, dw1, dw2, None, dsw1, dsw2, None, None


def validate_inputs(buffer, bs, x, ids, p):
    def match(value, shape, dtype, name):
        if (
            not isinstance(value, torch.Tensor)
            or tuple(value.shape) != shape
            or value.dtype not in dtype
            or value.device != buffer._device
            or not value.is_contiguous()
        ):
            raise ValueError(f"{name} must be a contiguous {dtype} tensor with shape {shape} on the buffer's NPU")

    if not 0 < bs <= buffer.num_max_tokens_per_rank:
        raise ValueError("BS is outside the W8A8 buffer capacity")
    match(x, (bs, buffer.hidden), (torch.bfloat16,), "x")
    match(ids, (bs, buffer.num_topk), (torch.int32,), "topk_idx")
    match(p, (bs, buffer.num_topk), (torch.bfloat16, torch.float32), "topk_weights")
    return match


def _shared_forward_inputs(x, w1, w2, owner, placement=None):
    if w1 is None:
        return ()
    state = (x, w1, w2, x.new_empty((2, x.shape[0], w2.shape[-1])))
    if owner.shared_precision == "mxfp8":
        prepared = getattr(placement, "shared_weight_planes", None)
        if prepared is None:
            state += (*_shared_operand(w1), *_shared_operand(w2))
        else:
            planes, ready = prepared
            placement.shared_weight_planes = None
            caller = torch.npu.current_stream()
            caller.wait_event(ready)
            for tensor in planes:
                tensor.record_stream(caller)
            state += planes
    return state


def validate_shared(buffer, sw1, sw2, match):
    if buffer.num_shared_experts == 0:
        if sw1 is not None or sw2 is not None:
            raise ValueError("Configure num_shared_experts=1 to supply shared weights")
        return ()
    if not isinstance(sw2, torch.Tensor) or sw2.ndim != 3 or sw2.shape[-1] == 0 or sw2.shape[-1] % 64:
        raise ValueError("shared_l2_weights must be BF16 [1,H,F_shared] with F_shared divisible by 64")
    f = sw2.shape[-1]
    match(sw1, (1, 2 * f, buffer.hidden), (torch.bfloat16,), "shared_l1_weights")
    match(sw2, (1, buffer.hidden, f), (torch.bfloat16,), "shared_l2_weights")
    return sw1, sw2


def run(y, x, ids, p, w1, w2, buffer, stats, activation_clamp, sw1=None, sw2=None):
    runtime = buffer._runtime
    with buffer._lock:
        runtime.ensure_alive()
        caller = runtime.use_caller_stream()
        sequence = buffer._sequence
        try:
            limit = 0.0 if activation_clamp is None else float(activation_clamp)
            if not math.isfinite(limit) or not 0 <= limit <= torch.finfo(torch.float32).max:
                raise ValueError("activation_clamp must be a finite, nonnegative FP32 value")
            bs, h, f = y.shape[0], buffer.hidden, buffer.intermediate_hidden
            e = buffer.num_experts // runtime.world_size
            match = validate_inputs(buffer, bs, x, ids, p)
            match(y, (bs, h), (torch.bfloat16,), "y")
            match(w1, (e, 2 * f, h), (torch.bfloat16,), "l1_weights")
            match(w2, (e, h, f), (torch.bfloat16,), "l2_weights")
            shared = validate_shared(buffer, sw1, sw2, match)
            inputs = (x, ids, p, w1, w2, *shared)
            input_storage = {t.untyped_storage().data_ptr() for t in inputs}
            y_storage = y.untyped_storage().data_ptr()
            if y.requires_grad or y_storage in input_storage:
                raise ValueError("y must be separate storage without an existing autograd history")
            if stats is not None:
                match(stats, (e,), (torch.int32,), "cumulative_local_expert_recv_stats")
                if stats.untyped_storage().data_ptr() in (input_storage | {y_storage}):
                    raise ValueError("Cumulative stats must not alias inputs or output")
            gradients = torch.is_grad_enabled() and any(t.requires_grad for t in (x, p, w1, w2, *shared))
            placement = None
            experts = e
            if buffer.fuse_shared_and_redispatch and (buffer.shared_forward or buffer.shared_backward
                    or buffer.dispatch_rebuilder or buffer.dispatch_rebuilder_factory or buffer.save_dispatched_x):
                raise ValueError("Fused shared and redispatch requires native shared forward/backward and source replay")
            if buffer.flexbal:
                from ._rank_plan import DeviceRankPlan, call_signature
                if buffer.dispatch_rebuilder is not None and buffer.dispatch_rebuilder_factory is None:
                    raise ValueError("Use dispatch_rebuilder_factory(physical_ids, local_slots) with FlexBal")
                if ids.numel() > buffer.max_recv_tokens:
                    raise ValueError("Average execution count exceeds max_recv_tokens")
                timer_capture = getattr(buffer, "_timer_capture", None)
                outputs = buffer._balance.rank_outputs(ids, timer_capture is not None)
                # Independent of placement. Quantize immutable home weights while the
                # caller runs the rank planner; sparse publication joins both streams.
                stream = buffer._weight_stream
                stream.wait_stream(caller)
                with torch.no_grad(), torch.npu.stream(stream):
                    w1.record_stream(stream)
                    w2.record_stream(stream)
                    home_planes = (_quantize(w1), _quantize(w2))
                    shared_planes = None
                    if shared and buffer.shared_forward is None and buffer.shared_precision == "mxfp8":
                        sw1.record_stream(stream)
                        sw2.record_stream(stream)
                        shared_planes = (*_shared_operand(sw1), *_shared_operand(sw2))
                    weights_ready = stream.record_event()
                    forward_weights = (*home_planes, weights_ready)
        except Exception as failure:
            if buffer.flexbal:
                from ._rank_plan import rank_control
                rank_control(buffer, "W8A8 forward", str(failure), None)
            raise
        if buffer.flexbal:
            physical, mapping, workspace = outputs
            signature = (sequence, bs, limit, str(p.dtype), gradients, buffer.save_dispatched_x,
                         buffer.dispatch_rebuilder_factory is not None, buffer.shared_forward is not None,
                         buffer.shared_backward is not None, sw2.shape[-1] if shared else 0)
            buffer._balance.rank_plan(ids, physical, mapping, workspace, buffer.max_recv_tokens, buffer.flexbal_proportional,
                                      call_signature("W8A8 forward", signature), p, buffer.flexbal_fixed_owner)
            placement = DeviceRankPlan(physical, mapping, workspace, e, buffer.max_recv_tokens,
                                       buffer.flexbal_proportional, buffer.flexbal_fixed_owner)
            placement.forward_weights = forward_weights
            if shared_planes is not None:
                placement.shared_weight_planes = (shared_planes, weights_ready)
            if timer_capture is not None:
                timer_capture.rank_workspace = workspace
            buffer._sequence += 1
            if not placement.is_identity:
                ids, experts = physical, 2 * e
        buffer._prepare(bs, experts=experts)
        # Native forward records the tensors it reads; these originals are converted in Python.
        w1.record_stream(caller)
        w2.record_stream(caller)
        if gradients:
            y, counts = W8A8Function.apply(buffer, limit, x, ids, p, w1, w2, y, sw1, sw2, placement, sequence)
        else:
            provider = getattr(buffer, "shared_forward", None)
            finish = provider(x, sw1, sw2, False) if sw1 is not None and provider is not None else None
            shared_inputs = () if finish is not None else _shared_forward_inputs(x, sw1, sw2, buffer, placement)
            counts = _launch_forward(buffer, x, ids, p, w1, w2, y, limit, False, False, False, shared_inputs, placement)[0].counts
            if finish is not None:
                sy, _ = finish()
                y.copy_((y.float() + sy.float()).to(y.dtype))
        if placement and not placement.is_identity:
            # Public counts describe logical home experts, including rows a replica executed.
            totals = placement._work[:runtime.world_size * buffer.num_experts].reshape(runtime.world_size, -1)
            counts = totals[:, runtime.rank * e:(runtime.rank + 1) * e].sum(0, dtype=torch.int32)
        if placement is not None:
            buffer.last_plan = placement
        if stats is not None:
            stats.add_(counts)
            stats.record_stream(caller)
    return y, counts
