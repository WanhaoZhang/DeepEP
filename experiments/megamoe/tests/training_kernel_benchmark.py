"""Single-call training kernel profiles. A sample owns its forward state and matching backward."""

from contextlib import contextmanager
import json


@contextmanager
def device_entry(mode):
    from deep_ep_experimental.megamoe import _C

    toggle = getattr(_C, "_set_bench_launch_barrier", None)
    if mode == "device" and toggle is None:
        raise RuntimeError("device entry requires DEEPEP_MEGAMOE_BENCH_LAUNCH_BARRIER=ON")
    previous = toggle(mode == "device") if toggle else False
    try:
        yield
    finally:
        if toggle:
            toggle(previous)


def finish_previous(group):
    import torch
    import torch.distributed as dist

    torch.npu.synchronize()
    dist.barrier(group=group)


def extract_intervals(trace, names, warmup, loops, mode):
    events = trace if isinstance(trace, list) else trace["traceEvents"]
    kernels = sorted(
        (e for e in events if e.get("ph") == "X" and e.get("args", {}).get("Task Type", "").startswith("KERNEL")),
        key=lambda e: float(e["ts"]),
    )
    measured = {}
    for scope, name in names.items():
        rows = [e for e in kernels if name in e.get("name", "")]
        if len(rows) != warmup + loops:
            raise ValueError(f"{scope}: expected {warmup + loops} kernels, found {len(rows)}")
        measured[scope] = [[float(e["ts"]), float(e["dur"])] for e in rows[warmup:]]
    if mode == "device":
        barriers = [e for e in kernels if "barrier_on_stream_kernel" in e.get("name", "")]
        if len(barriers) != 2 * (warmup + loops):
            raise ValueError(f"Expected one device barrier per launch, found {len(barriers)}")
        for index, scope in enumerate(("forward", "backward")):
            gates = barriers[2 * warmup + index :: 2]
            gaps = [start - (float(gate["ts"]) + float(gate["dur"]))
                    for (start, _), gate in zip(measured[scope], gates, strict=True)]
            if any(gap < -1 for gap in gaps):
                raise ValueError(f"{scope}: barrier and kernel intervals out of order")
            measured[scope + "_barrier_gap_us"] = gaps
    return measured


def profile_calls(forward, backward, names, args, path, group):
    import torch
    from torch_npu import profiler

    mode = args.kernel_benchmark
    activities = [profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.NPU]
    with device_entry(mode), profiler.profile(activities=activities) as prof:
        for _ in range(args.warmup + args.loops):
            finish_previous(group)
            output = forward()
            finish_previous(group)
            backward(output)
            del output
        torch.npu.synchronize()
    prof.export_chrome_trace(str(path))
    intervals = extract_intervals(json.loads(path.read_bytes()), names, args.warmup, args.loops, mode)
    path.with_suffix(".intervals.json").write_text(json.dumps(intervals))
    return {scope: [duration / 1000 for _, duration in intervals[scope]] for scope in names}
