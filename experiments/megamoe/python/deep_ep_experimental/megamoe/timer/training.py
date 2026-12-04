"""Selective Timer capture alongside a framework training profiler."""

from collections.abc import Iterable
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from deep_ep._native import npu_api

from .bf16.capture import TimerCapture


@dataclass
class _TrainingCall:
    capture: TimerCapture
    directory: Path
    metadata: dict


class TrainingTimerSession:
    """Collect a bounded number of BF16 or W8A8 forward/backward pairs per rank."""

    def __init__(
        self,
        output_dir: str | Path,
        *,
        global_rank: int,
        steps: Iterable[int],
        layers: Iterable[int],
        ranks: Iterable[int] = (0,),
        microbatches: Iterable[int] = (0,),
        max_captures: int = 1,
    ):
        if max_captures < 1:
            raise ValueError("max_captures must be positive")
        self._output_dir = Path(output_dir)
        self._global_rank = global_rank
        self._steps = frozenset(steps)
        self._layers = frozenset(layers)
        self._microbatches = frozenset(microbatches)
        self._rank_selected = global_rank in ranks
        self._max_captures = max_captures
        self._num_captures = 0
        self._next_call_id = 0
        self._pending: dict[int, _TrainingCall] = {}

    @contextmanager
    def capture(self, buffer, *, step: int, layer: int, microbatch: int, chunk: int = 0, active: bool = True):
        """Wrap one framework forward call and yield its profiler label if selected."""
        if (
            not active
            or not self._rank_selected
            or step not in self._steps
            or layer not in self._layers
            or microbatch not in self._microbatches
            or self._num_captures >= self._max_captures
        ):
            yield None
            return

        if not buffer.need_grad:
            raise ValueError("TrainingTimerSession requires a training SymmBuffer")
        call_id = self._next_call_id
        self._next_call_id += 1
        metadata = dict(
            global_rank=self._global_rank, step=step, layer=layer, microbatch=microbatch, chunk=chunk, call_id=call_id,
        )
        directory = Path(*(f"{name}_{value}" for name, value in metadata.items()))
        marker = f"MegaMoE/{directory.as_posix()}"
        metadata["profiler_label"] = marker

        capture = TimerCapture(buffer)
        self._num_captures += 1
        recorded = False
        try:
            with capture:
                yield marker
            if capture.forward is not None:
                self._pending[call_id] = _TrainingCall(capture, self._output_dir / directory, metadata)
                recorded = True
        finally:
            if not recorded:
                self._num_captures -= 1

    @property
    def pending_count(self) -> int:
        """Number of selected calls whose raw buffers have yet to be exported."""
        return len(self._pending)

    def flush(self, *, parse: bool = True) -> tuple[Path, ...]:
        """Export completed pairs after profiling stops. Keep pending backward calls for the next flush."""
        completed = [(key, call) for key, call in self._pending.items() if call.capture.backward is not None]
        if not completed:
            return ()

        npu = npu_api()
        devices = {tensor.device for _, call in completed for tensor in (call.capture.forward, call.capture.backward)}
        for device in devices:
            npu.synchronize(device)

        exported = []
        for key, call in completed:
            call.capture.export(call.directory, parse=parse, metadata=call.metadata)
            call.capture.forward = call.capture.backward = None
            del self._pending[key]
            exported.append(call.directory)
        return tuple(exported)
