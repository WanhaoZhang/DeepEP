"""Export two Perfetto traces from the eight ranks of one W8A8 Timer capture."""
import argparse
import json
from pathlib import Path

from deep_ep_experimental.megamoe.timer.bf16 import protocol
from deep_ep_experimental.megamoe.timer.bf16.trace_parser import chrome_events, decode


def export(directory, world=8):
    for phase in ("forward", "backward"):
        events = []
        origins = {}
        for rank in range(world):
            rows, header = decode(directory / f"rank_{rank}_{phase}_time.bin", rank)
            if header["phase"] != phase:
                raise ValueError(f"Incorrect phase for rank {rank}")
            origin = min(row["start_cycle"] for row in rows if row["name"] == "KERNEL_TIMING")
            origins[rank] = origin
            events.append(dict(ph="M", name="process_name", pid=rank, tid=0,
                               args=dict(name=f"rank {rank} ({phase}, local time)")))
            events.extend(chrome_events(rows, origin, include_wait=True))
        path = directory / f"w8a8_all_ranks_{phase}_trace.json"
        path.write_text(json.dumps(dict(displayTimeUnit="ns", traceEvents=events,
                                        timeOrigin="per-rank kernel start", originCycles=origins,
                                        cyclesPerMicrosecond=protocol.CYCLE_TO_US), separators=(",", ":")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    export(parser.parse_args().directory)
