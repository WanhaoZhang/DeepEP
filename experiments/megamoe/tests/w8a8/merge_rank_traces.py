"""Export two Perfetto traces from the eight ranks of one W8A8 Timer capture."""
import argparse
import json
import struct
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
            planner = directory / f"rank_{rank}_planner_time.bin"
            if phase == "forward" and planner.exists():
                marks = protocol.RANK_PLANNER_MARKS
                stamps = struct.Struct("<" + "Q" * len(marks))
                lanes = list(stamps.iter_unpack(planner.read_bytes()))
                if len(lanes) != protocol.RANK_PLANNER_LANES:
                    raise ValueError(f"Invalid rank {rank} planner timeline")
                origin = min(origin, min(lane[0] for lane in lanes))
                for lane, clocks in enumerate(lanes):
                    for index, (start, end) in enumerate(zip(clocks, clocks[1:]), 1):
                        if end < start:
                            raise ValueError(f"Nonmonotonic planner clock on rank {rank} lane {lane}")
                        events.append(dict(name=marks[index], cat="planner", ph="X", pid=rank,
                                           tid=f"planner AIV {lane}", ts=(start-origin)/protocol.CYCLE_TO_US,
                                           dur=(end-start)/protocol.CYCLE_TO_US,
                                           args=dict(rank=rank, start_cycle=start, end_cycle=end)))
            origins[rank] = origin
            events.append(dict(ph="M", name="process_name", pid=rank, tid=0,
                               args=dict(name=f"rank {rank} ({phase}, local time)")))
            events.extend(chrome_events(rows, origin, include_wait=True))
        path = directory / f"w8a8_all_ranks_{phase}_trace.json"
        path.write_text(json.dumps(dict(displayTimeUnit="ns", traceEvents=events,
                                        timeOrigin="per-rank earliest captured device stage", originCycles=origins,
                                        cyclesPerMicrosecond=protocol.CYCLE_TO_US), separators=(",", ":")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    export(parser.parse_args().directory)
