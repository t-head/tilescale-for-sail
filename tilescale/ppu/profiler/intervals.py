"""Per-CTA device intervals. No assumption of a common clock across ranks."""

import json
from pathlib import Path

import torch


class KernelIntervals:
    """One [start, end] clock64 sample per CTA per stage, overwritten on replay."""

    def __init__(self, stages, blocks, device):
        self.stages = tuple(stages)
        if blocks < 1 or not self.stages or len(set(self.stages)) != len(self.stages):
            raise ValueError("Expected unique stage names and a positive grid size")
        self.buffer = torch.zeros((len(self.stages), blocks, 2), dtype=torch.int64, device=device)

    def events(self, rank, clock_khz):
        """Export Chrome/Perfetto duration events on independent CTA tracks."""
        if clock_khz <= 0:
            raise ValueError("Clock rate in kHz must be positive")
        events = []
        for name, stage in zip(self.stages, self.buffer.cpu().tolist(), strict=True):
            for block, (start, end) in enumerate(stage):
                if end < start:
                    raise ValueError("Invalid device clock interval")
                if end:
                    events.append(
                        dict(
                            name=name,
                            ph="X",
                            pid=rank,
                            tid=block,
                            ts=start * 1000 / clock_khz,
                            dur=(end - start) * 1000 / clock_khz,
                            args={"cycles": end - start},
                        )
                    )
        return events

    def write(self, path, rank, clock_khz):
        Path(path).write_text(json.dumps({"traceEvents": self.events(rank, clock_khz)}))
