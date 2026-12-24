"""Forward-only pipeline stages with contiguous tensor-parallel teams."""

import torch
import torch.distributed as dist


class Pipeline:
    """Construct collectively across WORLD. Stage functions preserve shape and dtype."""

    def __init__(self, stages):
        world, rank = dist.get_world_size(), dist.get_rank()
        if stages < 1 or world % stages:
            raise ValueError("Pipeline stages must divide world size")
        self.stages = stages
        self.width = width = world // stages
        self.stage, self.lane = divmod(rank, width)
        for start in range(0, world, width):
            group = dist.new_group(list(range(start, start + width)))
            if start == self.stage * width:
                self.tp = group
        for lane in range(width):
            group = dist.new_group(list(range(lane, world, width)))
            if lane == self.lane:
                self.pp = group
        self.prev, self.next = rank - width, rank + width

    def forward(self, fn, batch, microbatch):
        """Use batch for input on stage zero and as a shape template elsewhere.

        Post the next receive before local compute. Retain at most two pending
        sends, and drain in flight work before returning the last stage result.
        """
        if microbatch <= 0 or not len(batch):
            raise ValueError("Require a positive batch and microbatch")
        chunks = batch.split(microbatch)
        last = self.stage == self.stages - 1

        def receive(i):
            if not self.stage:
                return chunks[i], None
            value = torch.empty_like(chunks[i], memory_format=torch.contiguous_format)
            return value, dist.irecv(value, src=self.prev, group=self.pp)

        inputs, work = receive(0)
        sends, outputs = [], []
        for i in range(len(chunks)):
            if work is not None:
                work.wait()
            if i + 1 < len(chunks):
                following = receive(i + 1)
            out = fn(inputs, self.tp)
            if out.shape != inputs.shape or out.dtype != inputs.dtype:
                raise ValueError("Pipeline stages must preserve tensor shape and dtype")
            if last:
                outputs.append(out.clone())
            else:
                # A stage may return a borrowed workspace reused on its next call.
                payload = out.clone(memory_format=torch.contiguous_format)
                sends.append((dist.isend(payload, dst=self.next, group=self.pp), payload))
                if len(sends) == 2:
                    sends.pop(0)[0].wait()
            if i + 1 < len(chunks):
                inputs, work = following
        for pending, _ in sends:
            pending.wait()
        return torch.cat(outputs) if last else None
