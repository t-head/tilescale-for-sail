"""Retain input storage and defer unpacking to the consumer stream."""


class Pending:
    def __init__(self, work, result, *buffers):
        self.work = work
        self.result = result
        self.buffers = buffers

    def wait(self):
        if self.work is not None:
            self.work.wait()
            self.work = None
        return self.result

    def finish(self, async_op):
        return self if async_op else self.wait()
