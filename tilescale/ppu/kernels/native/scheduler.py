"""Persistent CTA scheduling for ranks that publish at different times."""


def make_scheduler(world, tiles):
    from ... import language as T

    @T.prim_func
    def publish(ready: T.Tensor((1,), T.int64), cursor: T.Tensor((world,), T.int32)):
        with T.Kernel(1, threads=32):
            tid = T.get_thread_binding()
            if tid < world:
                cursor[tid] = 0
            if tid == 0:
                T.notify(ready[0], ready[0] + 1)

    @T.macro
    def claim(flags, cursor, job, worker, rank):
        # Exactly world * tiles calls. Only the successful atomic ticket
        # advances a CTA. Empty sources are skipped until their input arrives.
        if T.get_thread_binding() == 0:
            local = T.make_tensor(flags[rank], (1,), T.int64)
            epoch = T.atomic_load(local[0], scope="system", memory_order="acquire")
            assigned = T.alloc_var(T.int32, init=-1)
            start = T.alloc_var(T.int32, init=worker % world)
            while assigned < 0:
                remote = T.make_tensor(flags[start], (1,), T.int64)
                seen = T.atomic_load(remote[0], scope="system", memory_order="acquire")
                if seen == epoch:  # noqa: SIM102 - preserve separate device branches in TIR
                    if T.atomic_load(cursor[start], scope="device", memory_order="relaxed") < tiles:
                        offset = T.atomic_add(cursor[start], 1, return_prev=True, memory_order="relaxed", scope="device")
                        if offset < tiles:
                            assigned = T.consume_token(start, seen) * tiles + offset
                start = (start + 1) % world
            job[0] = assigned
        T.sync_threads()

    return publish, claim
