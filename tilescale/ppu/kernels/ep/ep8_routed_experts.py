"""TileScale device code for the PPU 1.5 EP8 MXFP4 routed experts."""

import tilelang
from tilelang.ppu import language as T
from tilelang.transform import PassConfigKey

from ...megamoe.config import ATREX_EP8, EP8_LOCAL
from ...megamoe.primitives import exponent

R, TOKENS, H, I, E, TOP = ATREX_EP8.kernel_dims
# Each expert receives at most 32 tokens. If a partial wave claims an expert,
# it consumes every match from a 16-token group, leaving at most 16 more.
MAX_TILES = 2 * E
# Descriptor words 0 and 1 hold the local expert and live row count.
TILE_ROW_MASK = 2 + 16
# The router pads the 512 expert logits and one shared gate to a full N16 panel.
LOGITS = E * R + 16
EXPERT_THREADS = 128
PERSISTENT_BLOCKS = EP8_LOCAL.blocks
GATE_PARTS = I // 64 // (EXPERT_THREADS // 64)
DOWN_PARTS = H // 64 // (EXPERT_THREADS // 32)
WAVE_EPOCH, WAVE_END = 0, 2
FINISHED, RETURN_EPOCH, RESIDENT = 4, 5, 6
PACKED, GATED = 8, 8 + MAX_TILES
COHORT_WIDTH = GATED + MAX_TILES
STATE_WORDS = COHORT_WIDTH + 1
# Route publication follows activation broadcast on the same stream; an
# acquired route epoch makes both the route mask and its payload visible.
IDS = 2 * R
Q = IDS + R * E
SCALE = Q + R * TOKENS * (H // 8)
RESULT = SCALE + R * TOKENS * (H // 32)
# Each expert owner exposes [origin rank, top-k slot, origin token, H] in BF16.
WORDS = RESULT + R * TOP * TOKENS * H // 2
TOKEN_MASK = (1 << TOKENS) - 1
SLOT_BITS = 4  # top-10 fits in one nibble


@T.macro
def encode(value, ex):
    scaled = value * T.reinterpret("float32", (T.uint32(254) - ex) << 23)
    m = T.abs(scaled)
    return (
        T.cast(m > 0.25, "uint32")
        + T.cast(m >= 0.75, "uint32")
        + T.cast(m > 1.25, "uint32")
        + T.cast(m >= 1.75, "uint32")
        + T.cast(m > 2.5, "uint32")
        + T.cast(m >= 3.5, "uint32")
        + T.cast(m > 5.0, "uint32")
    ) | ((T.reinterpret("uint32", scaled) >> 28) & T.uint32(8))


@T.macro
def project(inp, isc, wt, wsc, acc, tile, expert, nt, group, atoms, ktiles, ntiles, cols):
    # One warp consumes a 16-row activation atom. Weights use the
    # prepacked [expert, N64, K64, N16, lane, word] device ABI.
    lane = T.get_thread_binding() % 32
    depth = 2
    banks = 1 + (cols == 32)
    a = T.alloc_local((depth, 4), "uint32")
    b = T.alloc_local((depth, banks, atoms, 4), "uint32")
    sa = T.alloc_local((depth,), "uint32")
    sb = T.alloc_local((depth, banks), "uint32")
    # Each unrolled group preserves MMA order and uses two K64 register banks.
    for outer in T.serial(ktiles // (depth * 4)):
        for inner in T.unroll(4):
            base = outer * 4 + inner
            for z in T.unroll(depth):
                k = base * depth + z
                for j in T.vectorized(4):
                    a[z, j] = inp[(tile * ktiles + k) * 128 + lane * 4 + j]
                sa[z] = isc[(tile * ktiles + k) * 32 + lane]
                for gu in T.unroll(banks):
                    pos = (expert * ntiles + nt + gu * 16) * ktiles + k
                    sb[z, gu] = wsc[pos * 32 + lane]
                    for q in T.unroll(atoms):
                        for j in T.vectorized(4):
                            b[z, gu, q, j] = wt[(pos * 128 + (group * atoms + q) * 32 + lane) * 4 + j]
            for z in T.unroll(depth):
                for gu in T.unroll(banks):
                    for q in T.unroll(atoms):
                        T.ptx_mma_scaled(
                            "float32",
                            "m16n16k64",
                            "row",
                            "col",
                            "e2m1",
                            "e2m1",
                            "fp32",
                            a.data,
                            z * 8,
                            b.data,
                            ((z * banks + gu) * atoms + q) * 8,
                            acc.data,
                            (gu * atoms + q) * 8,
                            T.bool(False),
                            sa[z],
                            sb[z, gu],
                            0,
                            group * atoms + q,
                        )


@T.macro
def gate_tile(ap, asp, gu, gs, bias, dp, ds, desc, tile, stripe, threads):
    tx = T.get_thread_binding()
    lane, warp = tx % 32, tx // 32
    nt = stripe * (threads // 64) + warp // 2
    group = warp % 2
    expert = desc[tile, 0]
    accum = T.alloc_local((32,), "float32")
    T.clear(accum)
    project(ap, asp, gu, gs, accum, tile, expert, nt, group, 2, H // 64, I // 32, 32)
    for p in T.unroll(2):
        row = lane // 4 * 2 + p
        values = T.alloc_local((8,), "float32")
        peak = T.alloc_var("float32", init=0)
        for q in T.unroll(2):
            for j in T.unroll(4):
                col = nt * 64 + group * 32 + q * 16 + lane % 4 * 4 + j
                idx = q * 8 + (j % 2) * 4 + j // 2 + 2 * p
                g = T.cast(T.cast(accum[idx] + bias[expert, col], "bfloat16"), "float32")
                u = T.cast(T.cast(accum[16 + idx] + bias[expert, I + col], "bfloat16"), "float32")
                v = T.cast(T.cast(g / (1 + T.call_extern("float32", "__expf", -g)), "bfloat16"), "float32") * u
                values[q * 4 + j] = v
                peak = T.max(peak, T.abs(v))
        peak = T.max(peak, T.shfl_xor(peak, 1))
        peak = T.max(peak, T.shfl_xor(peak, 2))
        ex = exponent(peak)
        # Initialize padded rows when a descriptor is reused with fewer tokens.
        if lane % 4 == 0:
            ds[((tile * (I // 64) + nt) * 32 + row // 2 * 4) * 4 + row % 2 * 2 + group] = T.cast(ex, "uint8")
        for q in T.unroll(2):
            half = T.alloc_var("uint32", init=0)
            for j in T.unroll(4):
                half = half | (encode(values[q * 4 + j], ex) << (j * 4))
            word = half | (T.shfl_down(half, 1) << 16)
            if lane % 2 == 0:
                swizzle = (row // 2 * 4 + 2 * q + lane % 4 // 2) * 4 + 2 * group + row % 2
                dp[(tile * (I // 64) + nt) * 128 + swizzle] = word


@T.macro
def broadcast_payload(x, peers, rank, threads, job):
    tx = T.get_thread_binding()
    lane = tx % 32
    words_per_block = TOKENS * H // (32 * 8)
    scales_per_block = words_per_block // 4
    words = T.alloc_shared((words_per_block,), "uint32")
    exponents = T.alloc_shared((scales_per_block,), "uint32")
    for n in T.serial(TOKENS * H // (32 * threads)):
        i = job * (TOKENS * H // 32) + n * threads + tx
        v = T.cast(x[i // H, i % H], "float32")
        peak = T.alloc_var("float32", init=T.abs(v))
        for step in T.unroll(5):
            peak = T.max(peak, T.shfl_xor(peak, 1 << step))
        ex = exponent(peak)
        nibble = encode(v, ex)
        two = nibble | (T.shfl_down(nibble, 1) << 4)
        four = two | (T.shfl_down(two, 2) << 8)
        word = four | (T.shfl_down(four, 4) << 16)
        if lane % 8 == 0:
            words[(n * threads + tx) // 8] = word
        if lane == 0:
            exponents[(n * threads + tx) // 32] = ex
    T.sync_threads()
    # A half block writes one contiguous 256-byte payload to its destination.
    for pair in T.serial(R // (threads // words_per_block)):
        receiver = pair * (threads // words_per_block) + tx // words_per_block
        dest = T.make_tensor(peers[receiver], (WORDS,), "uint32")
        offset = tx % words_per_block
        dest[Q + rank * TOKENS * (H // 8) + job * words_per_block + offset] = words[offset]
        if offset < scales_per_block:
            dest[SCALE + rank * TOKENS * (H // 32) + job * scales_per_block + offset] = exponents[offset]
    T.sync_threads()


@T.macro
def pack_tile(local, ap, asp, desc, tile, stripe, threads):
    tx = T.get_thread_binding()
    lane = tx % 32
    # Pack two input rows per lane in the PPU m16n16k64 operand layout.
    for step in T.serial(8 * 32 // threads):
        k = stripe * 8 + step * (threads // 32) + tx // 32
        for reg in T.unroll(4):
            row = lane // 4 * 2 + reg % 2
            word = T.alloc_var("uint32", init=0)
            if row < desc[tile, 1]:
                token = desc[tile, 2 + row]
                word = local[Q + token * (H // 8) + k * 8 + reg // 2 * 4 + lane % 4]
            ap[((tile * 64 + k) * 32 + lane) * 4 + reg] = word
        scale = T.alloc_var("uint32", init=0)
        for j in T.unroll(2):
            row = (lane % 4 * 8 + lane // 4) * 2 + j
            if row < desc[tile, 1]:
                token = desc[tile, 2 + row]
                pos = SCALE + token * (H // 32) + k * 2
                scale = scale | ((local[pos] | (local[pos + 1] << 8)) << (16 * j))
        asp[(tile * 64 + k) * 32 + lane] = scale


@T.macro
def down_tile(dp, ds, wt, ws, bias, peers, desc, tile, stripe, rank, threads):
    tx = T.get_thread_binding()
    lane, warp = tx % 32, tx // 32
    nt = stripe * (threads // 32) + warp
    expert = desc[tile, 0]
    accum = T.alloc_local((32,), "float32")
    T.clear(accum)
    project(dp, ds, wt, ws, accum, tile, expert, nt, 0, 4, I // 64, H // 64, 64)
    temp = T.alloc_shared((16, threads * 2), "bfloat16")
    for p in T.unroll(2):
        row = lane // 4 * 2 + p
        if row < desc[tile, 1]:
            for q in T.unroll(4):
                for j in T.unroll(4):
                    col = q * 16 + lane % 4 * 4 + j
                    temp[row, warp * 64 + col] = T.cast(accum[q * 8 + j % 2 * 4 + j // 2 + 2 * p] + bias[expert, nt * 64 + col], "bfloat16")
    T.sync_threads()
    for chunk in T.serial(T.ceildiv(desc[tile, 1], 4)):
        row = chunk * 4 + tx // (threads // 4)
        if row < desc[tile, 1]:
            token = desc[tile, 2 + row]
            local = T.make_tensor(peers[rank], (WORDS,), "uint32")
            origin = token // TOKENS
            origin_token = token % TOKENS
            route = local[IDS + origin * E + expert]
            slot = T.cast((route >> (TOKENS + SLOT_BITS * origin_token)) & T.uint32((1 << SLOT_BITS) - 1), "int32")
            result = T.make_tensor(peers[rank], (WORDS * 2,), "bfloat16")
            result_row = (origin * TOP + slot) * TOKENS + origin_token
            start = tx % (threads // 4) * 8
            for j in T.vectorized(8):
                result[RESULT * 2 + result_row * H + stripe * (threads * 2) + start + j] = temp[row, start + j]
    T.sync_threads()


@T.macro
def make_tiles(local, desc, used, counts, flags, wave, group, arrivals, ticket):
    tx = T.get_thread_binding()
    # Two warps count the 16-row expert tiles represented by ready sources.
    observed = T.alloc_shared((2,), "int32")
    if tx < E:
        bits = T.alloc_var("uint32", init=0)
        for src in T.unroll(R):
            if ((group >> src) & 1) != 0:
                bits = bits | ((local[IDS + src * E + tx] & T.uint32(TOKEN_MASK)) << (TOKENS * src))
        if wave == 0:
            count = T.call_extern("int32", "__popc", bits)
            nonempty = T.cast(T.ballot_sync(count > 0), "uint32")
            overflow = T.cast(T.ballot_sync(count > 16), "uint32")
            if tx % 32 == 0:
                observed[tx // 32] = T.call_extern("int32", "__popc", nonempty) + T.call_extern("int32", "__popc", overflow)
            if group != 255 and tx >= 8:
                bits = 0
            used[tx] = bits
        else:
            bits = bits & ~used[tx]
        rows = T.call_extern("int32", "__popc", bits)
        if rows > 0:
            tiles = T.if_then_else(rows > 16, 2, 1)
            first = T.atomic_add(counts[0], tiles, return_prev=True)
            for i in T.serial(tiles):
                tile = first + i
                # Each half of the 32-token mask fits in one MMA tile.
                mask = T.if_then_else(tiles == 1, bits, T.if_then_else(i == 0, bits & T.uint32(0xFFFF), bits & T.uint32(0xFFFF0000)))
                desc[tile, TILE_ROW_MASK] = T.reinterpret("int32", mask)
                desc[tile, 0] = tx
                desc[tile, 1] = T.call_extern("int32", "__popc", mask)
                flags[PACKED + tile] = 0
                flags[GATED + tile] = 0
    T.sync_threads()
    # One warp expands one descriptor. A set bit's prefix popcount is its sorted row.
    first_tile = T.if_then_else(wave == 0, 0, flags[WAVE_END])
    for batch in T.serial(T.ceildiv(counts[0] - first_tile, EXPERT_THREADS // 32)):
        tile = first_tile + batch * (EXPERT_THREADS // 32) + tx // 32
        if tile < counts[0]:
            mask = T.reinterpret("uint32", desc[tile, TILE_ROW_MASK])
            lane = tx % 32
            bit = T.uint32(1) << lane
            if mask & bit != 0:
                row = T.call_extern("int32", "__popc", mask & (bit - T.uint32(1)))
                desc[tile, 2 + row] = lane
    T.sync_threads()
    if wave == 0 and tx == 0:
        # A half-wave covers four of eight sources. Its extrapolated count
        # selects a cohort width only; the descriptors still use exact masks.
        estimated_tiles = (observed[0] + observed[1]) * T.if_then_else(group == 255, 1, 2)
        # Blocks that acquired a ticket before the first wave is published
        # are resident and can safely join the per-tile barriers.
        resident = T.cast(T.atomic_load(arrivals[0], memory_order="relaxed") - ticket[0], "int32")
        flags[RESIDENT] = resident
        available = T.max(1, resident - 1)
        flags[COHORT_WIDTH] = T.if_then_else(estimated_tiles * 8 <= available and available >= 8, 8, 4)
    T.sync_threads()


@T.macro
def run_expert_tiles(local, ap, asp, desc, state, gu, gs, gb, dp, dbytes, dscale, dn, ds, db, peers, rank, epoch, wid, workers, limit):
    tx = T.get_thread_binding()
    # Specialize the four- and eight-block loops. The fallback covers
    # unusually low residency without waiting for unscheduled blocks.
    width = limit if limit != 0 else workers
    groups = workers // width
    shard = wid // groups
    group = wid % groups
    # Adjacent resident blocks start on different tiles within each shard.
    next_tile = T.alloc_var("int32", init=group)
    for wave in T.serial(2):
        # All workers acquired the first wave when reading COHORT_WIDTH.
        if wave != 0:
            if tx == 0:
                while T.atomic_load(state[WAVE_EPOCH + wave], memory_order="acquire") != epoch:
                    T.evaluate(0)
            T.sync_threads()
        end = state[WAVE_END + wave]
        while next_tile < end:
            tile = next_tile
            for off in T.serial(T.ceildiv(8, width)):
                if shard + off * width < 8:
                    pack_tile(local, ap, asp, desc, tile, shard + off * width, EXPERT_THREADS)
            T.sync_threads()
            if tx == 0:
                T.atomic_add(state[PACKED + tile], 1, memory_order="acq_rel")
                while T.atomic_load(state[PACKED + tile], memory_order="acquire") != width:
                    T.evaluate(0)
            T.sync_threads()
            for off in T.serial(T.ceildiv(GATE_PARTS, width)):
                if shard + off * width < GATE_PARTS:
                    gate_tile(ap, asp, gu, gs, gb, dp, dbytes, desc, tile, shard + off * width, EXPERT_THREADS)
            T.sync_threads()
            if tx == 0:
                T.atomic_add(state[GATED + tile], 1, memory_order="acq_rel")
                while T.atomic_load(state[GATED + tile], memory_order="acquire") != width:
                    T.evaluate(0)
            T.sync_threads()
            for off in T.serial(T.ceildiv(DOWN_PARTS, width)):
                if shard + off * width < DOWN_PARTS:
                    down_tile(dp, dscale, dn, ds, db, peers, desc, tile, shard + off * width, rank, EXPERT_THREADS)
            next_tile += groups


@T.macro
def publish_routes(ids, peers, arrivals, rank):
    tx = T.get_thread_binding()
    masks = T.alloc_shared((R * E,), "uint32")
    for n in T.serial(T.ceildiv(R * E, EXPERT_THREADS)):
        if n * EXPERT_THREADS + tx < R * E:
            masks[n * EXPERT_THREADS + tx] = 0
    T.sync_threads()
    for step in T.serial(T.ceildiv(TOKENS * TOP, EXPERT_THREADS)):
        idx = step * EXPERT_THREADS + tx
        if idx < TOKENS * TOP:
            token, slot = idx // TOP, idx % TOP
            route_id = ids[token, slot]
            expert = T.cast(route_id, "int32")
            first_slot = slot - T.cast(route_id >> 32, "int32")
            mask = (T.uint32(1) << token) | (T.cast(first_slot, "uint32") << (TOKENS + SLOT_BITS * token))
            T.atomic_or(masks[expert], mask)
    T.sync_threads()
    for n in T.serial(T.ceildiv(R * E, EXPERT_THREADS)):
        e = n * EXPERT_THREADS + tx
        if e < R * E:
            dest = T.make_tensor(peers[e // E], (WORDS,), "uint32")
            dest[IDS + rank * E + e % E] = masks[e]
    T.sync_threads()
    # A preceding routed launch completes all its admission tickets before
    # this stream starts preparing the next input.
    if tx < R:
        previous_blocks = T.atomic_load(arrivals[0], memory_order="acquire")
        epoch = T.cast((previous_blocks // T.uint64(PERSISTENT_BLOCKS)) & T.uint64(0x3FFFFFFF), "uint32") + T.uint32(1)
        dest = T.make_tensor(peers[tx], (WORDS,), "uint32")
        T.atomic_store(dest[rank], epoch, memory_order="release", scope="system")


def compile_standalone_prepare():
    @T.prim_func
    def prepare(x: T.Tensor((TOKENS, H), "bfloat16"), peers: T.Tensor((R,), T.ptr), rank: T.int32):
        with T.Kernel(32, threads=EXPERT_THREADS) as job:
            broadcast_payload(x, peers, rank, EXPERT_THREADS, job)

    @T.prim_func
    def send(
        ids: T.Tensor((TOKENS, TOP), "int64"),
        route_ids: T.Tensor((TOKENS, TOP), "int64"),
        peers: T.Tensor((R,), T.ptr),
        arrivals: T.Tensor((1,), "uint64"),
        rank: T.int32,
    ):
        with T.Kernel(1, threads=EXPERT_THREADS):
            # Repeated external IDs share one expert evaluation. Record the
            # distance to their first slot in the high word for combine.
            idx = T.get_thread_binding()
            if idx < TOKENS * TOP:
                token, slot = idx // TOP, idx % TOP
                expert = ids[token, slot]
                first = T.alloc_var("int32", init=slot)
                for other in T.serial(slot):
                    if ids[token, other] == expert:
                        first = T.min(first, other)
                route_ids[token, slot] = (T.cast(slot - first, "int64") << 32) | expert
            T.sync_threads()
            publish_routes(route_ids, peers, arrivals, rank)

    return tuple(
        tilelang.compile(func, target="ppu", execution_backend="tvm_ffi").adapter.get_exportable_executable().jit().main
        for func in (prepare, send)
    )


def compile_persistent():
    threads, blocks = EXPERT_THREADS, PERSISTENT_BLOCKS

    @T.prim_func
    def routed(
        ids: T.Tensor((TOKENS, TOP), "int64"),
        weights: T.Tensor((TOKENS, TOP), "float32"),
        gu: T.Tensor((E * 32 * 64 * 512,), "uint32"),
        gs: T.Tensor((E * 32 * 64 * 32,), "uint32"),
        dn: T.Tensor((E * 64 * 16 * 512,), "uint32"),
        ds: T.Tensor((E * 64 * 16 * 32,), "uint32"),
        gb: T.Tensor((E, 2 * I), "float32"),
        db: T.Tensor((E, H), "float32"),
        out: T.Tensor((TOKENS, H), "float32"),
        shared_result: T.Tensor((TOKENS, H), "float32"),
        layer_out: T.Tensor((TOKENS, H), "bfloat16"),
        gate_logits: T.Tensor((8, TOKENS, LOGITS), "float32"),
        write_layer_output: T.bool,
        peers: T.Tensor((R,), T.ptr),
        arrivals: T.Tensor((1,), "uint64"),
        state: T.Tensor((STATE_WORDS,), "int32"),
        desc: T.Tensor((MAX_TILES, TILE_ROW_MASK + 1), "int32"),
        ap: T.Tensor((MAX_TILES * 64 * 128,), "uint32"),
        asp: T.Tensor((MAX_TILES * 64 * 32,), "uint32"),
        dp: T.Tensor((MAX_TILES * 16 * 128,), "uint32"),
        dscale: T.Tensor((MAX_TILES * 16 * 32,), "uint32"),
        rank: T.int32,
    ):
        with T.Kernel(blocks, threads=threads):
            tx = T.get_thread_binding()
            local = T.make_tensor(peers[rank], (WORDS,), "uint32")
            dbytes = T.view(dscale, (MAX_TILES * 16 * 128,), "uint8")
            ticket = T.alloc_shared((1,), "uint64")
            cursor = T.alloc_shared((1,), "int32")
            count = T.alloc_shared((1,), "int32")
            mask = T.alloc_shared((1,), "int32")
            used = T.alloc_shared((E,), "uint32")
            # A device-side arrival ticket keeps captured replays independent of the host.
            if tx == 0:
                ticket[0] = T.atomic_add(arrivals[0], T.uint64(1), return_prev=True)
            T.sync_threads()
            epoch = T.cast((ticket[0] // T.uint64(blocks)) & T.uint64(0x3FFFFFFF), "int32") + 1
            worker = T.cast(ticket[0] % T.uint64(blocks), "int32")
            if worker == 0:
                if tx == 0:
                    state[FINISHED] = 0
                    count[0] = 0
                    mask[0] = 0
                T.sync_threads()
                # Start an early subset once either four-rank group is ready.
                # The second wave picks up every token omitted from the first.
                for wave in T.serial(2):
                    if tx < 32:
                        selected = T.alloc_var("int32", init=0)
                        # Each of the first eight lanes acquires one sender's epoch.
                        while selected == 0:
                            ready = T.alloc_var("bool", init=False)
                            if tx < R:
                                ready = T.atomic_load(local[tx], memory_order="acquire", scope="system") == T.cast(epoch, "uint32")
                            arriving = T.cast(T.ballot_sync(ready), "int32")
                            if arriving == 255:
                                selected = 255
                            elif wave == 0 and (arriving & 15) == 15:
                                selected = 15
                            elif wave == 0 and (arriving & 240) == 240:
                                selected = 240
                        if tx == 0:
                            mask[0] = selected
                    T.sync_threads()
                    make_tiles(local, desc, used, count, state, wave, mask[0], arrivals, ticket)
                    if tx == 0:
                        state[WAVE_END + wave] = count[0]
                        T.atomic_store(state[WAVE_EPOCH + wave], epoch, memory_order="release")
                    T.sync_threads()
            # Every graph replay selects a width from this epoch's routing masks.
            if tx == 0:
                while T.atomic_load(state[WAVE_EPOCH], memory_order="acquire") != epoch:
                    T.evaluate(0)
                cursor[0] = state[COHORT_WIDTH]
            T.sync_threads()
            resident = state[RESIDENT]
            workers = T.max(1, resident - 1)
            wid = T.if_then_else(resident == 1, worker, worker - 1)
            requested = cursor[0]
            width = T.min(workers, requested)
            groups = workers // width
            if wid >= 0 and wid < width * groups:
                if requested == 8:
                    run_expert_tiles(
                        local, ap, asp, desc, state, gu, gs, gb, dp, dbytes, dscale, dn, ds, db, peers, rank, epoch, wid, workers, 8
                    )
                elif workers >= 4:
                    run_expert_tiles(
                        local, ap, asp, desc, state, gu, gs, gb, dp, dbytes, dscale, dn, ds, db, peers, rank, epoch, wid, workers, 4
                    )
                else:
                    run_expert_tiles(
                        local, ap, asp, desc, state, gu, gs, gb, dp, dbytes, dscale, dn, ds, db, peers, rank, epoch, wid, workers, 0
                    )
                T.sync_threads()
                if tx == 0:
                    cursor[0] = T.atomic_add(state[FINISHED], 1, memory_order="acq_rel", scope="system", return_prev=True)
                T.sync_threads()
                if cursor[0] + 1 == groups * width and tx < R:
                    receiver = T.make_tensor(peers[tx], (WORDS,), "uint32")
                    T.atomic_store(receiver[R + rank], T.cast(epoch, "uint32"), memory_order="release", scope="system")
                T.sync_threads()
                if wid == 0:
                    if tx < R:
                        while T.atomic_load(local[R + tx], memory_order="acquire", scope="system") != T.cast(epoch, "uint32"):
                            T.evaluate(0)
                    T.sync_threads()
                    if tx == 0:
                        T.atomic_store(state[RETURN_EPOCH], epoch, memory_order="release")
                elif tx == 0:
                    while T.atomic_load(state[RETURN_EPOCH], memory_order="acquire") != epoch:
                        T.evaluate(0)
                T.sync_threads()
                for part in T.serial(T.ceildiv(TOKENS * H, threads * groups * width)):
                    idx = (wid + part * groups * width) * threads + tx
                    if idx < TOKENS * H:
                        token, h = idx // H, idx % H
                        partial = T.alloc_local((R,), "float32")
                        T.clear(partial)
                        # Issue the independent peer loads before the ordered FP32 reduction.
                        values = T.alloc_local((TOP,), "float32")
                        for k in T.unroll(TOP):
                            route_id = ids[token, k]
                            owner = T.cast(route_id, "int32") // E
                            slot = k - T.cast(route_id >> 32, "int32")
                            result = T.make_tensor(peers[owner], (WORDS * 2,), "bfloat16")
                            result_row = (rank * TOP + slot) * TOKENS + token
                            values[k] = T.cast(result[RESULT * 2 + result_row * H + h], "float32")
                        for k in T.unroll(TOP):
                            owner = T.cast(ids[token, k], "int32") // E
                            partial[owner] = T.call_extern("float32", "__fmaf_rn", values[k], weights[token, k], partial[owner])
                        total = T.alloc_var("float32", init=0)
                        for r in T.unroll(R):
                            total = T.call_extern("float32", "__fadd_rn", total, partial[r])
                        out[token, h] = total
                        if write_layer_output:
                            gate = T.alloc_var("float32", init=0)
                            for z in T.unroll(8):
                                gate += gate_logits[z, token, R * E]
                            scaled = -gate * T.float32(1.4426950216293335)
                            residual = T.call_extern("float32", "__fmaf_rn", -gate, T.float32(1.4426950216293335), -scaled)
                            exp_gate = T.exp2(scaled) * T.call_extern(
                                "float32", "__fmaf_rn", residual, T.float32(0.6931471805599453), T.float32(1)
                            )
                            layer_out[token, h] = T.cast(
                                total + T.cast(T.cast(shared_result[token, h], "bfloat16"), "float32") / (1 + exp_gate), "bfloat16"
                            )

    return tilelang.compile(
        routed,
        target="ppu",
        execution_backend="tvm_ffi",
        pass_configs={
            PassConfigKey.TL_ENABLE_FAST_MATH: True,
            PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
            PassConfigKey.TL_DISABLE_SAFE_MEMORY_ACCESS: True,
        },
    )


class DslRoutedMoE:
    """One stream-ordered routed workspace per rank, with device-side epochs."""

    def __init__(self, session, stack):
        import torch
        import torch.distributed as dist
        import tvm_ffi
        from tilelang import tvm

        if session.world != R:
            raise ValueError("The routed workspace requires eight local ranks")
        self.session = session
        self.device = tvm.device(getattr(tvm_ffi.DLDeviceType, "kDLPPU", 19), session.device.index)
        self._standalone = None
        self.kernel = compile_persistent().adapter.get_exportable_executable().jit().main

        @T.prim_func
        def initialize(peers: T.Tensor((R,), T.ptr), rank: T.int32):
            with T.Kernel(1, threads=32):
                lane = T.get_thread_binding()
                local = T.make_tensor(peers[rank], (WORDS,), "uint32")
                if lane < 2 * R:
                    local[lane] = 0

        init = tilelang.compile(initialize, target="ppu", execution_backend="tvm_ffi")
        _, self.peers = stack.enter_context(session.allocate(WORDS * 4))
        with tvm_ffi.use_raw_stream(self.device, torch.cuda.current_stream(session.device).cuda_stream):
            init.adapter.get_exportable_executable().jit().main(self.peers, session.rank)
        self.arrivals = torch.zeros(1, dtype=torch.uint64, device=session.device)
        self.state = torch.zeros(STATE_WORDS, dtype=torch.int32, device=session.device)
        self.desc = torch.empty((MAX_TILES, TILE_ROW_MASK + 1), dtype=torch.int32, device=session.device)
        self.workspace = tuple(
            torch.zeros(MAX_TILES * ktiles * lane_words, dtype=torch.uint32, device=session.device)
            for ktiles, lane_words in ((64, 128), (64, 32), (16, 128), (16, 32))
        )
        # Unused output arguments for the standalone path alias existing storage.
        self.scratch_output = self.workspace[0].view(torch.bfloat16)[: TOKENS * H].view(TOKENS, H)
        self.scratch_gate = self.workspace[1].view(torch.float32)[: 8 * TOKENS * LOGITS].view(8, TOKENS, LOGITS)
        torch.cuda.synchronize(session.device)
        dist.barrier()

    def prepare_standalone(self):
        """Prepare the raw-input entry once per workspace, before capturing standalone runs."""
        import torch

        if self._standalone is None:
            prepare, send = compile_standalone_prepare()
            route_ids = torch.empty((TOKENS, TOP), dtype=torch.int64, device=self.session.device)
            self._standalone = prepare, send, route_ids

    def run(self, x, ids, weights, gu, gs, dn, ds, gb, db, out):
        """Stage raw activations and an externally supplied top-k, then run the routed core."""
        import torch
        import tvm_ffi

        self.prepare_standalone()
        prepare, send, route_ids = self._standalone
        with tvm_ffi.use_raw_stream(self.device, torch.cuda.current_stream(self.session.device).cuda_stream):
            prepare(x, self.peers, self.session.rank)
            send(ids, route_ids, self.peers, self.arrivals, self.session.rank)
        self.run_prepared(route_ids, weights, gu, gs, dn, ds, gb, db, out)

    def run_prepared(self, ids, weights, gu, gs, dn, ds, gb, db, out, layer_buffers=None):
        """Consume published routes. With (shared, BF16 output, gate logits), also finish the layer."""
        import torch
        import tvm_ffi

        packed = tuple(value.view(torch.uint32).view(-1) for value in (gu, gs, dn, ds))
        write_layer_output = layer_buffers is not None
        if not write_layer_output:
            layer_buffers = (out, self.scratch_output, self.scratch_gate)
        with tvm_ffi.use_raw_stream(self.device, torch.cuda.current_stream(self.session.device).cuda_stream):
            self.kernel(
                ids,
                weights,
                *packed,
                gb,
                db,
                out,
                *layer_buffers,
                write_layer_output,
                self.peers,
                self.arrivals,
                self.state,
                self.desc,
                *self.workspace,
                self.session.rank,
            )
