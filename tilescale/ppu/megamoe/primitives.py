"""Shared PPU TileLang operations. Keep launches and memory ownership in each schedule."""

from tilelang.ppu import language as T


@T.macro
def exponent(amax):
    return (T.reinterpret("uint32", T.max(amax, T.float32(1e-10)) / T.float32(6)) + T.uint32(0x007FFFFF)) >> 23


@T.macro
def sys_fence():
    T.call_extern("void", "__threadfence_system")


@T.macro
def gpu_fence():
    T.call_extern("void", "__threadfence_block")


@T.macro
def clock64():
    return T.call_extern("uint64", "clock64")


@T.macro
def stage_mx_scale_panel(src, arena, dst_byte, expert, first_row, expert_rows, panel_rows, bank_rows, bank_stride, k_scales, threads):
    """Issue aligned 16-byte copies; the caller commits them with its first data stage.

    Each source row holds k_scales packed uint16 scale pairs. Logical rows are
    contiguous within a bank. The shared panel occupies panel_rows*k_scales*2
    bytes and stays live until the last consumer has read it. k_scales/8 is a
    power of two, and the panel contains a whole number of CTA copy rounds.
    """
    tx = T.get_thread_binding()
    vectors = k_scales // 8
    for step in T.unroll(panel_rows * vectors // threads):
        packet = step * threads + tx
        row, vector = packet // vectors, packet % vectors
        source_row = first_row + (row // bank_rows) * bank_stride + row % bank_rows
        src_byte = ((expert * expert_rows + source_row) * k_scales + vector * 8) * 2
        vec_in_smem = vector ^ ((row // 2) % vectors)
        sm_byte = dst_byte + (row * vectors + vec_in_smem) * 16
        T.ptx_cp_async(
            T.tvm_access_ptr(T.type_annotation("uint8"), arena.data, sm_byte, 16, 2),
            T.tvm_access_ptr(T.type_annotation("uint8"), src.data, src_byte, 16, 1),
            16,
        )


@T.macro
def scale_panel_word(row, k_pair, k_scales):
    """uint32 word index of two consecutive packed uint16 scales within the panel."""
    vectors = k_scales // 8
    return row * (k_scales // 2) + ((k_pair // 4) ^ ((row // 2) % vectors)) * 4 + k_pair % 4
