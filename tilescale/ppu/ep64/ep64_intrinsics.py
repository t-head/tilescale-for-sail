"""PPU 1.5 (``ZW-M890P``) inline PTX / HGGC intrinsics for EP64 MNNVL-64 W4A8 Decode MegaMoE.

Extends the verified EP8 V5 intrinsics with EP64 cross-node MNNVL-64 primitives:
  1. Hardware 0-TC-cycle PRMT & FP4-MMA E2M1 -> E5M2 dequantizers for unified V5 weights.
  2. Hardware AIU 2D bulk-tensor DMA (16 KiB ``BN=256`` & 4 KiB ``BN=128``, ``.rt`` and
     ``.LLC::128B``) + 128B-swizzled activation DMA & ``ldmatrix``.
  3. 512B / 256B warp-bulk local and cross-node MNNVL-64 non-coherent posted P2P stores
     (``__ppu_remote_store_bulk_ncp_b32x4`` / ``b32x2``) and 5-way pipelined remote pull
     (``ppu_copy_row5120_pull_pipe5``).
  4. Zero-spill 2-pass uint4 MidQ V2 (``ppu_quant_row2304_2pass_v4``) and batched 6-way
     L2-cached Combine (BF16 and optional blk128 FP8) with fused Shared Expert add.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

PPU_TARGET: Mapping[str, Any] = MappingProxyType({"kind": "ppu", "arch": "ppu_15"})

PASS_CFGS_LOW_REG: Mapping[str, Any] = MappingProxyType(
    {
        "tl.enable_fast_math": True,
        "tl.disable_thread_storage_sync": True,
        "tl.disable_warp_specialized": True,
        "tl.disable_tma_lower": True,
        "tl.disable_safe_memory_legalize": True,
        "tl.device_compile_flags": ("-use_fast_math",),
    }
)

PASS_CFGS_GEMM_FAST: Mapping[str, Any] = MappingProxyType(
    {
        "tl.enable_fast_math": True,
        "tl.disable_thread_storage_sync": True,
        "tl.disable_warp_specialized": True,
        "tl.disable_tma_lower": True,
        "tl.disable_safe_memory_legalize": True,
        "tl.device_compile_flags": (
            "-use_fast_math",
            "-dopt",
            "3",
            "-Xllvm",
            "-ppu-patch-fence-ppu=false",
            "-Xllvm",
            "-wno-loop-miss-transform",
            "-Xllvm",
            "-ppu-cg-to-kp1=true",
            "-Xllvm",
            "-ppu-fix-uninit=true",
            "-Xllvm",
            "-ppu-simt-branch=false",
        ),
    }
)


def jit_target(target: Mapping[str, Any] = PPU_TARGET) -> dict[str, Any]:
    return dict(target)


def jit_pass_configs(cfg: Mapping[str, Any]) -> dict[str, Any]:
    return {k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.items()}


DSV41_EP64_INTRINSICS = r"""
#include <stdint.h>
#include <hggc_runtime.h>
#include <hggc_fp16.h>
#include <hggc_fp8.h>
#include <hgrt/hggc_extend_device_functions.h>

// ---- 1. Bit-exact 0-TC-cycle PRMT E2M1 -> E5M2 dequantizer ----
static __device__ __forceinline__ void ppu_dequant_k32_b(
    unsigned p0, unsigned p1, unsigned sw, int hi_half, unsigned* b_e5
) {
    unsigned b0 = __byte_perm(sw, sw, hi_half ? 0x2222u : 0x0000u);
    unsigned b1 = __byte_perm(sw, sw, hi_half ? 0x3333u : 0x1111u);
    unsigned lo0 = (0x0a080400u + b0) & 0xffffff00u;
    unsigned hi0 = 0x12100e0cu + b0;
    unsigned lo1 = (0x0a080400u + b1) & 0xffffff00u;
    unsigned hi1 = 0x12100e0cu + b1;
    unsigned p0_s = p0 << 4;
    unsigned p1_s = p1 << 4;
    unsigned p0_hi = p0 >> 16;
    unsigned p1_hi = p1 >> 16;
    b_e5[0] = __byte_perm(lo0, hi0, p0 & 0x7777u) | (__byte_perm(p0, p0_s, 0x1504u) & 0x80808080u);
    b_e5[1] = __byte_perm(lo0, hi0, p0_hi & 0x7777u) | (__byte_perm(p0, p0_s, 0x3726u) & 0x80808080u);
    b_e5[2] = __byte_perm(lo1, hi1, p1 & 0x7777u) | (__byte_perm(p1, p1_s, 0x1504u) & 0x80808080u);
    b_e5[3] = __byte_perm(lo1, hi1, p1_hi & 0x7777u) | (__byte_perm(p1, p1_s, 0x3726u) & 0x80808080u);
}

// ---- 1b. Hardware FP4-MMA E2M1 -> E5M2 Dequantizer (Decode low-M BM <= 64) ----
static __device__ __forceinline__ void ppu_fp4_mma_16x16x64(
    float* d,
    unsigned a0, unsigned a1, unsigned a2, unsigned a3,
    unsigned b0, unsigned b1, unsigned b2, unsigned b3,
    unsigned s0, unsigned s1
) {
    float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f, d4 = 0.f, d5 = 0.f, d6 = 0.f, d7 = 0.f;
    asm volatile(
        "ppu.tc02.mma.mx.sync.aligned.m16n16k64.row.col.f32.f4.f4.f32 "
        "{%0, %1, %2, %3, %4, %5, %6, %7}, "
        "{%8, %9, %10, %11}, {%12, %13, %14, %15}, "
        "{%16, %17, %18, %19, %20, %21, %22, %23}, "
        "{%24, %25}, 0, 0, 0;"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3), "=f"(d4), "=f"(d5), "=f"(d6), "=f"(d7)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1), "r"(b2), "r"(b3),
          "f"(d0), "f"(d1), "f"(d2), "f"(d3), "f"(d4), "f"(d5), "f"(d6), "f"(d7),
          "r"(s0), "r"(s1)
    );
    d[0] = d0; d[1] = d1; d[2] = d2; d[3] = d3;
    d[4] = d4; d[5] = d5; d[6] = d6; d[7] = d7;
}

static __device__ __forceinline__ unsigned ppu_cvt_e5m2x4(float f0, float f1, float f2, float f3) {
    unsigned out;
    asm volatile(
        "{\n"
        ".reg .b16 lo, hi;\n"
        "ppu.cvt.rtte.satfinite.e5m2x2.f32 lo, %1, %2;\n"
        "ppu.cvt.rtte.satfinite.e5m2x2.f32 hi, %3, %4;\n"
        "ppu.mov.b32 %0, {lo, hi};\n"
        "}"
        : "=r"(out) : "f"(f1), "f"(f0), "f"(f3), "f"(f2)
    );
    return out;
}

static __device__ __forceinline__ void ppu_init_id4_v5(int lane, unsigned* id4) {
    unsigned bg  = (unsigned)lane >> 2u;
    unsigned bq  = (unsigned)lane & 3u;
    unsigned sub = bg & 1u;
    if (bq == (bg >> 1u)) {
        unsigned base = 2u << (4u * sub);
        id4[0] = base;
        id4[1] = base << 8u;
        id4[2] = base << 16u;
        id4[3] = base << 24u;
    } else {
        id4[0] = 0u; id4[1] = 0u; id4[2] = 0u; id4[3] = 0u;
    }
}

static __device__ __forceinline__ unsigned ppu_v5_scale_to_ue8m0(unsigned sw_v5) {
    unsigned u = ((sw_v5 >> 2u) & 0x3F3F3F3Fu) + 0x72727272u;
    return __byte_perm(u, u, 0x3120u);
}

static __device__ __forceinline__ void ppu_fp4_dequant_k32_v5(
    unsigned p0, unsigned p1, unsigned p2, unsigned p3,
    unsigned s_ue8m0, const unsigned* id4, int hi_k32, unsigned* e5
) {
    float df[8];
    if (hi_k32 == 0) {
        ppu_fp4_mma_16x16x64(df, p0, p1, p2, p3, id4[0], 0u, id4[1], 0u, s_ue8m0, 0x7f7f7f7fu);
        e5[0] = ppu_cvt_e5m2x4(df[0], df[1], df[4], df[5]);
        e5[2] = ppu_cvt_e5m2x4(df[2], df[3], df[6], df[7]);
        ppu_fp4_mma_16x16x64(df, p0, p1, p2, p3, id4[2], 0u, id4[3], 0u, s_ue8m0, 0x7f7f7f7fu);
        e5[1] = ppu_cvt_e5m2x4(df[0], df[1], df[4], df[5]);
        e5[3] = ppu_cvt_e5m2x4(df[2], df[3], df[6], df[7]);
    } else {
        ppu_fp4_mma_16x16x64(df, p0, p1, p2, p3, 0u, id4[0], 0u, id4[1], s_ue8m0, 0x7f7f7f7fu);
        e5[0] = ppu_cvt_e5m2x4(df[0], df[1], df[4], df[5]);
        e5[2] = ppu_cvt_e5m2x4(df[2], df[3], df[6], df[7]);
        ppu_fp4_mma_16x16x64(df, p0, p1, p2, p3, 0u, id4[2], 0u, id4[3], s_ue8m0, 0x7f7f7f7fu);
        e5[1] = ppu_cvt_e5m2x4(df[0], df[1], df[4], df[5]);
        e5[3] = ppu_cvt_e5m2x4(df[2], df[3], df[6], df[7]);
    }
}

static __device__ __forceinline__ void ppu_fp4_dequant_k32_pair_v5(
    const unsigned* b0, const unsigned* b1,
    unsigned s0_mx, unsigned s1_mx, const unsigned* id4, int hi_k32,
    unsigned* e5_0, unsigned* e5_1
) {
    float d0[8], d1[8];
    if (hi_k32 == 0) {
        ppu_fp4_mma_16x16x64(d0, b0[0], b0[1], b0[2], b0[3], id4[0], 0u, id4[1], 0u, s0_mx, 0x7f7f7f7fu);
        ppu_fp4_mma_16x16x64(d1, b1[0], b1[1], b1[2], b1[3], id4[0], 0u, id4[1], 0u, s1_mx, 0x7f7f7f7fu);
        e5_0[0] = ppu_cvt_e5m2x4(d0[0], d0[1], d0[4], d0[5]);
        e5_0[2] = ppu_cvt_e5m2x4(d0[2], d0[3], d0[6], d0[7]);
        e5_1[0] = ppu_cvt_e5m2x4(d1[0], d1[1], d1[4], d1[5]);
        e5_1[2] = ppu_cvt_e5m2x4(d1[2], d1[3], d1[6], d1[7]);
        ppu_fp4_mma_16x16x64(d0, b0[0], b0[1], b0[2], b0[3], id4[2], 0u, id4[3], 0u, s0_mx, 0x7f7f7f7fu);
        ppu_fp4_mma_16x16x64(d1, b1[0], b1[1], b1[2], b1[3], id4[2], 0u, id4[3], 0u, s1_mx, 0x7f7f7f7fu);
        e5_0[1] = ppu_cvt_e5m2x4(d0[0], d0[1], d0[4], d0[5]);
        e5_0[3] = ppu_cvt_e5m2x4(d0[2], d0[3], d0[6], d0[7]);
        e5_1[1] = ppu_cvt_e5m2x4(d1[0], d1[1], d1[4], d1[5]);
        e5_1[3] = ppu_cvt_e5m2x4(d1[2], d1[3], d1[6], d1[7]);
    } else {
        ppu_fp4_mma_16x16x64(d0, b0[0], b0[1], b0[2], b0[3], 0u, id4[0], 0u, id4[1], s0_mx, 0x7f7f7f7fu);
        ppu_fp4_mma_16x16x64(d1, b1[0], b1[1], b1[2], b1[3], 0u, id4[0], 0u, id4[1], s1_mx, 0x7f7f7f7fu);
        e5_0[0] = ppu_cvt_e5m2x4(d0[0], d0[1], d0[4], d0[5]);
        e5_0[2] = ppu_cvt_e5m2x4(d0[2], d0[3], d0[6], d0[7]);
        e5_1[0] = ppu_cvt_e5m2x4(d1[0], d1[1], d1[4], d1[5]);
        e5_1[2] = ppu_cvt_e5m2x4(d1[2], d1[3], d1[6], d1[7]);
        ppu_fp4_mma_16x16x64(d0, b0[0], b0[1], b0[2], b0[3], 0u, id4[2], 0u, id4[3], s0_mx, 0x7f7f7f7fu);
        ppu_fp4_mma_16x16x64(d1, b1[0], b1[1], b1[2], b1[3], 0u, id4[2], 0u, id4[3], s1_mx, 0x7f7f7f7fu);
        e5_0[1] = ppu_cvt_e5m2x4(d0[0], d0[1], d0[4], d0[5]);
        e5_0[3] = ppu_cvt_e5m2x4(d0[2], d0[3], d0[6], d0[7]);
        e5_1[1] = ppu_cvt_e5m2x4(d1[0], d1[1], d1[4], d1[5]);
        e5_1[3] = ppu_cvt_e5m2x4(d1[2], d1[3], d1[6], d1[7]);
    }
}

// ---- 2. Hardware AIU 2D Bulk-Tensor DMA (RT & L2-cached) + Swizzled ldmatrix ----
static __device__ __forceinline__ unsigned ppu_smem_u32(const void* p) {
    return (unsigned)__cvta_generic_to_shared(p);
}

static __device__ __forceinline__ void ppu_ld_s_v4(const void* smem_p, unsigned* dst) {
    unsigned s = ppu_smem_u32(smem_p);
    unsigned r0, r1, r2, r3;
    asm("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(s));
    dst[0] = r0; dst[1] = r1; dst[2] = r2; dst[3] = r3;
}

static __device__ __forceinline__ void ppu_ld_cs_v4(const void* p, unsigned* dst) {
    unsigned r0, r1, r2, r3;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "l"(p));
    dst[0] = r0; dst[1] = r1; dst[2] = r2; dst[3] = r3;
}

static __device__ __forceinline__ void ppu_ld_ca_v4(const void* p, unsigned* dst) {
    unsigned r0, r1, r2, r3;
    asm volatile("ld.global.ca.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "l"(p));
    dst[0] = r0; dst[1] = r1; dst[2] = r2; dst[3] = r3;
}

static __device__ __forceinline__ void ppu_aiu_dma_16k_rt(
    void* dst_smem, const void* base_gmem, int total_rows, int row_off
) {
    unsigned sp = ppu_smem_u32(dst_smem);
    unsigned long long str_n = 128ULL * (unsigned long long)total_rows;
    asm volatile(
        "ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.rt.padz.linear.b8 "
        "[%0], [%1], {%2, %3, %4}, {%5, %6, %7}, {%8, %9}, {%10, %11, %12}, %13;\n"
        :: "r"(sp), "l"(base_gmem),
           "r"(128), "r"(total_rows), "r"(1),
           "r"(128), "r"(128), "r"(1),
           "l"(128ULL), "l"(str_n),
           "r"(0), "r"(row_off), "r"(0), "r"(0) : "memory");
}

static __device__ __forceinline__ void ppu_aiu_dma_16k_l2(
    void* dst_smem, const void* base_gmem, int total_rows, int row_off
) {
    unsigned sp = ppu_smem_u32(dst_smem);
    unsigned long long str_n = 128ULL * (unsigned long long)total_rows;
    asm volatile(
        "ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.LLC::128B.padz.linear.b8 "
        "[%0], [%1], {%2, %3, %4}, {%5, %6, %7}, {%8, %9}, {%10, %11, %12}, %13;\n"
        :: "r"(sp), "l"(base_gmem),
           "r"(128), "r"(total_rows), "r"(1),
           "r"(128), "r"(128), "r"(1),
           "l"(128ULL), "l"(str_n),
           "r"(0), "r"(row_off), "r"(0), "r"(0) : "memory");
}

static __device__ __forceinline__ void ppu_aiu_dma_4k_rt(
    void* dst_smem, const void* base_gmem, int total_rows, int row_off
) {
    unsigned sp = ppu_smem_u32(dst_smem);
    unsigned long long str_n = 128ULL * (unsigned long long)total_rows;
    asm volatile(
        "ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.rt.padz.linear.b8 "
        "[%0], [%1], {%2, %3, %4}, {%5, %6, %7}, {%8, %9}, {%10, %11, %12}, %13;\n"
        :: "r"(sp), "l"(base_gmem),
           "r"(128), "r"(total_rows), "r"(1),
           "r"(128), "r"(32), "r"(1),
           "l"(128ULL), "l"(str_n),
           "r"(0), "r"(row_off), "r"(0), "r"(0) : "memory");
}

static __device__ __forceinline__ void ppu_aiu_dma_4k_l2(
    void* dst_smem, const void* base_gmem, int total_rows, int row_off
) {
    unsigned sp = ppu_smem_u32(dst_smem);
    unsigned long long str_n = 128ULL * (unsigned long long)total_rows;
    asm volatile(
        "ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.LLC::128B.padz.linear.b8 "
        "[%0], [%1], {%2, %3, %4}, {%5, %6, %7}, {%8, %9}, {%10, %11, %12}, %13;\n"
        :: "r"(sp), "l"(base_gmem),
           "r"(128), "r"(total_rows), "r"(1),
           "r"(128), "r"(32), "r"(1),
           "l"(128ULL), "l"(str_n),
           "r"(0), "r"(row_off), "r"(0), "r"(0) : "memory");
}

static __device__ __forceinline__ void ppu_aiu_dma_a_swzl(
    void* dst_smem, const void* base_gmem,
    int dim_w, int dim_h, int cube_h, int coord_w, int coord_h
) {
    unsigned sp = ppu_smem_u32(dst_smem);
    unsigned long long str_w = (unsigned long long)dim_w;
    unsigned long long str_n = str_w * (unsigned long long)dim_h;
    asm volatile(
        "ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.LLC::128B.padz.swzl.b8 "
        "[%0], [%1], {%2, %3, %4}, {%5, %6, %7}, {%8, %9}, {%10, %11, %12}, %13;\n"
        :: "r"(sp), "l"(base_gmem),
           "r"(dim_w), "r"(dim_h), "r"(1),
           "r"(128), "r"(cube_h), "r"(1),
           "l"(str_w), "l"(str_n),
           "r"(coord_w), "r"(coord_h), "r"(0), "r"(0) : "memory");
}

static __device__ __forceinline__ void ppu_ldmat_a_swzl(
    const void* smem_stage_base, int coord_h, int coord_w, unsigned* dst
) {
    unsigned base_u32 = ppu_smem_u32(smem_stage_base);
    unsigned long long tsm_add = (unsigned long long)(base_u32 + (unsigned)(coord_h * 128 + coord_w)) >> 4;
    unsigned r0, r1, r2, r3;
    asm volatile(
        "ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0, %1, %2, %3}, [%4], 1, 64, 0;"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "l"(tsm_add));
    dst[0] = r0; dst[1] = r1; dst[2] = r2; dst[3] = r3;
}

static __device__ __forceinline__ void ppu_cp_commit() {
    asm volatile("ppu.cp.async.commit_group;" ::: "memory");
}
static __device__ __forceinline__ void ppu_cp_wait_0() {
    asm volatile("ppu.cp.async.wait_group 0;" ::: "memory");
}
static __device__ __forceinline__ void ppu_cp_wait_1() {
    asm volatile("ppu.cp.async.wait_group 1;" ::: "memory");
}

// ---- 3. Hardware FP8 E4M3 / BF16 conversions & warp reductions ----
static __device__ __forceinline__ unsigned ppu_pack_bf16x2(float a, float b) {
    unsigned r;
    asm volatile("ppu.cvt.rtte.bf16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(b), "f"(a));
    return r;
}

static __device__ __forceinline__ unsigned ppu_pack_e4m3x4_s(float a, float b, float c, float d, float inv_sf) {
    unsigned short h0, h1;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(h0) : "f"(b * inv_sf), "f"(a * inv_sf));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(h1) : "f"(d * inv_sf), "f"(c * inv_sf));
    return ((unsigned)h0) | (((unsigned)h1) << 16);
}

static __device__ __forceinline__ float ppu_bf16_lo_to_f32(unsigned u32) {
    return __uint_as_float((u32 & 0xFFFFu) << 16);
}
static __device__ __forceinline__ float ppu_bf16_hi_to_f32(unsigned u32) {
    return __uint_as_float(u32 & 0xFFFF0000u);
}

static __device__ __forceinline__ unsigned ppu_redux_max_u32(unsigned v) {
    unsigned d;
    asm("redux.sync.max.u32 %0, %1, 0xffffffff;" : "=r"(d) : "r"(v));
    return d;
}

static __device__ __forceinline__ float ppu_warp_max_abs_f32(float v) {
    unsigned u = __float_as_uint(fabsf(v));
    return __uint_as_float(ppu_redux_max_u32(u));
}

static __device__ __forceinline__ unsigned ppu_shfl_u32(unsigned v, int src) {
    return __shfl_sync(0xFFFFFFFFu, v, src);
}
static __device__ __forceinline__ int ppu_shfl_i32(int v, int src) {
    return __shfl_sync(0xFFFFFFFFu, v, src);
}
static __device__ __forceinline__ float ppu_shfl_xor_f32(float v, int mask) {
    return __shfl_xor_sync(0xFFFFFFFFu, v, mask);
}
static __device__ __forceinline__ unsigned ppu_shfl_xor_u32(unsigned v, int mask) {
    return __shfl_xor_sync(0xFFFFFFFFu, v, mask);
}
static __device__ __forceinline__ int ppu_ctz_u32(unsigned x) {
    return __ffs((int)x) - 1;
}
static __device__ __forceinline__ int ppu_warp_scan_inc_i32(int v) {
    int lane = threadIdx.x & 31;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int n = __shfl_up_sync(0xFFFFFFFFu, v, off);
        if (lane >= off) v += n;
    }
    return v;
}

// ---- 4. DS-V4.1 Clamped SwiGLU ----
static __device__ __forceinline__ float ppu_clamped_swiglu(float g, float u, float limit) {
    if (limit > 0.0f) {
        if (g > limit) g = limit;
        if (u > limit) u = limit;
        if (u < -limit) u = -limit;
    }
    float sg = __fdividef(g, 1.0f + __expf(-g));
    return sg * u;
}

// ---- 5. Hardware 512B / 256B Warp-Bulk Local & Remote MNNVL-64 Posted P2P Stores ----
static __device__ __forceinline__ void ppu_st_bulk_soa_peer_512b(
    uint64_t dst_lane0_bytes, int is_local, unsigned r0, unsigned r1, unsigned r2, unsigned r3
) {
    uint64_t u_base = ((uint64_t)__ppu_read_firstlane((unsigned)(dst_lane0_bytes >> 32)) << 32) |
                      (uint64_t)__ppu_read_firstlane((unsigned)(dst_lane0_bytes & 0xFFFFFFFFULL));
    int u_loc = (int)__ppu_read_firstlane((unsigned)is_local);
    uint4 val = make_uint4(r0, r1, r2, r3);
    int lane = threadIdx.x & 31;
    if (u_loc) {
        __ppu_global_stbl_bulk_b32x4(reinterpret_cast<int4*>(u_base) + lane, val);
    } else {
        __ppu_remote_store_bulk_ncp_b32x4(reinterpret_cast<uint4*>(u_base) + lane, val);
    }
}

static __device__ __forceinline__ void ppu_st_bulk_smem_to_peer_512b(
    uint64_t dst_lane0_bytes, int is_local, const void* smem_lane0
) {
    int lane = threadIdx.x & 31;
    unsigned s_base = __ppu_read_firstlane((unsigned)__cvta_generic_to_shared(smem_lane0));
    unsigned s = s_base + (unsigned)(lane * 4);
    unsigned r0, r1, r2, r3;
    asm("ld.shared.u32 %0, [%1];"     : "=r"(r0) : "r"(s));
    asm("ld.shared.u32 %0, [%1+128];" : "=r"(r1) : "r"(s));
    asm("ld.shared.u32 %0, [%1+256];" : "=r"(r2) : "r"(s));
    asm("ld.shared.u32 %0, [%1+384];" : "=r"(r3) : "r"(s));
    uint64_t u_base = ((uint64_t)__ppu_read_firstlane((unsigned)(dst_lane0_bytes >> 32)) << 32) |
                      (uint64_t)__ppu_read_firstlane((unsigned)(dst_lane0_bytes & 0xFFFFFFFFULL));
    int u_loc = (int)__ppu_read_firstlane((unsigned)is_local);
    uint4 val = make_uint4(r0, r1, r2, r3);
    if (u_loc) {
        __ppu_global_stbl_bulk_b32x4(reinterpret_cast<int4*>(u_base) + lane, val);
    } else {
        __ppu_remote_store_bulk_ncp_b32x4(reinterpret_cast<uint4*>(u_base) + lane, val);
    }
}

static __device__ __forceinline__ void ppu_st_bulk_smem_to_peer_256b(
    uint64_t dst_lane0_bytes, int is_local, const void* smem_lane0
) {
    int lane = threadIdx.x & 31;
    unsigned s = __ppu_read_firstlane((unsigned)__cvta_generic_to_shared(smem_lane0)) + (unsigned)(lane * 4);
    unsigned r0, r1;
    asm("ld.shared.u32 %0, [%1];"     : "=r"(r0) : "r"(s));
    asm("ld.shared.u32 %0, [%1+128];" : "=r"(r1) : "r"(s));
    uint64_t u_base = ((uint64_t)__ppu_read_firstlane((unsigned)(dst_lane0_bytes >> 32)) << 32) |
                      (uint64_t)__ppu_read_firstlane((unsigned)(dst_lane0_bytes & 0xFFFFFFFFULL));
    int u_loc = (int)__ppu_read_firstlane((unsigned)is_local);
    uint2 val = make_uint2(r0, r1);
    uint2* dst = reinterpret_cast<uint2*>(u_base) + lane;
    if (u_loc) {
        __ppu_global_store_bulk_b32x2(dst, val);
    } else {
        __ppu_remote_store_bulk_ncp_b32x2(dst, val);
    }
}

static __device__ __forceinline__ void ppu_ld_nc_v4_ptr(const void* p, unsigned* dst) {
    unsigned a0, a1, a2, a3;
    asm("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "l"(p));
    dst[0] = a0; dst[1] = a1; dst[2] = a2; dst[3] = a3;
}
static __device__ __forceinline__ unsigned ppu_ld_nc_u32_ptr(const void* p) {
    unsigned v;
    asm("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}
static __device__ __forceinline__ void ppu_st_wb_v2_ptr(
    void* p, unsigned v0, unsigned v1
) {
    *(uint2*)p = make_uint2(v0, v1);
}

// ---- 6. Coherent P2P / GPU / Sys Memory & Sync Primitives ----
static __device__ __forceinline__ uint64_t ppu_load_peer_addr(const void* peers_ptr, int idx) {
    return ((const uint64_t*)peers_ptr)[idx];
}
static __device__ __forceinline__ void ppu_store_peer_split(unsigned* sm_lo, unsigned* sm_hi, int idx, uint64_t val) {
    sm_lo[idx] = (unsigned)(val & 0xFFFFFFFFULL);
    sm_hi[idx] = (unsigned)(val >> 32);
}
static __device__ __forceinline__ uint64_t ppu_load_peer_split(const unsigned* sm_lo, const unsigned* sm_hi, int idx) {
    return ((uint64_t)sm_hi[idx] << 32) | (uint64_t)sm_lo[idx];
}
static __device__ __forceinline__ void ppu_ld_cs_v4_u64(uint64_t addr, unsigned* dst) {
    unsigned r0, r1, r2, r3;
    asm volatile(
        "ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "l"(addr) : "memory"
    );
    dst[0] = r0; dst[1] = r1; dst[2] = r2; dst[3] = r3;
}
static __device__ __forceinline__ void ppu_ld_cs_v2_u64(uint64_t addr, unsigned* dst) {
    unsigned r0, r1;
    asm volatile(
        "ld.global.cs.v2.u32 {%0, %1}, [%2];"
        : "=r"(r0), "=r"(r1) : "l"(addr) : "memory"
    );
    dst[0] = r0; dst[1] = r1;
}
static __device__ __forceinline__ float ppu_ld_cs_f32_u64(uint64_t addr) {
    float v;
    asm volatile("ld.global.cs.f32 %0, [%1];" : "=f"(v) : "l"(addr) : "memory");
    return v;
}

static __device__ __forceinline__ unsigned ppu_ldbl_u32(uint64_t addr) {
    asm volatile("" ::: "memory");
    return __ldbl(reinterpret_cast<const unsigned*>(addr));
}
static __device__ __forceinline__ void ppu_stbl_u32(uint64_t addr, unsigned v) {
    __stbl(reinterpret_cast<unsigned*>(addr), v);
}
static __device__ __forceinline__ void ppu_stbl_i32_ptr(int* p, int v) {
    __stbl(p, v);
}
static __device__ __forceinline__ void ppu_stbl_f32(uint64_t addr, float v) {
    __stbl(reinterpret_cast<float*>(addr), v);
}
static __device__ __forceinline__ void ppu_stbl_v2_f32(uint64_t addr, float v0, float v1) {
    __stbl(reinterpret_cast<float*>(addr), v0);
    __stbl(reinterpret_cast<float*>(addr + 4ULL), v1);
}
static __device__ __forceinline__ void ppu_warp_fence_sys_uncache() {
    __syncwarp();
    if ((threadIdx.x & 31) == 0) {
        __ppu_threadfence_system_uncache();
    }
}

static __device__ __forceinline__ int ppu_gpu_ld_acq_i32(const int* p) {
    int v;
    asm volatile("ld.global.acquire.gpu.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
static __device__ __forceinline__ void ppu_gpu_st_rel_i32(int* p, int v) {
    asm volatile("st.global.release.gpu.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
static __device__ __forceinline__ int ppu_gpu_add_acqrel_i32(int* p, int v) {
    int old;
    asm volatile("atom.global.acq_rel.gpu.add.s32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(v) : "memory");
    return old;
}
static __device__ __forceinline__ int ppu_gpu_add_rlx_i32(int* p, int v) {
    int old;
    asm volatile("atom.global.relaxed.gpu.add.s32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(v) : "memory");
    return old;
}
static __device__ __forceinline__ int ppu_smem_add_i32(int* p, int v) {
    return atomicAdd(p, v);
}
static __device__ __forceinline__ void ppu_wait_remote_stores() {
    __ppu_wait_remote_vstcnt(0);
    __ppu_wait_vstcnt(0);
}
static __device__ __forceinline__ void ppu_wait_local_stores() {
    __ppu_wait_vstcnt(0);
    __threadfence();
}
static __device__ __forceinline__ int ppu_u32_lt(unsigned a, unsigned b) {
    return a < b ? 1 : 0;
}

// ---- 7. 512B Remote/Local Bulk Copy, 2-Pass MidQ V2, & Batched 6-Way Combine ----
static __device__ __forceinline__ void ppu_copy_row5120_pull_pipe5(
    uint64_t src_row_bytes, int is_local, void* dst_row
) {
    int lane = threadIdx.x & 31;
    uint64_t u_src = ((uint64_t)__ppu_read_firstlane((unsigned)(src_row_bytes >> 32)) << 32) |
                     (uint64_t)__ppu_read_firstlane((unsigned)(src_row_bytes & 0xFFFFFFFFULL));
    uint64_t dst_b = (uint64_t)dst_row;
    uint64_t u_dst = ((uint64_t)__ppu_read_firstlane((unsigned)(dst_b >> 32)) << 32) |
                     (uint64_t)__ppu_read_firstlane((unsigned)(dst_b & 0xFFFFFFFFULL));
    int u_loc = (int)__ppu_read_firstlane((unsigned)is_local);
    const int4* sp = reinterpret_cast<const int4*>(u_src) + lane;
    int4* dp = reinterpret_cast<int4*>(u_dst) + lane;
    if (u_loc) {
        #pragma unroll
        for (int b = 0; b < 5; ++b) {
            int base = b * 64;
            uint4 v0 = __ppu_global_ldcg_bulk_b32x4(sp + base + 0);
            uint4 v1 = __ppu_global_ldcg_bulk_b32x4(sp + base + 32);
            __ppu_global_stbl_bulk_b32x4(dp + base + 0, v0);
            __ppu_global_stbl_bulk_b32x4(dp + base + 32, v1);
        }
    } else {
        uint4 v0 = __ppu_remote_load_bulk_b32x4(sp + 0);
        uint4 v1 = __ppu_remote_load_bulk_b32x4(sp + 32);
        uint4 v2 = __ppu_remote_load_bulk_b32x4(sp + 64);
        uint4 v3 = __ppu_remote_load_bulk_b32x4(sp + 96);
        uint4 v4 = __ppu_remote_load_bulk_b32x4(sp + 128);
        __ppu_global_stbl_bulk_b32x4(dp + 0, v0);
        __ppu_global_stbl_bulk_b32x4(dp + 32, v1);
        __ppu_global_stbl_bulk_b32x4(dp + 64, v2);
        __ppu_global_stbl_bulk_b32x4(dp + 96, v3);
        __ppu_global_stbl_bulk_b32x4(dp + 128, v4);
        uint4 v5 = __ppu_remote_load_bulk_b32x4(sp + 160);
        uint4 v6 = __ppu_remote_load_bulk_b32x4(sp + 192);
        uint4 v7 = __ppu_remote_load_bulk_b32x4(sp + 224);
        uint4 v8 = __ppu_remote_load_bulk_b32x4(sp + 256);
        uint4 v9 = __ppu_remote_load_bulk_b32x4(sp + 288);
        __ppu_global_stbl_bulk_b32x4(dp + 160, v5);
        __ppu_global_stbl_bulk_b32x4(dp + 192, v6);
        __ppu_global_stbl_bulk_b32x4(dp + 224, v7);
        __ppu_global_stbl_bulk_b32x4(dp + 256, v8);
        __ppu_global_stbl_bulk_b32x4(dp + 288, v9);
    }
}

static __device__ __forceinline__ void ppu_copy_row5120_local_bulk(
    uint64_t src_row_bytes, void* dst_row
) {
    int lane = threadIdx.x & 31;
    uint64_t u_src = ((uint64_t)__ppu_read_firstlane((unsigned)(src_row_bytes >> 32)) << 32) |
                     (uint64_t)__ppu_read_firstlane((unsigned)(src_row_bytes & 0xFFFFFFFFULL));
    uint64_t dst_b = (uint64_t)dst_row;
    uint64_t u_dst = ((uint64_t)__ppu_read_firstlane((unsigned)(dst_b >> 32)) << 32) |
                     (uint64_t)__ppu_read_firstlane((unsigned)(dst_b & 0xFFFFFFFFULL));
    const int4* sp = reinterpret_cast<const int4*>(u_src) + lane;
    int4* dp = reinterpret_cast<int4*>(u_dst) + lane;
    #pragma unroll
    for (int b = 0; b < 5; ++b) {
        int base = b * 64;
        uint4 v0 = __ppu_global_ldcg_bulk_b32x4(sp + base + 0);
        uint4 v1 = __ppu_global_ldcg_bulk_b32x4(sp + base + 32);
        __ppu_global_stbl_bulk_b32x4(dp + base + 0, v0);
        __ppu_global_stbl_bulk_b32x4(dp + base + 32, v1);
    }
}

static __device__ __forceinline__ void ppu_quant_row2304_2pass_v4(
    const unsigned* __restrict__ src_bf16_u32,
    unsigned* __restrict__ dst_fp8_u32,
    float* __restrict__ dst_scale_ptr
) {
    int lane = threadIdx.x & 31;
    float amax = 0.0f;
    #pragma unroll
    for (int ch = 0; ch < 4; ++ch) {
        int off = ch * 256 + lane * 8;
        uint4 v0 = *reinterpret_cast<const uint4*>(src_bf16_u32 + off + 0);
        uint4 v1 = *reinterpret_cast<const uint4*>(src_bf16_u32 + off + 4);
        amax = fmaxf(amax, fmaxf(fabsf(ppu_bf16_lo_to_f32(v0.x)), fabsf(ppu_bf16_hi_to_f32(v0.x))));
        amax = fmaxf(amax, fmaxf(fabsf(ppu_bf16_lo_to_f32(v0.y)), fabsf(ppu_bf16_hi_to_f32(v0.y))));
        amax = fmaxf(amax, fmaxf(fabsf(ppu_bf16_lo_to_f32(v0.z)), fabsf(ppu_bf16_hi_to_f32(v0.z))));
        amax = fmaxf(amax, fmaxf(fabsf(ppu_bf16_lo_to_f32(v0.w)), fabsf(ppu_bf16_hi_to_f32(v0.w))));
        amax = fmaxf(amax, fmaxf(fabsf(ppu_bf16_lo_to_f32(v1.x)), fabsf(ppu_bf16_hi_to_f32(v1.x))));
        amax = fmaxf(amax, fmaxf(fabsf(ppu_bf16_lo_to_f32(v1.y)), fabsf(ppu_bf16_hi_to_f32(v1.y))));
        amax = fmaxf(amax, fmaxf(fabsf(ppu_bf16_lo_to_f32(v1.z)), fabsf(ppu_bf16_hi_to_f32(v1.z))));
        amax = fmaxf(amax, fmaxf(fabsf(ppu_bf16_lo_to_f32(v1.w)), fabsf(ppu_bf16_hi_to_f32(v1.w))));
    }
    {
        uint4 vt = *reinterpret_cast<const uint4*>(src_bf16_u32 + 1024 + lane * 4);
        amax = fmaxf(amax, fmaxf(fabsf(ppu_bf16_lo_to_f32(vt.x)), fabsf(ppu_bf16_hi_to_f32(vt.x))));
        amax = fmaxf(amax, fmaxf(fabsf(ppu_bf16_lo_to_f32(vt.y)), fabsf(ppu_bf16_hi_to_f32(vt.y))));
        amax = fmaxf(amax, fmaxf(fabsf(ppu_bf16_lo_to_f32(vt.z)), fabsf(ppu_bf16_hi_to_f32(vt.z))));
        amax = fmaxf(amax, fmaxf(fabsf(ppu_bf16_lo_to_f32(vt.w)), fabsf(ppu_bf16_hi_to_f32(vt.w))));
    }
    float row_amax = ppu_warp_max_abs_f32(amax);
    float sc = fmaxf(row_amax, 1e-10f) * (1.0f / 448.0f);
    float inv_sc = __fdividef(1.0f, sc);
    if (lane == 0) *dst_scale_ptr = sc;
    #pragma unroll
    for (int ch = 0; ch < 4; ++ch) {
        int off = ch * 256 + lane * 8;
        uint4 v0 = *reinterpret_cast<const uint4*>(src_bf16_u32 + off + 0);
        uint4 v1 = *reinterpret_cast<const uint4*>(src_bf16_u32 + off + 4);
        unsigned q0 = ppu_pack_e4m3x4_s(ppu_bf16_lo_to_f32(v0.x), ppu_bf16_hi_to_f32(v0.x),
                                        ppu_bf16_lo_to_f32(v0.y), ppu_bf16_hi_to_f32(v0.y), inv_sc);
        unsigned q1 = ppu_pack_e4m3x4_s(ppu_bf16_lo_to_f32(v0.z), ppu_bf16_hi_to_f32(v0.z),
                                        ppu_bf16_lo_to_f32(v0.w), ppu_bf16_hi_to_f32(v0.w), inv_sc);
        unsigned q2 = ppu_pack_e4m3x4_s(ppu_bf16_lo_to_f32(v1.x), ppu_bf16_hi_to_f32(v1.x),
                                        ppu_bf16_lo_to_f32(v1.y), ppu_bf16_hi_to_f32(v1.y), inv_sc);
        unsigned q3 = ppu_pack_e4m3x4_s(ppu_bf16_lo_to_f32(v1.z), ppu_bf16_hi_to_f32(v1.z),
                                        ppu_bf16_lo_to_f32(v1.w), ppu_bf16_hi_to_f32(v1.w), inv_sc);
        *reinterpret_cast<uint4*>(dst_fp8_u32 + ch * 128 + lane * 4) = make_uint4(q0, q1, q2, q3);
    }
    {
        uint4 vt = *reinterpret_cast<const uint4*>(src_bf16_u32 + 1024 + lane * 4);
        unsigned q0 = ppu_pack_e4m3x4_s(ppu_bf16_lo_to_f32(vt.x), ppu_bf16_hi_to_f32(vt.x),
                                        ppu_bf16_lo_to_f32(vt.y), ppu_bf16_hi_to_f32(vt.y), inv_sc);
        unsigned q1 = ppu_pack_e4m3x4_s(ppu_bf16_lo_to_f32(vt.z), ppu_bf16_hi_to_f32(vt.z),
                                        ppu_bf16_lo_to_f32(vt.w), ppu_bf16_hi_to_f32(vt.w), inv_sc);
        *reinterpret_cast<uint2*>(dst_fp8_u32 + 512 + lane * 2) = make_uint2(q0, q1);
    }
}

static __device__ __forceinline__ void ppu_e4m3x4_to_f32x4(unsigned q, float& f0, float& f1, float& f2, float& f3) {
    __half2 h0 = static_cast<__half2>(
        __hg_cvt_fp8x2_to_halfraw2(static_cast<__hg_fp8x2_storage_t>(q & 0xFFFFu), __HG_E4M3));
    __half2 h1 = static_cast<__half2>(
        __hg_cvt_fp8x2_to_halfraw2(static_cast<__hg_fp8x2_storage_t>(q >> 16), __HG_E4M3));
    float2 v0 = __half22float2(h0);
    float2 v1 = __half22float2(h1);
    f0 = v0.x; f1 = v0.y; f2 = v1.x; f3 = v1.y;
}

static __device__ __forceinline__ void ppu_combine_8fp8_blk128_6x_cs(
    uint64_t sym_out_q_base, uint64_t sym_out_s_base,
    int tok, int col_e8,
    const float* rw_ptr, const unsigned* sh_u32_ptr, int add_shared, unsigned* out_u32_ptr
) {
    float rw0 = __ldg(rw_ptr + 0), rw1 = __ldg(rw_ptr + 1), rw2 = __ldg(rw_ptr + 2);
    float rw3 = __ldg(rw_ptr + 3), rw4 = __ldg(rw_ptr + 4), rw5 = __ldg(rw_ptr + 5);
    int blk = col_e8 >> 4;
    uint64_t base_q = sym_out_q_base + ((uint64_t)(tok * 6) * 5120ULL + (uint64_t)(col_e8 * 8));
    uint64_t base_s = sym_out_s_base + ((uint64_t)(tok * 6) * 40ULL + (uint64_t)blk) * 4ULL;
    const uint64_t q_stride = 5120ULL;
    const uint64_t s_stride = 40ULL * 4ULL;

    unsigned v0[2], v1[2], v2[2], v3[2], v4[2], v5[2];
    float s0, s1, s2, s3, s4, s5;
    int all_ok = (rw0 != 0.0f) & (rw1 != 0.0f) & (rw2 != 0.0f) & (rw3 != 0.0f) & (rw4 != 0.0f) & (rw5 != 0.0f);
    if (all_ok) {
        ppu_ld_cs_v2_u64(base_q + 0ULL * q_stride, v0);
        ppu_ld_cs_v2_u64(base_q + 1ULL * q_stride, v1);
        ppu_ld_cs_v2_u64(base_q + 2ULL * q_stride, v2);
        ppu_ld_cs_v2_u64(base_q + 3ULL * q_stride, v3);
        ppu_ld_cs_v2_u64(base_q + 4ULL * q_stride, v4);
        ppu_ld_cs_v2_u64(base_q + 5ULL * q_stride, v5);
        s0 = rw0 * ppu_ld_cs_f32_u64(base_s + 0ULL * s_stride);
        s1 = rw1 * ppu_ld_cs_f32_u64(base_s + 1ULL * s_stride);
        s2 = rw2 * ppu_ld_cs_f32_u64(base_s + 2ULL * s_stride);
        s3 = rw3 * ppu_ld_cs_f32_u64(base_s + 3ULL * s_stride);
        s4 = rw4 * ppu_ld_cs_f32_u64(base_s + 4ULL * s_stride);
        s5 = rw5 * ppu_ld_cs_f32_u64(base_s + 5ULL * s_stride);
    } else {
        v0[0]=v0[1]=0u; v1[0]=v1[1]=0u; v2[0]=v2[1]=0u; v3[0]=v3[1]=0u; v4[0]=v4[1]=0u; v5[0]=v5[1]=0u;
        s0 = s1 = s2 = s3 = s4 = s5 = 0.f;
        if (rw0 != 0.0f) { ppu_ld_cs_v2_u64(base_q + 0ULL * q_stride, v0); s0 = rw0 * ppu_ld_cs_f32_u64(base_s + 0ULL * s_stride); }
        if (rw1 != 0.0f) { ppu_ld_cs_v2_u64(base_q + 1ULL * q_stride, v1); s1 = rw1 * ppu_ld_cs_f32_u64(base_s + 1ULL * s_stride); }
        if (rw2 != 0.0f) { ppu_ld_cs_v2_u64(base_q + 2ULL * q_stride, v2); s2 = rw2 * ppu_ld_cs_f32_u64(base_s + 2ULL * s_stride); }
        if (rw3 != 0.0f) { ppu_ld_cs_v2_u64(base_q + 3ULL * q_stride, v3); s3 = rw3 * ppu_ld_cs_f32_u64(base_s + 3ULL * s_stride); }
        if (rw4 != 0.0f) { ppu_ld_cs_v2_u64(base_q + 4ULL * q_stride, v4); s4 = rw4 * ppu_ld_cs_f32_u64(base_s + 4ULL * s_stride); }
        if (rw5 != 0.0f) { ppu_ld_cs_v2_u64(base_q + 5ULL * q_stride, v5); s5 = rw5 * ppu_ld_cs_f32_u64(base_s + 5ULL * s_stride); }
    }

    uint4 sv = make_uint4(0u, 0u, 0u, 0u);
    if (add_shared) sv = __ldg(reinterpret_cast<const uint4*>(sh_u32_ptr));

    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;
    if (add_shared) {
        a0 = ppu_bf16_lo_to_f32(sv.x); a1 = ppu_bf16_hi_to_f32(sv.x);
        a2 = ppu_bf16_lo_to_f32(sv.y); a3 = ppu_bf16_hi_to_f32(sv.y);
        a4 = ppu_bf16_lo_to_f32(sv.z); a5 = ppu_bf16_hi_to_f32(sv.z);
        a6 = ppu_bf16_lo_to_f32(sv.w); a7 = ppu_bf16_hi_to_f32(sv.w);
    }
    #define _PPU_ACC_FP8_FAST(WS, V) { \
        float t0, t1, t2, t3, t4, t5, t6, t7; \
        ppu_e4m3x4_to_f32x4((V)[0], t0, t1, t2, t3); \
        ppu_e4m3x4_to_f32x4((V)[1], t4, t5, t6, t7); \
        a0 = __fmaf_rn((WS), t0, a0); a1 = __fmaf_rn((WS), t1, a1); \
        a2 = __fmaf_rn((WS), t2, a2); a3 = __fmaf_rn((WS), t3, a3); \
        a4 = __fmaf_rn((WS), t4, a4); a5 = __fmaf_rn((WS), t5, a5); \
        a6 = __fmaf_rn((WS), t6, a6); a7 = __fmaf_rn((WS), t7, a7); \
    }
    if (all_ok) {
        _PPU_ACC_FP8_FAST(s0, v0);
        _PPU_ACC_FP8_FAST(s1, v1);
        _PPU_ACC_FP8_FAST(s2, v2);
        _PPU_ACC_FP8_FAST(s3, v3);
        _PPU_ACC_FP8_FAST(s4, v4);
        _PPU_ACC_FP8_FAST(s5, v5);
    } else {
        if (s0 != 0.0f) _PPU_ACC_FP8_FAST(s0, v0);
        if (s1 != 0.0f) _PPU_ACC_FP8_FAST(s1, v1);
        if (s2 != 0.0f) _PPU_ACC_FP8_FAST(s2, v2);
        if (s3 != 0.0f) _PPU_ACC_FP8_FAST(s3, v3);
        if (s4 != 0.0f) _PPU_ACC_FP8_FAST(s4, v4);
        if (s5 != 0.0f) _PPU_ACC_FP8_FAST(s5, v5);
    }
    #undef _PPU_ACC_FP8_FAST

    *reinterpret_cast<uint4*>(out_u32_ptr) = make_uint4(
        ppu_pack_bf16x2(a0, a1), ppu_pack_bf16x2(a2, a3),
        ppu_pack_bf16x2(a4, a5), ppu_pack_bf16x2(a6, a7)
    );
}

static __device__ __forceinline__ void ppu_combine_8bf16_6x_cs(
    uint64_t sym_out_base, int tok, int col_u32,
    const float* rw_ptr, const unsigned* sh_u32_ptr, int add_shared, unsigned* out_u32_ptr
) {
    float rw0 = __ldg(rw_ptr + 0), rw1 = __ldg(rw_ptr + 1), rw2 = __ldg(rw_ptr + 2);
    float rw3 = __ldg(rw_ptr + 3), rw4 = __ldg(rw_ptr + 4), rw5 = __ldg(rw_ptr + 5);
    uint64_t base_t = sym_out_base + ((uint64_t)(tok * 6) * 2560ULL + (uint64_t)col_u32) * 4ULL;
    const uint64_t stride_b = 2560ULL * 4ULL;
    unsigned v0[4], v1[4], v2[4], v3[4], v4[4], v5[4];
    int all_ok = (rw0 != 0.0f) & (rw1 != 0.0f) & (rw2 != 0.0f) & (rw3 != 0.0f) & (rw4 != 0.0f) & (rw5 != 0.0f);
    if (all_ok) {
        ppu_ld_cs_v4_u64(base_t + 0ULL * stride_b, v0);
        ppu_ld_cs_v4_u64(base_t + 1ULL * stride_b, v1);
        ppu_ld_cs_v4_u64(base_t + 2ULL * stride_b, v2);
        ppu_ld_cs_v4_u64(base_t + 3ULL * stride_b, v3);
        ppu_ld_cs_v4_u64(base_t + 4ULL * stride_b, v4);
        ppu_ld_cs_v4_u64(base_t + 5ULL * stride_b, v5);
    } else {
        v0[0]=v0[1]=v0[2]=v0[3]=0u; v1[0]=v1[1]=v1[2]=v1[3]=0u; v2[0]=v2[1]=v2[2]=v2[3]=0u;
        v3[0]=v3[1]=v3[2]=v3[3]=0u; v4[0]=v4[1]=v4[2]=v4[3]=0u; v5[0]=v5[1]=v5[2]=v5[3]=0u;
        if (rw0 != 0.0f) ppu_ld_cs_v4_u64(base_t + 0ULL * stride_b, v0);
        if (rw1 != 0.0f) ppu_ld_cs_v4_u64(base_t + 1ULL * stride_b, v1);
        if (rw2 != 0.0f) ppu_ld_cs_v4_u64(base_t + 2ULL * stride_b, v2);
        if (rw3 != 0.0f) ppu_ld_cs_v4_u64(base_t + 3ULL * stride_b, v3);
        if (rw4 != 0.0f) ppu_ld_cs_v4_u64(base_t + 4ULL * stride_b, v4);
        if (rw5 != 0.0f) ppu_ld_cs_v4_u64(base_t + 5ULL * stride_b, v5);
    }
    uint4 sv = make_uint4(0u, 0u, 0u, 0u);
    if (add_shared) sv = __ldg(reinterpret_cast<const uint4*>(sh_u32_ptr));

    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;
    if (add_shared) {
        a0 = ppu_bf16_lo_to_f32(sv.x); a1 = ppu_bf16_hi_to_f32(sv.x);
        a2 = ppu_bf16_lo_to_f32(sv.y); a3 = ppu_bf16_hi_to_f32(sv.y);
        a4 = ppu_bf16_lo_to_f32(sv.z); a5 = ppu_bf16_hi_to_f32(sv.z);
        a6 = ppu_bf16_lo_to_f32(sv.w); a7 = ppu_bf16_hi_to_f32(sv.w);
    }
    #define _PPU_ACC_FAST(W, V) \
        a0 = __fmaf_rn((W), ppu_bf16_lo_to_f32((V)[0]), a0); a1 = __fmaf_rn((W), ppu_bf16_hi_to_f32((V)[0]), a1); \
        a2 = __fmaf_rn((W), ppu_bf16_lo_to_f32((V)[1]), a2); a3 = __fmaf_rn((W), ppu_bf16_hi_to_f32((V)[1]), a3); \
        a4 = __fmaf_rn((W), ppu_bf16_lo_to_f32((V)[2]), a4); a5 = __fmaf_rn((W), ppu_bf16_hi_to_f32((V)[2]), a5); \
        a6 = __fmaf_rn((W), ppu_bf16_lo_to_f32((V)[3]), a6); a7 = __fmaf_rn((W), ppu_bf16_hi_to_f32((V)[3]), a7);
    if (all_ok) {
        _PPU_ACC_FAST(rw0, v0);
        _PPU_ACC_FAST(rw1, v1);
        _PPU_ACC_FAST(rw2, v2);
        _PPU_ACC_FAST(rw3, v3);
        _PPU_ACC_FAST(rw4, v4);
        _PPU_ACC_FAST(rw5, v5);
    } else {
        if (rw0 != 0.0f) { _PPU_ACC_FAST(rw0, v0); }
        if (rw1 != 0.0f) { _PPU_ACC_FAST(rw1, v1); }
        if (rw2 != 0.0f) { _PPU_ACC_FAST(rw2, v2); }
        if (rw3 != 0.0f) { _PPU_ACC_FAST(rw3, v3); }
        if (rw4 != 0.0f) { _PPU_ACC_FAST(rw4, v4); }
        if (rw5 != 0.0f) { _PPU_ACC_FAST(rw5, v5); }
    }
    #undef _PPU_ACC_FAST

    *reinterpret_cast<uint4*>(out_u32_ptr) = make_uint4(
        ppu_pack_bf16x2(a0, a1), ppu_pack_bf16x2(a2, a3),
        ppu_pack_bf16x2(a4, a5), ppu_pack_bf16x2(a6, a7)
    );
}

static __device__ __forceinline__ void ppu_combine_8bf16_4x_cs(
    uint64_t sym_out_base, int tok, int col_u32,
    const float* rw_ptr, const unsigned* sh_u32_ptr, int add_shared, unsigned* out_u32_ptr
) {
    float rw0 = __ldg(rw_ptr + 0), rw1 = __ldg(rw_ptr + 1);
    float rw2 = __ldg(rw_ptr + 2), rw3 = __ldg(rw_ptr + 3);
    uint64_t base_t = sym_out_base + ((uint64_t)(tok * 4) * 2560ULL + (uint64_t)col_u32) * 4ULL;
    const uint64_t stride_b = 2560ULL * 4ULL;
    unsigned v0[4], v1[4], v2[4], v3[4];
    int all_ok = (rw0 != 0.0f) & (rw1 != 0.0f) & (rw2 != 0.0f) & (rw3 != 0.0f);
    if (all_ok) {
        ppu_ld_cs_v4_u64(base_t + 0ULL * stride_b, v0);
        ppu_ld_cs_v4_u64(base_t + 1ULL * stride_b, v1);
        ppu_ld_cs_v4_u64(base_t + 2ULL * stride_b, v2);
        ppu_ld_cs_v4_u64(base_t + 3ULL * stride_b, v3);
    } else {
        v0[0]=v0[1]=v0[2]=v0[3]=0u; v1[0]=v1[1]=v1[2]=v1[3]=0u;
        v2[0]=v2[1]=v2[2]=v2[3]=0u; v3[0]=v3[1]=v3[2]=v3[3]=0u;
        if (rw0 != 0.0f) ppu_ld_cs_v4_u64(base_t + 0ULL * stride_b, v0);
        if (rw1 != 0.0f) ppu_ld_cs_v4_u64(base_t + 1ULL * stride_b, v1);
        if (rw2 != 0.0f) ppu_ld_cs_v4_u64(base_t + 2ULL * stride_b, v2);
        if (rw3 != 0.0f) ppu_ld_cs_v4_u64(base_t + 3ULL * stride_b, v3);
    }
    uint4 sv = make_uint4(0u, 0u, 0u, 0u);
    if (add_shared) sv = __ldg(reinterpret_cast<const uint4*>(sh_u32_ptr));

    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;
    if (add_shared) {
        a0 = ppu_bf16_lo_to_f32(sv.x); a1 = ppu_bf16_hi_to_f32(sv.x);
        a2 = ppu_bf16_lo_to_f32(sv.y); a3 = ppu_bf16_hi_to_f32(sv.y);
        a4 = ppu_bf16_lo_to_f32(sv.z); a5 = ppu_bf16_hi_to_f32(sv.z);
        a6 = ppu_bf16_lo_to_f32(sv.w); a7 = ppu_bf16_hi_to_f32(sv.w);
    }
    #define _PPU_ACC_FAST4(W, V) \
        a0 = __fmaf_rn((W), ppu_bf16_lo_to_f32((V)[0]), a0); a1 = __fmaf_rn((W), ppu_bf16_hi_to_f32((V)[0]), a1); \
        a2 = __fmaf_rn((W), ppu_bf16_lo_to_f32((V)[1]), a2); a3 = __fmaf_rn((W), ppu_bf16_hi_to_f32((V)[1]), a3); \
        a4 = __fmaf_rn((W), ppu_bf16_lo_to_f32((V)[2]), a4); a5 = __fmaf_rn((W), ppu_bf16_hi_to_f32((V)[2]), a5); \
        a6 = __fmaf_rn((W), ppu_bf16_lo_to_f32((V)[3]), a6); a7 = __fmaf_rn((W), ppu_bf16_hi_to_f32((V)[3]), a7);
    if (all_ok) {
        _PPU_ACC_FAST4(rw0, v0);
        _PPU_ACC_FAST4(rw1, v1);
        _PPU_ACC_FAST4(rw2, v2);
        _PPU_ACC_FAST4(rw3, v3);
    } else {
        if (rw0 != 0.0f) { _PPU_ACC_FAST4(rw0, v0); }
        if (rw1 != 0.0f) { _PPU_ACC_FAST4(rw1, v1); }
        if (rw2 != 0.0f) { _PPU_ACC_FAST4(rw2, v2); }
        if (rw3 != 0.0f) { _PPU_ACC_FAST4(rw3, v3); }
    }
    #undef _PPU_ACC_FAST4

    *reinterpret_cast<uint4*>(out_u32_ptr) = make_uint4(
        ppu_pack_bf16x2(a0, a1), ppu_pack_bf16x2(a2, a3),
        ppu_pack_bf16x2(a4, a5), ppu_pack_bf16x2(a6, a7)
    );
}

static __device__ __forceinline__ void ppu_combine_8bf16_3x_cs(
    uint64_t sym_out_base, int tok, int col_u32,
    const float* rw_ptr, const unsigned* sh_u32_ptr, int add_shared, unsigned* out_u32_ptr
) {
    float rw0 = __ldg(rw_ptr + 0), rw1 = __ldg(rw_ptr + 1), rw2 = __ldg(rw_ptr + 2);
    uint64_t base_t = sym_out_base + ((uint64_t)(tok * 3) * 2560ULL + (uint64_t)col_u32) * 4ULL;
    const uint64_t stride_b = 2560ULL * 4ULL;
    unsigned v0[4], v1[4], v2[4];
    int all_ok = (rw0 != 0.0f) & (rw1 != 0.0f) & (rw2 != 0.0f);
    if (all_ok) {
        ppu_ld_cs_v4_u64(base_t + 0ULL * stride_b, v0);
        ppu_ld_cs_v4_u64(base_t + 1ULL * stride_b, v1);
        ppu_ld_cs_v4_u64(base_t + 2ULL * stride_b, v2);
    } else {
        v0[0]=v0[1]=v0[2]=v0[3]=0u; v1[0]=v1[1]=v1[2]=v1[3]=0u; v2[0]=v2[1]=v2[2]=v2[3]=0u;
        if (rw0 != 0.0f) ppu_ld_cs_v4_u64(base_t + 0ULL * stride_b, v0);
        if (rw1 != 0.0f) ppu_ld_cs_v4_u64(base_t + 1ULL * stride_b, v1);
        if (rw2 != 0.0f) ppu_ld_cs_v4_u64(base_t + 2ULL * stride_b, v2);
    }
    uint4 sv = make_uint4(0u, 0u, 0u, 0u);
    if (add_shared) sv = __ldg(reinterpret_cast<const uint4*>(sh_u32_ptr));

    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;
    if (add_shared) {
        a0 = ppu_bf16_lo_to_f32(sv.x); a1 = ppu_bf16_hi_to_f32(sv.x);
        a2 = ppu_bf16_lo_to_f32(sv.y); a3 = ppu_bf16_hi_to_f32(sv.y);
        a4 = ppu_bf16_lo_to_f32(sv.z); a5 = ppu_bf16_hi_to_f32(sv.z);
        a6 = ppu_bf16_lo_to_f32(sv.w); a7 = ppu_bf16_hi_to_f32(sv.w);
    }
    #define _PPU_ACC_FAST3(W, V) \
        a0 = __fmaf_rn((W), ppu_bf16_lo_to_f32((V)[0]), a0); a1 = __fmaf_rn((W), ppu_bf16_hi_to_f32((V)[0]), a1); \
        a2 = __fmaf_rn((W), ppu_bf16_lo_to_f32((V)[1]), a2); a3 = __fmaf_rn((W), ppu_bf16_hi_to_f32((V)[1]), a3); \
        a4 = __fmaf_rn((W), ppu_bf16_lo_to_f32((V)[2]), a4); a5 = __fmaf_rn((W), ppu_bf16_hi_to_f32((V)[2]), a5); \
        a6 = __fmaf_rn((W), ppu_bf16_lo_to_f32((V)[3]), a6); a7 = __fmaf_rn((W), ppu_bf16_hi_to_f32((V)[3]), a7);
    if (all_ok) {
        _PPU_ACC_FAST3(rw0, v0);
        _PPU_ACC_FAST3(rw1, v1);
        _PPU_ACC_FAST3(rw2, v2);
    } else {
        if (rw0 != 0.0f) { _PPU_ACC_FAST3(rw0, v0); }
        if (rw1 != 0.0f) { _PPU_ACC_FAST3(rw1, v1); }
        if (rw2 != 0.0f) { _PPU_ACC_FAST3(rw2, v2); }
    }
    #undef _PPU_ACC_FAST3

    *reinterpret_cast<uint4*>(out_u32_ptr) = make_uint4(
        ppu_pack_bf16x2(a0, a1), ppu_pack_bf16x2(a2, a3),
        ppu_pack_bf16x2(a4, a5), ppu_pack_bf16x2(a6, a7)
    );
}

static __device__ __forceinline__ void ppu_combine_8fp8_blk128_kx_cs(
    uint64_t sym_out_q_base, uint64_t sym_out_s_base,
    int tok, int col_e8,
    const float* rw_ptr, const unsigned* sh_u32_ptr, int add_shared, unsigned* out_u32_ptr, int topk
) {
    float rws[6];
    #pragma unroll
    for (int k = 0; k < 6; ++k) {
        rws[k] = (k < topk) ? __ldg(rw_ptr + k) : 0.0f;
    }
    int blk = col_e8 >> 4;
    uint64_t base_q = sym_out_q_base + ((uint64_t)(tok * topk) * 5120ULL + (uint64_t)(col_e8 * 8));
    uint64_t base_s = sym_out_s_base + ((uint64_t)(tok * topk) * 40ULL + (uint64_t)blk) * 4ULL;
    const uint64_t q_stride = 5120ULL;
    const uint64_t s_stride = 40ULL * 4ULL;

    unsigned v[6][2];
    float sc[6];
    #pragma unroll
    for (int k = 0; k < 6; ++k) {
        v[k][0] = v[k][1] = 0u;
        sc[k] = 0.0f;
        if (k < topk && rws[k] != 0.0f) {
            ppu_ld_cs_v2_u64(base_q + (uint64_t)k * q_stride, v[k]);
            sc[k] = rws[k] * ppu_ld_cs_f32_u64(base_s + (uint64_t)k * s_stride);
        }
    }
    uint4 sv = make_uint4(0u, 0u, 0u, 0u);
    if (add_shared) sv = __ldg(reinterpret_cast<const uint4*>(sh_u32_ptr));

    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;
    if (add_shared) {
        a0 = ppu_bf16_lo_to_f32(sv.x); a1 = ppu_bf16_hi_to_f32(sv.x);
        a2 = ppu_bf16_lo_to_f32(sv.y); a3 = ppu_bf16_hi_to_f32(sv.y);
        a4 = ppu_bf16_lo_to_f32(sv.z); a5 = ppu_bf16_hi_to_f32(sv.z);
        a6 = ppu_bf16_lo_to_f32(sv.w); a7 = ppu_bf16_hi_to_f32(sv.w);
    }
    #pragma unroll
    for (int k = 0; k < 6; ++k) {
        if (k < topk && sc[k] != 0.0f) {
            float t0, t1, t2, t3, t4, t5, t6, t7;
            ppu_e4m3x4_to_f32x4(v[k][0], t0, t1, t2, t3);
            ppu_e4m3x4_to_f32x4(v[k][1], t4, t5, t6, t7);
            float ws = sc[k];
            a0 = __fmaf_rn(ws, t0, a0); a1 = __fmaf_rn(ws, t1, a1);
            a2 = __fmaf_rn(ws, t2, a2); a3 = __fmaf_rn(ws, t3, a3);
            a4 = __fmaf_rn(ws, t4, a4); a5 = __fmaf_rn(ws, t5, a5);
            a6 = __fmaf_rn(ws, t6, a6); a7 = __fmaf_rn(ws, t7, a7);
        }
    }
    *reinterpret_cast<uint4*>(out_u32_ptr) = make_uint4(
        ppu_pack_bf16x2(a0, a1), ppu_pack_bf16x2(a2, a3),
        ppu_pack_bf16x2(a4, a5), ppu_pack_bf16x2(a6, a7)
    );
}

static __device__ __forceinline__ void ppu_combine_8bf16_kx_cs(
    uint64_t sym_out_base, int tok, int col_u32,
    const float* rw_ptr, const unsigned* sh_u32_ptr, int add_shared, unsigned* out_u32_ptr, int topk
) {
    float rws[6];
    #pragma unroll
    for (int k = 0; k < 6; ++k) {
        rws[k] = (k < topk) ? __ldg(rw_ptr + k) : 0.0f;
    }
    uint64_t base_t = sym_out_base + ((uint64_t)(tok * topk) * 2560ULL + (uint64_t)col_u32) * 4ULL;
    const uint64_t stride_b = 2560ULL * 4ULL;
    unsigned v[6][4];
    #pragma unroll
    for (int k = 0; k < 6; ++k) {
        v[k][0] = v[k][1] = v[k][2] = v[k][3] = 0u;
        if (k < topk && rws[k] != 0.0f) {
            ppu_ld_cs_v4_u64(base_t + (uint64_t)k * stride_b, v[k]);
        }
    }
    uint4 sv = make_uint4(0u, 0u, 0u, 0u);
    if (add_shared) sv = __ldg(reinterpret_cast<const uint4*>(sh_u32_ptr));

    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;
    if (add_shared) {
        a0 = ppu_bf16_lo_to_f32(sv.x); a1 = ppu_bf16_hi_to_f32(sv.x);
        a2 = ppu_bf16_lo_to_f32(sv.y); a3 = ppu_bf16_hi_to_f32(sv.y);
        a4 = ppu_bf16_lo_to_f32(sv.z); a5 = ppu_bf16_hi_to_f32(sv.z);
        a6 = ppu_bf16_lo_to_f32(sv.w); a7 = ppu_bf16_hi_to_f32(sv.w);
    }
    #pragma unroll
    for (int k = 0; k < 6; ++k) {
        if (k < topk && rws[k] != 0.0f) {
            float wk = rws[k];
            a0 = __fmaf_rn(wk, ppu_bf16_lo_to_f32(v[k][0]), a0); a1 = __fmaf_rn(wk, ppu_bf16_hi_to_f32(v[k][0]), a1);
            a2 = __fmaf_rn(wk, ppu_bf16_lo_to_f32(v[k][1]), a2); a3 = __fmaf_rn(wk, ppu_bf16_hi_to_f32(v[k][1]), a3);
            a4 = __fmaf_rn(wk, ppu_bf16_lo_to_f32(v[k][2]), a4); a5 = __fmaf_rn(wk, ppu_bf16_hi_to_f32(v[k][2]), a5);
            a6 = __fmaf_rn(wk, ppu_bf16_lo_to_f32(v[k][3]), a6); a7 = __fmaf_rn(wk, ppu_bf16_hi_to_f32(v[k][3]), a7);
        }
    }
    *reinterpret_cast<uint4*>(out_u32_ptr) = make_uint4(
        ppu_pack_bf16x2(a0, a1), ppu_pack_bf16x2(a2, a3),
        ppu_pack_bf16x2(a4, a5), ppu_pack_bf16x2(a6, a7)
    );
}
"""
