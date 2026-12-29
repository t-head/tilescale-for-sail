#pragma once
#include <hggc/atomic>
#include <hggc_runtime.h>

#include <hggc_bf16.h>
#include <stdint.h>

#include "../include/api_builtin.h"
#include "../include/ppu_cg_helpers.h"
#include "../include/ppu_mxfp4_helpers.h"

using BF = __ppu_bfloat16;
using U32 = uint32_t;
constexpr int H = TS_HIDDEN, I = TS_INTERMEDIATE, E = TS_LOCAL, R = TS_RANKS,
              TOP = TS_TOP;
constexpr int PACKED = H / 8, META = PACKED + H / 128, STRIDE = META + 2 * TOP;
static_assert(H % 128 == 0 && I % 64 == 0 && TOP <= 32 && E <= 256);
#if TS_DMA_CAPACITY
static_assert(R == 8 && H >= 3072 && H % 1024 == 0 && I >= 768 && I % 256 == 0);
static_assert(E >= 32 && E <= 64 && E % 4 == 0 && TOP % 2 == 0 && TOP <= 12);
#elif !TS_STAGED
static_assert(H == 5120 && I == 2304 && E == 52 && R == 8 && TOP == 6 &&
              TS_CLAMP == 10.f);
#endif
