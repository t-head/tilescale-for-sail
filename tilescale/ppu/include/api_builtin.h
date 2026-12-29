#ifndef TS_PPU_API_BUILTIN_H
#define TS_PPU_API_BUILTIN_H

// PPU SDK 2.3 is the boundary for the <sail/...> header/namespace migration,
// root CUDA-conflicting header renames (hggc_*), BF16 conversion builtin
// renames (__hg_*), and mbarrier/pipeline builtin renames (__hggc_*).
//
// Check __NVCC__ without __HGGCCC__ first so CUDA wrapper builds keep standard
// CUDA spellings, then use __HGGCCC_VER_MAJOR__ / __HGGCCC_VER_MINOR__ >= 2.3
// as the primary guard, with __has_include(<sail/cooperative_groups.h>) as
// fallback for host compilers where __HGGCCC_VER_* are undefined.
#ifndef TS_PPU_USE_LEGACY_SDK_API
#if defined(__NVCC__) && !defined(__HGGCCC__)
#define TS_PPU_USE_LEGACY_SDK_API 1
#elif defined(__HGGCCC_VER_MAJOR__) && defined(__HGGCCC_VER_MINOR__)
#if (__HGGCCC_VER_MAJOR__ > 2 ||                                               \
     (__HGGCCC_VER_MAJOR__ == 2 && __HGGCCC_VER_MINOR__ >= 3))
#define TS_PPU_USE_LEGACY_SDK_API 0
#else
#define TS_PPU_USE_LEGACY_SDK_API 1
#endif
#elif defined(__has_include)
#if __has_include(<sail/cooperative_groups.h>)
#define TS_PPU_USE_LEGACY_SDK_API 0
#else
#define TS_PPU_USE_LEGACY_SDK_API 1
#endif
#else
#define TS_PPU_USE_LEGACY_SDK_API 1
#endif
#endif

// Root CUDA-conflicting header paths.
#if !TS_PPU_USE_LEGACY_SDK_API
#define TS_PPU_DRIVER_TYPES_HEADER <hggc_driver_types.h>
#define TS_PPU_HOST_DEFINES_HEADER <hggc_host_defines.h>
#define TS_PPU_VECTOR_TYPES_HEADER <hggc_vector_types.h>
#define TS_PPU_VECTOR_FUNCTIONS_HEADER <hggc_vector_functions.h>
#else
#define TS_PPU_DRIVER_TYPES_HEADER <driver_types.h>
#define TS_PPU_HOST_DEFINES_HEADER <host_defines.h>
#define TS_PPU_VECTOR_TYPES_HEADER <vector_types.h>
#define TS_PPU_VECTOR_FUNCTIONS_HEADER <vector_functions.h>
#endif

// BF16 conversion, mbarrier, and pipeline builtins.
#if !TS_PPU_USE_LEGACY_SDK_API
#define TS_PPU_BF162FLOAT(...) __hg_bfloat162float(__VA_ARGS__)
#define TS_PPU_BF1622FLOAT2(...) __hg_bfloat1622float2(__VA_ARGS__)
#define TS_PPU_BF162BF162(...) __hg_bfloat162bfloat162(__VA_ARGS__)
#define TS_PPU_BF16_AS_SHORT(...) __hg_bfloat16_as_short(__VA_ARGS__)
#define TS_PPU_BF16_AS_USHORT(...) __hg_bfloat16_as_ushort(__VA_ARGS__)
#define TS_PPU_SHORT_AS_BF16(...) __hg_short_as_bfloat16(__VA_ARGS__)
#define TS_PPU_USHORT_AS_BF16(...) __hg_ushort_as_bfloat16(__VA_ARGS__)
#define TS_PPU_DOUBLE2BF16(...) __hg_double2bfloat16(__VA_ARGS__)
#define TS_PPU_FLOAT2BF16(...) __hg_float2bfloat16(__VA_ARGS__)
#define TS_PPU_FLOAT2BF16_RN(...) __hg_float2bfloat16_rn(__VA_ARGS__)
#define TS_PPU_FLOAT2BF16_RD(...) __hg_float2bfloat16_rd(__VA_ARGS__)
#define TS_PPU_FLOAT2BF16_RU(...) __hg_float2bfloat16_ru(__VA_ARGS__)
#define TS_PPU_FLOAT2BF16_RZ(...) __hg_float2bfloat16_rz(__VA_ARGS__)
#define TS_PPU_FLOAT2BF162_RN(...) __hg_float2bfloat162_rn(__VA_ARGS__)
#define TS_PPU_FLOAT22BF162_RN(...) __hg_float22bfloat162_rn(__VA_ARGS__)
#define TS_PPU_FLOATS2BF162_RN(...) __hg_floats2bfloat162_rn(__VA_ARGS__)
#define TS_PPU_LL2BF16_RN(...) __hg_ll2bfloat16_rn(__VA_ARGS__)
#define TS_PPU_ULL2BF16_RN(...) __hg_ull2bfloat16_rn(__VA_ARGS__)
#define TS_PPU_HALVES2BF162(...) __hg_halves2bfloat162(__VA_ARGS__)
#define TS_PPU_LOW2BF16(...) __hg_low2bfloat16(__VA_ARGS__)
#define TS_PPU_HIGH2BF16(...) __hg_high2bfloat16(__VA_ARGS__)
#define TS_PPU_LOW2BF162(...) __hg_low2bfloat162(__VA_ARGS__)
#define TS_PPU_HIGH2BF162(...) __hg_high2bfloat162(__VA_ARGS__)
#define TS_PPU_LOWS2BF162(...) __hg_lows2bfloat162(__VA_ARGS__)
#define TS_PPU_HIGHS2BF162(...) __hg_highs2bfloat162(__VA_ARGS__)
#define TS_PPU_MAKE_BF162(...) __hg_make_bfloat162(__VA_ARGS__)

#define TS_PPU_MBARRIER_INIT(...) __hggc_mbarrier_init(__VA_ARGS__)
#define TS_PPU_MBARRIER_INVAL(...) __hggc_mbarrier_inval(__VA_ARGS__)
#define TS_PPU_MBARRIER_ARRIVE(...) __hggc_mbarrier_arrive(__VA_ARGS__)
#define TS_PPU_MBARRIER_ARRIVE_AND_DROP(...)                                   \
  __hggc_mbarrier_arrive_and_drop(__VA_ARGS__)
#define TS_PPU_MBARRIER_TEST_WAIT(...) __hggc_mbarrier_test_wait(__VA_ARGS__)
#define TS_PPU_MBARRIER_TEST_WAIT_PARITY(...)                                  \
  __hggc_mbarrier_test_wait_parity(__VA_ARGS__)
#define TS_PPU_MBARRIER_TRY_WAIT(...) __hggc_mbarrier_try_wait(__VA_ARGS__)
#define TS_PPU_MBARRIER_TRY_WAIT_PARITY(...)                                   \
  __hggc_mbarrier_try_wait_parity(__VA_ARGS__)
#define TS_PPU_MBARRIER_MAXIMUM_COUNT(...)                                     \
  __hggc_mbarrier_maximum_count(__VA_ARGS__)
#define TS_PPU_MBARRIER_TOKEN_PENDING_COUNT(...)                               \
  __hggc_mbarrier_token_pending_count(__VA_ARGS__)

#define TS_PPU_PIPELINE_ARRIVE_ON(...) __hggc_pipeline_arrive_on(__VA_ARGS__)
#define TS_PPU_PIPELINE_COMMIT(...) __hggc_pipeline_commit(__VA_ARGS__)
#define TS_PPU_PIPELINE_MEMCPY_ASYNC(...)                                      \
  __hggc_pipeline_memcpy_async(__VA_ARGS__)
#define TS_PPU_PIPELINE_WAIT_PRIOR(...) __hggc_pipeline_wait_prior(__VA_ARGS__)
#else
#define TS_PPU_BF162FLOAT(...) __bfloat162float(__VA_ARGS__)
#define TS_PPU_BF1622FLOAT2(...) __bfloat1622float2(__VA_ARGS__)
#define TS_PPU_BF162BF162(...) __bfloat162bfloat162(__VA_ARGS__)
#define TS_PPU_BF16_AS_SHORT(...) __bfloat16_as_short(__VA_ARGS__)
#define TS_PPU_BF16_AS_USHORT(...) __bfloat16_as_ushort(__VA_ARGS__)
#define TS_PPU_SHORT_AS_BF16(...) __short_as_bfloat16(__VA_ARGS__)
#define TS_PPU_USHORT_AS_BF16(...) __ushort_as_bfloat16(__VA_ARGS__)
#define TS_PPU_DOUBLE2BF16(...) __double2bfloat16(__VA_ARGS__)
#define TS_PPU_FLOAT2BF16(...) __float2bfloat16(__VA_ARGS__)
#define TS_PPU_FLOAT2BF16_RN(...) __float2bfloat16_rn(__VA_ARGS__)
#define TS_PPU_FLOAT2BF16_RD(...) __float2bfloat16_rd(__VA_ARGS__)
#define TS_PPU_FLOAT2BF16_RU(...) __float2bfloat16_ru(__VA_ARGS__)
#define TS_PPU_FLOAT2BF16_RZ(...) __float2bfloat16_rz(__VA_ARGS__)
#define TS_PPU_FLOAT2BF162_RN(...) __float2bfloat162_rn(__VA_ARGS__)
#define TS_PPU_FLOAT22BF162_RN(...) __float22bfloat162_rn(__VA_ARGS__)
#define TS_PPU_FLOATS2BF162_RN(...) __floats2bfloat162_rn(__VA_ARGS__)
#define TS_PPU_LL2BF16_RN(...) __ll2bfloat16_rn(__VA_ARGS__)
#define TS_PPU_ULL2BF16_RN(...) __ull2bfloat16_rn(__VA_ARGS__)
#define TS_PPU_HALVES2BF162(...) __halves2bfloat162(__VA_ARGS__)
#define TS_PPU_LOW2BF16(...) __low2bfloat16(__VA_ARGS__)
#define TS_PPU_HIGH2BF16(...) __high2bfloat16(__VA_ARGS__)
#define TS_PPU_LOW2BF162(...) __low2bfloat162(__VA_ARGS__)
#define TS_PPU_HIGH2BF162(...) __high2bfloat162(__VA_ARGS__)
#define TS_PPU_LOWS2BF162(...) __lows2bfloat162(__VA_ARGS__)
#define TS_PPU_HIGHS2BF162(...) __highs2bfloat162(__VA_ARGS__)
#define TS_PPU_MAKE_BF162(...) make_bfloat162(__VA_ARGS__)

#define TS_PPU_MBARRIER_INIT(...) __mbarrier_init(__VA_ARGS__)
#define TS_PPU_MBARRIER_INVAL(...) __mbarrier_inval(__VA_ARGS__)
#define TS_PPU_MBARRIER_ARRIVE(...) __mbarrier_arrive(__VA_ARGS__)
#define TS_PPU_MBARRIER_ARRIVE_AND_DROP(...)                                   \
  __mbarrier_arrive_and_drop(__VA_ARGS__)
#define TS_PPU_MBARRIER_TEST_WAIT(...) __mbarrier_test_wait(__VA_ARGS__)
#define TS_PPU_MBARRIER_TEST_WAIT_PARITY(...)                                  \
  __mbarrier_test_wait_parity(__VA_ARGS__)
#define TS_PPU_MBARRIER_TRY_WAIT(...) __mbarrier_try_wait(__VA_ARGS__)
#define TS_PPU_MBARRIER_TRY_WAIT_PARITY(...)                                   \
  __mbarrier_try_wait_parity(__VA_ARGS__)
#define TS_PPU_MBARRIER_MAXIMUM_COUNT(...) __mbarrier_maximum_count(__VA_ARGS__)
#define TS_PPU_MBARRIER_TOKEN_PENDING_COUNT(...)                               \
  __mbarrier_token_pending_count(__VA_ARGS__)

#define TS_PPU_PIPELINE_ARRIVE_ON(...) __pipeline_arrive_on(__VA_ARGS__)
#define TS_PPU_PIPELINE_COMMIT(...) __pipeline_commit(__VA_ARGS__)
#define TS_PPU_PIPELINE_MEMCPY_ASYNC(...) __pipeline_memcpy_async(__VA_ARGS__)
#define TS_PPU_PIPELINE_WAIT_PRIOR(...) __pipeline_wait_prior(__VA_ARGS__)
#endif

#endif // TS_PPU_API_BUILTIN_H
