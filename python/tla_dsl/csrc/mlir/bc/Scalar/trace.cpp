/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdint>
#include "kernel_operator.h"

#if (defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510) || (defined(CATLASS_ARCH) && CATLASS_ARCH == 3510)
extern "C" {

// HIVM adds the core suffix for MIX modules in some compiler versions.
// Export both spellings for each pipe supported by the issuing core.
#if defined(__DAV_VEC__)
#define TLA_TRACE_SUFFIX ".vector"
#else
#define TLA_TRACE_SUFFIX ".cube"
#endif

#define TLA_TRACE_HELPER(name, pipe)                                                                     \
    __aicore__ __attribute__((always_inline)) void _mlir_ciface_tla_trace_##name(int32_t regionId)       \
    {                                                                                                    \
        bisheng::cce::mark_stamp<pipe>(static_cast<uint16_t>(regionId));                                 \
    }                                                                                                    \
    __aicore__ void trace_mix_##name(int32_t) __asm__("_mlir_ciface_tla_trace_" #name TLA_TRACE_SUFFIX); \
    __aicore__ __attribute__((always_inline)) void trace_mix_##name(int32_t regionId)                    \
    {                                                                                                    \
        bisheng::cce::mark_stamp<pipe>(static_cast<uint16_t>(regionId));                                 \
    }

TLA_TRACE_HELPER(scalar, PIPE_S)
TLA_TRACE_HELPER(mte2, PIPE_MTE2)
#if defined(__DAV_VEC__)
TLA_TRACE_HELPER(vector, PIPE_V)
TLA_TRACE_HELPER(mte3, PIPE_MTE3)
#else
TLA_TRACE_HELPER(cube, PIPE_M)
TLA_TRACE_HELPER(mte1, PIPE_MTE1)
TLA_TRACE_HELPER(fix, PIPE_FIX)
#endif

#undef TLA_TRACE_HELPER
#undef TLA_TRACE_SUFFIX

} // extern "C"
#endif
