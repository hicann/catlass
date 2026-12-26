/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "../dma_common.h"

// tla.loadimg2local: GM image -> L1 with AIPP preprocessing, the GM -> L1 front end of
// the convolution path. On 3510 there is no image engine: the preprocessing runs as the
// scalar loops LoadImageToLocalCalLoop0/1 into a 256 KiB per-block GM scratch, and a copy
// then moves the scratch into L1 in whole 32-byte blocks; a partial last block keeps the
// previous L1 content. The kernel carries a static 9 MiB scratch, so an output above
// 256 KiB per block or a block index of 36 or more is outside the contract.

#define AIPP_WINDOW_PARAMS                                                                          \
    uint32_t srcW, uint32_t cropX, uint32_t cropY, uint32_t cropW, uint32_t cropH, uint32_t padTop, \
        uint32_t padBottom, uint32_t padLeft, uint32_t padRight

#define AIPP_WINDOW_ARGS srcW, cropX, cropY, cropW, cropH, padTop, padBottom, padLeft, padRight

#define AIPP_CONFIG_PARAMS                                                                                          \
    uint32_t format, uint32_t paddingMode, uint32_t paddingValue0, uint32_t paddingValue1, uint32_t paddingValue2,  \
        uint32_t paddingValue3, uint32_t swapRb, uint32_t swapUv, uint32_t swapAx, uint32_t cPaddingMode,           \
        uint32_t cPaddingValue, uint32_t mean0, uint32_t mean1, uint32_t mean2, uint32_t min0, uint32_t min1,       \
        uint32_t min2, uint32_t var0, uint32_t var1, uint32_t var2, uint32_t cscEnable, uint32_t cscR0C0,           \
        uint32_t cscR0C1, uint32_t cscR0C2, uint32_t cscR1C0, uint32_t cscR1C1, uint32_t cscR1C2, uint32_t cscR2C0, \
        uint32_t cscR2C1, uint32_t cscR2C2, uint32_t cscBiasIn0, uint32_t cscBiasIn1, uint32_t cscBiasIn2,          \
        uint32_t cscBiasOut0, uint32_t cscBiasOut1, uint32_t cscBiasOut2, uint32_t singleLine

#define AIPP_CONFIG_ARGS                                                                                            \
    format, paddingMode, paddingValue0, paddingValue1, paddingValue2, paddingValue3, swapRb, swapUv, swapAx,        \
        cPaddingMode, cPaddingValue, mean0, mean1, mean2, min0, min1, min2, var0, var1, var2, cscEnable, cscR0C0,   \
        cscR0C1, cscR0C2, cscR1C0, cscR1C1, cscR1C2, cscR2C0, cscR2C1, cscR2C2, cscBiasIn0, cscBiasIn1, cscBiasIn2, \
        cscBiasOut0, cscBiasOut1, cscBiasOut2, singleLine

namespace {

constexpr uint32_t AIPP_BLOCK_BYTES = 256 * 1024;
constexpr uint32_t AIPP_BLOCK_COUNT = 36;
constexpr uint32_t AIPP_C0_BYTES = 32;

// The per-block scratch of the 3510 emulation.
static __gm__ uint8_t aippScratch[AIPP_BLOCK_COUNT * AIPP_BLOCK_BYTES] __attribute__((aligned(256))) = {0};

// Ascend C takes the fill values in the destination type; the half form is the
// reference cast LoadImageToLocalCal itself uses.
template <typename T>
CATLASS_DEVICE T aippValueFromBits(uint32_t bits)
{
    if constexpr (std::is_same_v<T, half>) {
        uint16_t raw = static_cast<uint16_t>(bits);
        return (half&)raw;
    } else {
        return static_cast<T>(bits);
    }
}

template <typename T, size_t SrcDim, size_t UvDim>
CATLASS_DEVICE void loadImageToLocalAipp(
    memref_t<__gm__ uint8_t, SrcDim>* src, memref_t<__gm__ uint8_t, UvDim>* srcUv, memref_t<__cbuf__ T, 1>* dst,
    int64_t srcOffset, int64_t uvOffset, int64_t dstOffset, AIPP_WINDOW_PARAMS, AIPP_CONFIG_PARAMS)
{
    AscendC::AippParams<T> config{};
    config.paddingParams = {
        paddingMode, aippValueFromBits<T>(paddingValue0), aippValueFromBits<T>(paddingValue1),
        aippValueFromBits<T>(paddingValue2), aippValueFromBits<T>(paddingValue3)};
    config.swapParams = {swapRb != 0, swapUv != 0, swapAx != 0};
    config.singleLineParams = {singleLine != 0};
    config.dtcParams = {static_cast<uint8_t>(mean0),   static_cast<uint8_t>(mean1),
                        static_cast<uint8_t>(mean2),   aippValueFromBits<half>(min0),
                        aippValueFromBits<half>(min1), aippValueFromBits<half>(min2),
                        aippValueFromBits<half>(var0), aippValueFromBits<half>(var1),
                        aippValueFromBits<half>(var2), 0};
    config.cPaddingParams = {cPaddingMode, aippValueFromBits<T>(cPaddingValue)};
    config.cscParams = {
        cscEnable != 0,
        static_cast<int16_t>(cscR0C0),
        static_cast<int16_t>(cscR0C1),
        static_cast<int16_t>(cscR0C2),
        static_cast<int16_t>(cscR1C0),
        static_cast<int16_t>(cscR1C1),
        static_cast<int16_t>(cscR1C2),
        static_cast<int16_t>(cscR2C0),
        static_cast<int16_t>(cscR2C1),
        static_cast<int16_t>(cscR2C2),
        static_cast<uint8_t>(cscBiasIn0),
        static_cast<uint8_t>(cscBiasIn1),
        static_cast<uint8_t>(cscBiasIn2),
        static_cast<uint8_t>(cscBiasOut0),
        static_cast<uint8_t>(cscBiasOut1),
        static_cast<uint8_t>(cscBiasOut2)};

    AscendC::LoadImageToLocalParams loadParams{};
    loadParams.horizSize = static_cast<uint16_t>(cropW);
    loadParams.vertSize = static_cast<uint16_t>(cropH);
    loadParams.horizStartPos = static_cast<uint16_t>(cropX);
    loadParams.vertStartPos = static_cast<uint16_t>(cropY);
    loadParams.srcHorizSize = static_cast<uint16_t>(srcW);
    loadParams.topPadSize = static_cast<uint8_t>(padTop);
    loadParams.botPadSize = static_cast<uint8_t>(padBottom);
    loadParams.leftPadSize = static_cast<uint16_t>(padLeft);
    loadParams.rightPadSize = static_cast<uint16_t>(padRight);

    auto inputFormat = static_cast<AscendC::AippInputFormat>(format);
    auto scratch = reinterpret_cast<__gm__ T*>(aippScratch + AscendC::GetBlockIdx() * AIPP_BLOCK_BYTES);
    uint32_t dstSize = 0;
    AscendC::LoadImageToLocalCalLoop0<T>(
        scratch, basePtr(src) + srcOffset, basePtr(srcUv) + uvOffset, dstSize, inputFormat, config, loadParams);
    AscendC::LoadImageToLocalCalLoop1<T>(scratch, dstSize, inputFormat, config, loadParams);

    dcci(reinterpret_cast<__gm__ uint64_t*>(scratch), cache_line_t::ENTIRE_DATA_CACHE, dcci_dst_t::CACHELINE_OUT);
    // The clean hands the scratch to MTE2: the data barrier holds the copy
    // back until the write-back has reached GM.
    AscendC::DataSyncBarrier<AscendC::MemDsbT::ALL>();

    const uint32_t dstBytes = dstSize * sizeof(T);
    AscendC::DataCopyParams copyParams{};
    copyParams.blockCount = 1;
    copyParams.blockLen = static_cast<uint16_t>(dstBytes / AIPP_C0_BYTES);
    AscendC::CopyGmToCbufAlignV2(
        reinterpret_cast<__cbuf__ T*>(localAddr(dst) + static_cast<uint32_t>(dstOffset * sizeof(T))), scratch,
        copyParams.blockCount, copyParams.blockLen, 0, 0, copyParams.srcStride, copyParams.dstStride, false, 0);
}

} // namespace

extern "C" {
#if ((defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510) || (defined(CATLASS_ARCH) && CATLASS_ARCH == 3510))

// One symbol per destination type and per GM memref rank of the two planes. An absent
// UV plane arrives as the Y plane again, which the callee never reads.
#define REGISTER_AIPP(DType, SrcRank, UvRank)                                                                          \
    [aicore] __attribute__((always_inline)) void _mlir_ciface_loadimg2local_gm_r##SrcRank##_r##UvRank##_to_l1_##DType( \
        memref_t<__gm__ uint8_t, SrcRank>* src, memref_t<__gm__ uint8_t, UvRank>* srcUv,                               \
        memref_t<__cbuf__ DType, 1>* dst, int64_t srcOffset, int64_t uvOffset, int64_t dstOffset, AIPP_WINDOW_PARAMS,  \
        AIPP_CONFIG_PARAMS)                                                                                            \
    {                                                                                                                  \
        loadImageToLocalAipp<DType, SrcRank, UvRank>(                                                                  \
            src, srcUv, dst, srcOffset, uvOffset, dstOffset, AIPP_WINDOW_ARGS, AIPP_CONFIG_ARGS);                      \
    }

#define REGISTER_AIPP_RANKS(DType) \
    REGISTER_AIPP(DType, 1, 1)     \
    REGISTER_AIPP(DType, 1, 2)     \
    REGISTER_AIPP(DType, 2, 1)     \
    REGISTER_AIPP(DType, 2, 2)

REGISTER_AIPP_RANKS(uint8_t)
REGISTER_AIPP_RANKS(int8_t)
REGISTER_AIPP_RANKS(half)

#endif
} // extern "C"
