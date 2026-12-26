// -----------------------------------------------------------------------------------------------------------
// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#include "catlass/catlass.hpp"

#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510

#include "vector_reg_utils.h"

using namespace AscendC::Reg;

// Each operand uses one physical register and the native b64 predicate.
#define TLA_REG_UNARY(name, type, suffix, op)                                                \
    extern "C" __aiv__ __attribute__((always_inline)) VectorReg<type> tla_##name##_##suffix( \
        VectorReg<type> data, ave_preg preg)                                                 \
    {                                                                                        \
        RegTensor<type> src, dst;                                                            \
        src.reg[0] = data;                                                                   \
        auto mask = convertAVEPregToVecBool(preg);                                           \
        op(dst, src, mask);                                                                  \
        return dst.reg[0];                                                                   \
    }

#define TLA_REG_BINARY(name, type, suffix, op)                                               \
    extern "C" __aiv__ __attribute__((always_inline)) VectorReg<type> tla_##name##_##suffix( \
        VectorReg<type> lhs, VectorReg<type> rhs, ave_preg preg)                             \
    {                                                                                        \
        RegTensor<type> x, y, dst;                                                           \
        x.reg[0] = lhs;                                                                      \
        y.reg[0] = rhs;                                                                      \
        auto mask = convertAVEPregToVecBool(preg);                                           \
        op(dst, x, y, mask);                                                                 \
        return dst.reg[0];                                                                   \
    }

#define TLA_REG_SCALAR(name, type, suffix, op)                                               \
    extern "C" __aiv__ __attribute__((always_inline)) VectorReg<type> tla_##name##_##suffix( \
        VectorReg<type> lhs, type rhs, ave_preg preg)                                        \
    {                                                                                        \
        RegTensor<type> x, y, dst;                                                           \
        x.reg[0] = lhs;                                                                      \
        auto mask = convertAVEPregToVecBool(preg);                                           \
        Duplicate(y, rhs, mask);                                                             \
        op(dst, x, y, mask);                                                                 \
        return dst.reg[0];                                                                   \
    }

#define TLA_REG_INT64(type, suffix)                \
    TLA_REG_UNARY(bitwise_not, type, suffix, Not)  \
    TLA_REG_BINARY(bitwise_and, type, suffix, And) \
    TLA_REG_BINARY(bitwise_or, type, suffix, Or)   \
    TLA_REG_BINARY(bitwise_xor, type, suffix, Xor) \
    TLA_REG_BINARY(add, type, suffix, Add)         \
    TLA_REG_BINARY(sub, type, suffix, Sub)         \
    TLA_REG_BINARY(mul, type, suffix, Mul)         \
    TLA_REG_BINARY(div, type, suffix, Div)         \
    TLA_REG_BINARY(min, type, suffix, Min)         \
    TLA_REG_SCALAR(adds, type, suffix, Add)        \
    TLA_REG_SCALAR(subs, type, suffix, Sub)        \
    TLA_REG_SCALAR(muls, type, suffix, Mul)        \
    TLA_REG_SCALAR(divs, type, suffix, Div)        \
    TLA_REG_SCALAR(mins, type, suffix, Min)

TLA_REG_INT64(int64_t, i64)
TLA_REG_INT64(uint64_t, u64)
TLA_REG_UNARY(abs, int64_t, i64, Abs)
TLA_REG_UNARY(neg, int64_t, i64, Neg)
TLA_REG_BINARY(max, uint64_t, u64, Max)
TLA_REG_SCALAR(maxs, uint64_t, u64, Max)

// The CATLASS ABI uses component vectors for both interleaved 1 VL values and
// the real and imaginary registers of a 2 VL value.
template <typename Component>
struct ComplexRegisterPair {
    VectorReg<Component> real;
    VectorReg<Component> imag;
};

template <typename Complex, typename Component, const RegTrait& Trait, auto Op>
__aiv__ __attribute__((always_inline)) void complexBinary(
    RegTensor<Complex, Trait>& result, VectorReg<Component> lhs0, VectorReg<Component> rhs0, ave_preg preg,
    VectorReg<Component> lhs1 = {}, VectorReg<Component> rhs1 = {})
{
    RegTensor<Complex, Trait> lhs, rhs;
    reinterpret_cast<VectorReg<Component>&>(lhs.reg[0]) = lhs0;
    reinterpret_cast<VectorReg<Component>&>(rhs.reg[0]) = rhs0;
    if constexpr (Trait.REG_NUM == 2) {
        reinterpret_cast<VectorReg<Component>&>(lhs.reg[1]) = lhs1;
        reinterpret_cast<VectorReg<Component>&>(rhs.reg[1]) = rhs1;
    }
    auto mask = convertAVEPregToVecBool(preg);
    Op(result, lhs, rhs, mask);
    using Register = RegTensor<Complex, Trait>;
    if constexpr (Op == static_cast<decltype(Op)>(Div<DefaultType, MaskMergeMode::ZEROING, Register>)) {
        // The SDK's complex Div can evaluate its second branch on inactive
        // lanes. Apply the original logical predicate to the returned bits.
        auto active = convertAVEPregToVecBool(preg);
        RegTensor<Component> zero;
        Duplicate(zero, static_cast<Component>(0));
        if constexpr (Trait.REG_NUM == 1) {
            RegTensor<Complex> packedZero;
            reinterpret_cast<VectorReg<Component>&>(packedZero.reg[0]) = zero.reg[0];
            Select(result, result, packedZero, active);
        } else {
            auto& real = reinterpret_cast<RegTensor<Component>&>(result.reg[0]);
            auto& imag = reinterpret_cast<RegTensor<Component>&>(result.reg[1]);
            Select(real, real, zero, active);
            Select(imag, imag, zero, active);
        }
    }
}

template <typename Complex, typename Component, const RegTrait& Trait>
__aiv__ __attribute__((always_inline)) void complexMuls(
    RegTensor<Complex, Trait>& result, VectorReg<Component> src0, Component real, Component imag, ave_preg preg,
    VectorReg<Component> src1 = {})
{
    RegTensor<Complex, Trait> src;
    reinterpret_cast<VectorReg<Component>&>(src.reg[0]) = src0;
    if constexpr (Trait.REG_NUM == 2)
        reinterpret_cast<VectorReg<Component>&>(src.reg[1]) = src1;
    auto mask = convertAVEPregToVecBool(preg);
    Muls(result, src, Complex(real, imag), mask);
}

template <typename Complex, typename Component, const RegTrait& Trait>
__aiv__ __attribute__((always_inline)) VectorReg<Component> complexAbs(
    VectorReg<Component> src0, ave_preg preg, VectorReg<Component> src1 = {})
{
    RegTensor<Complex, Trait> src;
    RegTensor<Component> result;
    reinterpret_cast<VectorReg<Component>&>(src.reg[0]) = src0;
    if constexpr (Trait.REG_NUM == 2)
        reinterpret_cast<VectorReg<Component>&>(src.reg[1]) = src1;
    auto mask = convertAVEPregToVecBool(preg);
    Abs(result, src, mask);
    return result.reg[0];
}

#define TLA_COMPLEX_BINARY_ONE(name, op, dtype, component, suffix)                                                  \
    extern "C" __aiv__ __attribute__((always_inline)) VectorReg<component> tla_complex_##name##_##suffix(           \
        VectorReg<component> lhs, VectorReg<component> rhs, ave_preg mask)                                          \
    {                                                                                                               \
        RegTensor<dtype> result;                                                                                    \
        complexBinary<dtype, component, RegTraitNumOne, op<DefaultType, MaskMergeMode::ZEROING, RegTensor<dtype>>>( \
            result, lhs, rhs, mask);                                                                                \
        return reinterpret_cast<VectorReg<component>&>(result.reg[0]);                                              \
    }

#define TLA_COMPLEX_BINARY(name, op, dtype, component, suffix)                                          \
    TLA_COMPLEX_BINARY_ONE(name, op, dtype, component, suffix)                                          \
    extern "C" __aiv__ __attribute__((always_inline)) void tla_complex_##name##_x2_##suffix(            \
        VectorReg<component> lhsReal, VectorReg<component> lhsImag, VectorReg<component> rhsReal,       \
        VectorReg<component> rhsImag, ave_preg mask, ComplexRegisterPair<component>* out)               \
    {                                                                                                   \
        using Pair = RegTensor<dtype, RegTraitNumTwo>;                                                  \
        Pair result;                                                                                    \
        complexBinary<dtype, component, RegTraitNumTwo, op<DefaultType, MaskMergeMode::ZEROING, Pair>>( \
            result, lhsReal, rhsReal, mask, lhsImag, rhsImag);                                          \
        out->real = reinterpret_cast<VectorReg<component>&>(result.reg[0]);                             \
        out->imag = reinterpret_cast<VectorReg<component>&>(result.reg[1]);                             \
    }

#define TLA_COMPLEX_MULS(dtype, component, suffix)                                                                 \
    extern "C" __aiv__ __attribute__((always_inline)) VectorReg<component> tla_complex_muls_##suffix(              \
        VectorReg<component> src, component real, component imag, ave_preg mask)                                   \
    {                                                                                                              \
        RegTensor<dtype> result;                                                                                   \
        complexMuls<dtype, component, RegTraitNumOne>(result, src, real, imag, mask);                              \
        return reinterpret_cast<VectorReg<component>&>(result.reg[0]);                                             \
    }                                                                                                              \
    extern "C" __aiv__ __attribute__((always_inline)) void tla_complex_muls_x2_##suffix(                           \
        VectorReg<component> srcReal, VectorReg<component> srcImag, component real, component imag, ave_preg mask, \
        ComplexRegisterPair<component>* out)                                                                       \
    {                                                                                                              \
        RegTensor<dtype, RegTraitNumTwo> result;                                                                   \
        complexMuls<dtype, component, RegTraitNumTwo>(result, srcReal, real, imag, mask, srcImag);                 \
        out->real = reinterpret_cast<VectorReg<component>&>(result.reg[0]);                                        \
        out->imag = reinterpret_cast<VectorReg<component>&>(result.reg[1]);                                        \
    }

TLA_COMPLEX_MULS(complex32, half, f16)
TLA_COMPLEX_MULS(complex64, float, f32)

#undef TLA_COMPLEX_MULS

#define TLA_COMPLEX_ARITHMETIC(dtype, component, suffix)                                                \
    TLA_COMPLEX_BINARY_ONE(add, Add, dtype, component, suffix)                                          \
    TLA_COMPLEX_BINARY(sub, Sub, dtype, component, suffix)                                              \
    TLA_COMPLEX_BINARY(mul, Mul, dtype, component, suffix)                                              \
    TLA_COMPLEX_BINARY(div, Div, dtype, component, suffix)                                              \
    extern "C" __aiv__ __attribute__((always_inline)) VectorReg<component> tla_complex_abs_##suffix(    \
        VectorReg<component> src, ave_preg mask)                                                        \
    {                                                                                                   \
        return complexAbs<dtype, component, RegTraitNumOne>(src, mask);                                 \
    }                                                                                                   \
    extern "C" __aiv__ __attribute__((always_inline)) VectorReg<component> tla_complex_abs_x2_##suffix( \
        VectorReg<component> real, VectorReg<component> imag, ave_preg mask)                            \
    {                                                                                                   \
        return complexAbs<dtype, component, RegTraitNumTwo>(real, mask, imag);                          \
    }

TLA_COMPLEX_ARITHMETIC(complex32, half, f16)
TLA_COMPLEX_ARITHMETIC(complex64, float, f32)

#undef TLA_COMPLEX_ARITHMETIC
#undef TLA_COMPLEX_BINARY
#undef TLA_COMPLEX_BINARY_ONE

extern "C" __aiv__ __attribute__((always_inline)) VectorReg<int64_t> tla_abs_zeroing_i64(
    VectorReg<int64_t> data, ave_preg preg)
{
    RegTensor<int64_t> result, zeroed;
    result.reg[0] = tla_abs_i64(data, preg);
    auto mask = convertAVEPregToVecBool(preg);
    MaskReg packed, wordMask, unused;
    MaskPack(packed, mask);
    pintlv_b32(wordMask, unused, packed, packed);

    // Apply each b64 mask bit to both words in the result register.
    auto& words = reinterpret_cast<RegTensor<uint32_t>&>(result);
    vand(
        reinterpret_cast<RegTensor<uint32_t>&>(zeroed), words, words, wordMask,
        GetMaskMergeMode<MaskMergeMode::ZEROING>());
    return zeroed.reg[0];
}

#undef TLA_REG_INT64
#undef TLA_REG_SCALAR
#undef TLA_REG_BINARY
#undef TLA_REG_UNARY

#endif
