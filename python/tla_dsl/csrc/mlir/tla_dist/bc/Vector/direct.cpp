// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "dma_common.h"

#define USE_SIMT
#include "shmem.h"

extern "C" {

#if ((defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510) || (defined(CATLASS_ARCH) && CATLASS_ARCH == 3510))

[aicore] __attribute__((always_inline)) int32_t tla_dist_my_pe()
{
    return aclshmem_my_pe();
}

[aicore] __attribute__((always_inline)) int32_t tla_dist_n_pes()
{
    return aclshmem_n_pes();
}

[aicore] __attribute__((always_inline)) int32_t tla_dist_team_my_pe(int32_t team)
{
    return aclshmem_team_my_pe(team);
}

[aicore] __attribute__((always_inline)) int32_t tla_dist_team_n_pes(int32_t team)
{
    return aclshmem_team_n_pes(team);
}

__simt_callee__ __attribute__((always_inline)) int32_t tla_dist_simt_my_pe()
{
    return simt::aclshmem_my_pe();
}

__simt_callee__ __attribute__((always_inline)) int32_t tla_dist_simt_n_pes()
{
    return simt::aclshmem_n_pes();
}

__simt_callee__ __attribute__((always_inline)) int32_t tla_dist_simt_team_my_pe(int32_t team)
{
    return simt::aclshmem_team_my_pe(team);
}

__simt_callee__ __attribute__((always_inline)) int32_t tla_dist_simt_team_n_pes(int32_t team)
{
    return simt::aclshmem_team_n_pes(team);
}

#if TLA_DIST_ENABLE_RDMA
[aicore] __attribute__((always_inline)) void _mlir_ciface_shmem_rdma_quiet(
    int32_t pe, int32_t qp_idx, memref_t<__ubuf__ uint8_t, 1>* ub, int32_t event)
{
    aclshmemx_roce_qp_quiet(pe, qp_idx, reinterpret_cast<__ubuf__ uint8_t*>(localAddr(ub)), event);
}

#endif

[aicore] __attribute__((always_inline)) void shmem_udma_quiet(int32_t pe, int32_t qp_idx)
{
    aclshmemx_udma_qp_quiet(pe, qp_idx);
}

[aicore] __attribute__((always_inline)) void tla_dist_signal_op(
    uint64_t addr, int32_t value, int32_t op, int32_t pe, uint64_t ub, int32_t event)
{
    auto* state = aclshmemi_get_state();
    if (!state || pe < 0 || pe >= state->npes) {
        aclshmemi_kernel_abort("Invalid signal PE\n");
        return;
    }
    auto* signal = reinterpret_cast<__gm__ int32_t*>(addr);
    auto transport = state->topo_list[pe];
    if (pe == state->mype || (transport & ACLSHMEM_TRANSPORT_MTE)) {
        auto* remote = reinterpret_cast<__gm__ int32_t*>(aclshmem_ptr(signal, pe));
        if (op == ACLSHMEM_SIGNAL_SET) {
            aclshmemi_signal_set(remote, value);
            return;
        }
        // Match SHMEM's direct ADD, but stage the increment in the caller's UB.
        if (op == ACLSHMEM_SIGNAL_ADD) {
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::LocalTensor<int32_t> increment(AscendC::TPosition::VECIN, ub, 1);
            increment.SetValue(0, value);
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(event);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(event);
            AscendC::SetAtomicAdd<int32_t>();
            aclshmemi_copy_ub2gm(remote, reinterpret_cast<__ubuf__ int32_t*>(ub), sizeof(int32_t));
            AscendC::SetAtomicNone();
            AscendC::PipeBarrier<PIPE_ALL>();
            return;
        }
    }
#if TLA_DIST_ENABLE_RDMA
    // aclshmemx_roce_atomic_set uses the default UB. Supply both CAS and quiet with the same explicit resources.
    if (op == ACLSHMEM_SIGNAL_SET && (transport & ACLSHMEM_TRANSPORT_ROCE)) {
        AscendC::LocalTensor<uint32_t> ub32(AscendC::TPosition::VECOUT, ub, UB_ALIGN_SIZE / sizeof(uint32_t));
        AscendC::LocalTensor<uint64_t> ub64(
            AscendC::TPosition::VECOUT, ub + UB_ALIGN_SIZE, UB_ALIGN_SIZE / sizeof(uint64_t));
        aclshmemi_roce_amo_cas<int32_t, true>(signal, nullptr, pe, 0, value, 0, UINT64_MAX, 0, ub64, ub32, event);
        aclshmemx_roce_quiet(pe, reinterpret_cast<__ubuf__ uint8_t*>(ub), event);
        return;
    }
#endif
    aclshmemi_kernel_abort("Unsupported signal operation or unreachable PE\n");
}

[aicore] __attribute__((always_inline)) int32_t tla_dist_signal_wait(uint64_t addr, int32_t cmp, int32_t value)
{
    return aclshmem_signal_wait_until(reinterpret_cast<__gm__ int32_t*>(addr), cmp, value);
}

#define TLA_DIST_WAIT(NAME, TYPE)                                                                                \
    [aicore] __attribute__((always_inline)) void tla_dist_wait_##NAME(uint64_t addr, TYPE value)                 \
    {                                                                                                            \
        aclshmem_##NAME##_wait(reinterpret_cast<__gm__ TYPE*>(addr), value);                                     \
    }                                                                                                            \
    [aicore] __attribute__((always_inline)) void tla_dist_wait_op_##NAME(uint64_t addr, int32_t cmp, TYPE value) \
    {                                                                                                            \
        aclshmem_##NAME##_wait_until(reinterpret_cast<__gm__ TYPE*>(addr), cmp, value);                          \
    }

ACLSHMEM_P2P_SYNC_TYPE_FUNC(TLA_DIST_WAIT)
#undef TLA_DIST_WAIT

#endif
}
