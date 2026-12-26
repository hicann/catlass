// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "shmem.h"

// The mixed helper template selects MIX header implementations without running
// ccec's mixed-kernel transformation on these plain C ABI exports.
// Fail rather than silently compile SHMEM's software core barrier.
#if defined(TLA_DIST_REQUIRE_MIX_SYNC) && !defined(__CCE_AICORE_ENABLE_MIX__)
#error "MIX SHMEM bitcode requires __CCE_AICORE_ENABLE_MIX__ for hardware synchronization"
#endif

#if ((defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510) || (defined(CATLASS_ARCH) && CATLASS_ARCH == 3510))

[aicore] __attribute__((always_inline)) static aclshmemx_team_t* lookupTeam(int32_t team)
{
    if (team == ACLSHMEM_TEAM_INVALID)
        return nullptr;
    if (team >= 0 && team < ACLSHMEM_MAX_TEAMS) {
        auto* entry = aclshmemi_get_state()->team_pools[team];
        if (entry != nullptr)
            return entry;
    }
    ACLSHMEM_DEBUG_FUNC(aclshmemi_kernel_abort, "Invalid or unallocated team handle: %d\n", team);
    trap();
    return nullptr;
}

// Match SHMEM's rank-wide quiet for Ascend 950. Explicit QPs still require their own quiet.
static ACLSHMEM_DEVICE void quietAuto(__ubuf__ uint8_t* buf, int32_t event)
{
    AscendC::PipeBarrier<PIPE_ALL>();
    if (aclshmemi_filter_unsupported_quiet_transports(aclshmemi_get_quiet_transport_mask())) {
        auto* state = aclshmemi_get_state();
        for (int32_t pe = 0; pe < state->npes; ++pe) {
            if (pe == state->mype)
                continue;
            auto transport = state->topo_list[pe];
            if (transport & ACLSHMEM_TRANSPORT_ROCE) {
#if TLA_DIST_ENABLE_RDMA
                aclshmemx_roce_quiet(pe, buf, event);
#else
                aclshmemi_kernel_abort("RoCE completion requires an RDMA backend\n");
#endif
            }
            if (transport & ACLSHMEM_TRANSPORT_UDMA)
                aclshmemx_udma_quiet(pe);
        }
    }
    dcci_entire_cache();
}

static ACLSHMEM_DEVICE bool directTeam(aclshmemx_team_t* team)
{
    auto* state = aclshmemi_get_state();
    for (int32_t i = 0; i < team->size; ++i) {
        int32_t pe = team->pe_mapping[i];
        if (pe != state->mype && !(state->topo_list[pe] & ACLSHMEM_TRANSPORT_MTE))
            return false;
    }
    return true;
}

template <bool Barrier, bool Rdma>
static ACLSHMEM_DEVICE void collective(int32_t team, uint64_t ub, int32_t event)
{
    auto* entry = lookupTeam(team);
    if (!entry)
        return;

    auto* buf = reinterpret_cast<__ubuf__ uint8_t*>(ub);
    aclshmemi_sync_core<true>();
    if constexpr (!Rdma) {
        if constexpr (Barrier) {
            if (AscendC::GetBlockIdx() == 0)
                quietAuto(buf, event);
            aclshmemi_sync_core<true>();
        }
        if (directTeam(entry)) {
            aclshmemx_sync_vec(team);
            return;
        }
    }

    // Only one AIV may advance the team counter. All local AIVs wait for the exchange to finish.
#if TLA_DIST_ENABLE_RDMA
    if (AscendC::GetBlockIdx() == 0) {
        if constexpr (!Rdma)
            aclshmemi_roce_team_sync<uint8_t, true>(entry, buf, event);
        else if constexpr (Barrier)
            aclshmemx_roce_barrier(entry, buf, event);
        else
            aclshmemx_roce_team_sync(entry, buf, event);
    }
    aclshmemi_sync_core<true>();
#else
    aclshmemi_kernel_abort("A non-direct team requires an RDMA backend\n");
#endif
}

extern "C" {

[aicore] __attribute__((always_inline)) void tla_dist_auto_sync(int32_t team, uint64_t ub, int32_t event)
{
    collective<false, false>(team, ub, event);
}

[aicore] __attribute__((always_inline)) void tla_dist_auto_sync_all(uint64_t ub, int32_t event)
{
    tla_dist_auto_sync(ACLSHMEM_TEAM_WORLD, ub, event);
}

[aicore] __attribute__((always_inline)) void tla_dist_auto_barrier(int32_t team, uint64_t ub, int32_t event)
{
    collective<true, false>(team, ub, event);
}

[aicore] __attribute__((always_inline)) void tla_dist_auto_barrier_all(uint64_t ub, int32_t event)
{
    tla_dist_auto_barrier(ACLSHMEM_TEAM_WORLD, ub, event);
}

[aicore] __attribute__((always_inline)) void tla_dist_mte_sync(int32_t team)
{
    aclshmemx_sync_vec(team);
}

[aicore] __attribute__((always_inline)) void tla_dist_mte_sync_all()
{
    aclshmemx_sync_vec_all();
}

#if TLA_DIST_ENABLE_RDMA
[aicore] __attribute__((always_inline)) void tla_dist_rdma_sync(int32_t team, uint64_t ub, int32_t event)
{
    collective<false, true>(team, ub, event);
}

[aicore] __attribute__((always_inline)) void tla_dist_rdma_sync_all(uint64_t ub, int32_t event)
{
    tla_dist_rdma_sync(ACLSHMEM_TEAM_WORLD, ub, event);
}

[aicore] __attribute__((always_inline)) void tla_dist_rdma_barrier(int32_t team, uint64_t ub, int32_t event)
{
    collective<true, true>(team, ub, event);
}

[aicore] __attribute__((always_inline)) void tla_dist_rdma_barrier_all(uint64_t ub, int32_t event)
{
    tla_dist_rdma_barrier(ACLSHMEM_TEAM_WORLD, ub, event);
}
#endif
}
#endif
