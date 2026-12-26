// -----------------------------------------------------------------------------------------------------------
// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#include <profiling/aprof_pub.h>
#include <cstdio>

static ProfCommandHandle callback = nullptr;

extern "C" {
int32_t MsprofRegisterCallback(uint32_t id, ProfCommandHandle handler)
{
    std::printf("register %u\n", id);
    callback = handler;
    return 0;
}

int32_t set_profile_switch(uint32_t flags)
{
    MsprofCommandHandle command{};
    command.type = flags ? PROF_COMMANDHANDLE_TYPE_START : PROF_COMMANDHANDLE_TYPE_STOP;
    command.profSwitch = flags;
    return callback(PROF_CTRL_SWITCH, &command, sizeof(command));
}

int32_t MsprofUnRegisterCallback(uint32_t id, ProfCommandHandle)
{
    std::printf("unregister %u\n", id);
    return 0;
}

uint64_t MsprofGetHashId(const char*, size_t)
{
    return 1;
}
uint64_t MsprofSysCycleTime()
{
    return 123;
}
int32_t MsprofReportApi(uint32_t, const MsprofApi*)
{
    std::puts("launch");
    return 0;
}
int32_t MsprofReportCompactInfo(uint32_t, const VOID_PTR, uint32_t)
{
    std::puts("node");
    return 0;
}

int32_t MsprofReportAdditionalInfo(uint32_t, const VOID_PTR buffer, uint32_t)
{
    const auto* data = static_cast<const MsprofAdditionalInfo*>(buffer);
    if (data->type != MSPROF_REPORT_NODE_TENSOR_INFO_TYPE)
        return 0;
    const auto* info = reinterpret_cast<const MsprofTensorInfo*>(data->data);
    for (uint32_t i = 0; i < info->tensorNum; ++i) {
        const auto& tensor = info->tensorData[i];
        const auto& shape = tensor.shape;
        std::printf(
            "%u %u %u %u,%u,%u,%u\n", tensor.tensorType, tensor.format, tensor.dataType, shape[0], shape[1], shape[2],
            shape[3]);
    }
    return 0;
}
}
