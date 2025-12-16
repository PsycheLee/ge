/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "hostcpu_kernel_builder.h"
#include <mutex>

namespace aicpu {
KernelBuilderPtr HostCpuKernelBuilder::instance_ = nullptr;

inline KernelBuilderPtr HostCpuKernelBuilder::Instance()
{
    static std::once_flag flag;
    std::call_once(flag, []() {
        instance_.reset(new (std::nothrow) HostCpuKernelBuilder);
    });
    return instance_;
}

FACTORY_KERNEL_BUILDER_CLASS_KEY(HostCpuKernelBuilder, "HOSTCPUBuilder")
}
