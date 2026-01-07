/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_CXX_RUNTIME_V2_ENGINE_AICPU_KERNEL_AICPU_LAUNCH_KERNEL_H_
#define AIR_CXX_RUNTIME_V2_ENGINE_AICPU_KERNEL_AICPU_LAUNCH_KERNEL_H_
#include "graph/def_types.h"

namespace gert {
namespace kernel {
enum class AicpuLaunchCommon {
  kArgsHandler,
  kStream,
  kNum
};

enum class AicpuCCLaunch {
  kBlockDim = static_cast<int32_t>(AicpuLaunchCommon::kNum),
  kKernelType,
  kExternHandle,
  kBinHandler,
  kNodeType
};

enum class AicpuTfLaunch {
  kBinHandler = static_cast<int32_t>(AicpuLaunchCommon::kNum),
  kNodeType
};
}  // namespace kernel
}  // namespace gert
#endif  // AIR_CXX_RUNTIME_V2_ENGINE_AICPU_KERNEL_AICPU_LAUNCH_KERNEL_H_