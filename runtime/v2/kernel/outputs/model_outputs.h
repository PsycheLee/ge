/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_CXX_RUNTIME_V2_KERNEL_OUTPUTS_MODEL_OUTPUTS_H_
#define AIR_CXX_RUNTIME_V2_KERNEL_OUTPUTS_MODEL_OUTPUTS_H_
#include "graph/types.h"
#include "graph/ge_error_codes.h"
#include "exe_graph/runtime/kernel_context.h"
namespace gert {
namespace kernel {
constexpr ge::char_t const *kAllocModelOut = "AllocModelOutTensor";
enum class AllocModelOutTensorInputs { kAllocator, kAllocSize, kOutputData, kInputNum };
enum class AllocModelOutTensorOutputs { kTensorData, kOutputNum };

ge::graphStatus AllocModelOutTensor(KernelContext *context);
}  // namespace kernel
}  // namespace gert
#endif  // AIR_CXX_RUNTIME_V2_KERNEL_OUTPUTS_MODEL_OUTPUTS_H_
