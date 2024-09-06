/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/
#include "kernel_tags.h"
#include <map>
#include "core/execution_data.h"
#include "exe_graph/runtime/extended_kernel_context.h"
#include "register/kernel_registry.h"
#include "critical_section_config.h"

namespace gert {
namespace {
const std::map<const std::string, ExecTaskType> critical_to_types = {
    {kKernelUseMemory, ExecTaskType::MEMORY}
};
}

void KernelTags::Reset(size_t node_num) {
  nodeTags_.resize(node_num + 1, ExecTaskType::MAX);
}

ExecTaskType KernelTags::UpdateTag(const Node *kernel) {
  nodeTags_[kernel->node_id] = ExecTaskType::NORMAL;
  const auto extend_context = reinterpret_cast<const ExtendedKernelContext *>(&kernel->context);
  if (extend_context->GetKernelType() == nullptr) {
    return ExecTaskType::NORMAL;
  }
  const auto kernel_info = KernelRegistry::GetInstance().FindKernelInfo(extend_context->GetKernelType());
  if (kernel_info == nullptr) {
    return ExecTaskType::NORMAL;
  }
  const auto iter = critical_to_types.find(kernel_info->critical_section);
  if (iter != critical_to_types.cend()) {
    nodeTags_[kernel->node_id] = iter->second;
  }
  return nodeTags_[kernel->node_id];
}
}  // namespace gert
