/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include <array>
#include "kernel_bin_manager.h"
#include "graph/debug/ge_attr_define.h"
#include "graph/op_desc.h"
#include "common/checker.h"

namespace ge {
namespace {
std::array<std::string, static_cast<size_t>(KernelBinType::kNum)> kKernelBinAttr = {OP_EXTATTR_NAME_TBE_KERNEL,
                                                                                    EXT_ATTR_ATOMIC_TBE_KERNEL};
} // namespace
const HostResource *KernelBinManager::GetResource(const std::shared_ptr<AttrHolder> &attr_holder, int64_t type) const {
  GE_ASSERT_TRUE(type < static_cast<int64_t>(KernelBinType::kNum));
  auto op_desc = std::dynamic_pointer_cast<OpDesc>(attr_holder);
  GE_ASSERT_NOTNULL(op_desc);
  const auto kernel_bin = op_desc->TryGetExtAttr(kKernelBinAttr[type], ge::OpKernelBinPtr());
  GE_ASSERT_NOTNULL(kernel_bin);
  return kernel_bin.get();
}

Status KernelBinManager::AddResource(const std::shared_ptr<AttrHolder> &attr_holder, int64_t type,
                                     std::shared_ptr<HostResource> &host_resource) {
  (void)type;
  (void)attr_holder;
  kernel_bins_.emplace_back(std::dynamic_pointer_cast<OpKernelBin>(host_resource));
  return GRAPH_SUCCESS;
}
/*
 * 当前只对aicore的两种kernel bin类型进行接管
 * 若后续因性能优化，需要接管更多kernel类型，再进行扩展
 */
Status KernelBinManager::TakeoverResources(const std::shared_ptr<AttrHolder> &attr_holder) {
  auto op_desc = std::dynamic_pointer_cast<OpDesc>(attr_holder);
  GE_ASSERT_NOTNULL(op_desc);
  for (const auto &kernel_key : kKernelBinAttr) {
    const auto kernel_bin = op_desc->TryGetExtAttr(kernel_key, ge::OpKernelBinPtr());
    if (kernel_bin == nullptr) {
      GELOGD("Failed to get kernel bin by key %s on node %s", kernel_key.c_str(), op_desc->GetNamePtr());
      break;
    }
    kernel_bins_.emplace_back(kernel_bin);
    GELOGD("Take over kernel bin by key %s on node %s", kernel_key.c_str(), op_desc->GetNamePtr());
  }
  return GRAPH_SUCCESS;
}
KernelBinManager::~KernelBinManager() {
  kernel_bins_.clear();
}
} // namespace ge