/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_CXX_KERNEL_BIN_MANAGER_H
#define AIR_CXX_KERNEL_BIN_MANAGER_H

#include "common/host_resource_center/host_resource_manager.h"
#include "graph/op_kernel_bin.h"
namespace ge {
enum class KernelBinType {
  kTbeKernel = 0,
  kAtomicTbeKernel,
  kNum
};
/**
 * to make kernel bin lifecycle as long as model
 * KernelBinManager just make sure that.
 */
class KernelBinManager : public HostResourceManager {
 public:
  KernelBinManager() = default;
  const HostResource *GetResource(const std::shared_ptr<AttrHolder> &attr_holder, int64_t type) const override;
  Status AddResource(const std::shared_ptr<AttrHolder> &attr_holder, int64_t type,
                          std::shared_ptr<HostResource> &host_resource) override;
  Status TakeoverResources(const std::shared_ptr<AttrHolder> &attr_holder) override;

  ~KernelBinManager();
  KernelBinManager(const KernelBinManager &host_resource_mgr) = delete;
  KernelBinManager(const KernelBinManager &&host_resource_mgr) = delete;
  KernelBinManager &operator=(const KernelBinManager &host_resource_mgr) = delete;
  KernelBinManager &operator=(KernelBinManager &&host_resource_mgr) = delete;

 private:
  std::vector<OpKernelBinPtr> kernel_bins_;
};
};      // namespace ge
#endif  // AIR_CXX_KERNEL_BIN_MANAGER_H
