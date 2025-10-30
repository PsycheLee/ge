/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef GE_GE_KERNEL_KERNEL_EXECUTOR_H_
#define GE_GE_KERNEL_KERNEL_EXECUTOR_H_

#include "graph/node.h"
#include "common/opskernel/ops_kernel_info_store.h"

namespace ge {
enum class HostKernelType {
  HOST_CPU,
  BUILT_IN
};

struct ComputeResult {
  uint64_t cost_time = 0;
  HostKernelType host_kernel_type;
};
class HostKernelExecutor {
 public:
  static Status Compute(const NodePtr &node, const std::vector<ConstGeTensorPtr> &inputs, std::vector<GeTensorPtr> &outputs,
    OpsKernelInfoStore *kernel_executor);

  static Status Compute(const NodePtr &node, const std::vector<ConstGeTensorPtr> &inputs, std::vector<GeTensorPtr> &outputs,
    OpsKernelInfoStore *kernel_executor, ComputeResult &result);

  static Status DimensionCompute(const NodePtr &node, std::vector<GeTensorPtr> &outputs);

  static bool HasHostKernel(const NodePtr &node);
};
}  // namespace ge
#endif  // GE_GE_KERNEL_KERNEL_EXECUTOR_H_
