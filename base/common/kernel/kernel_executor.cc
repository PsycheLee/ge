/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "common/kernel/kernel_executor.h"

#include "framework/common/types.h"
#include "graph/utils/op_desc_utils.h"
#include "graph/utils/tensor_utils.h"
#include "graph/utils/type_utils.h"
#include "graph/utils/node_utils.h"
#include "graph/utils/op_type_utils.h"
#include "register/op_kernel_registry.h"
#include "host_cpu_engine/host_cpu_engine.h"
#include "common/kernel/kernel_factory.h"
#include "compiler/inc/kernel.h"
#include "checker.h"

namespace {
const char *const kAicpuHostKernelLibName = "aicpu_ascend_kernel";
const char *const kOpsFlagClose = "0";
}  // namespace

namespace ge {
shared_ptr<Kernel> GetKernelByType(const NodePtr &node) {
  std::string type;
  GE_ASSERT_SUCCESS(OpTypeUtils::GetOriginalType(node->GetOpDesc(), type), "Failed to get original type from %s(%s).",
                  node->GetName().c_str(), node->GetType().c_str());

  GELOGD("Node type is %s, begin to create executor", type.c_str());
  KernelFactory &factory = KernelFactory::Instance();
  return factory.Create(type);
}

Status ComputeWithBuiltInKernel(const NodePtr &node, const vector<ConstGeTensorPtr> &inputs, std::vector<GeTensorPtr> &outputs) {
  auto op_kernel = GetKernelByType(node);
  if (op_kernel == nullptr) {
    GELOGD("No op kernel for node %s type %s, skip compute", node->GetName().c_str(),
           node->GetType().c_str());
    return UNSUPPORTED;
  }
  auto ret = op_kernel->Compute(node->GetOpDesc(), inputs, outputs);
  return ret;
}

Status ComputeWithHostCpuKernel(const NodePtr &node, const vector<ConstGeTensorPtr> &inputs,
                                                std::vector<GeTensorPtr> &outputs, OpsKernelInfoStore *kernel_executor) {
  if (kernel_executor == nullptr) {
    GELOGE(FAILED, "[Get][OpsKernelInfoStore] %s failed", kAicpuHostKernelLibName);
    return UNSUPPORTED;
  }

  std::string ops_flag;
  kernel_executor->opsFlagCheck(*node, ops_flag);
  if (ops_flag == kOpsFlagClose) {
    return UNSUPPORTED;
  }

  const std::string op_type = NodeUtils::GetNodeType(node);
  GELOGD("Begin to create op kernel. op type = %s", op_type.c_str());
  auto kernel = OpKernelRegistry::GetInstance().CreateHostCpuOp(op_type);
  if (kernel == nullptr) {
    GELOGD("Op of type %s is not supported by host cpu engine", op_type.c_str());
    return UNSUPPORTED;
  }

  GELOGD("Successfully created op kernel. op type = %s", op_type.c_str());
  return HostCpuEngine::GetInstance().Run(node, *kernel, inputs, outputs);
}

Status HostKernelExecutor::Compute(const NodePtr &node, const std::vector<ConstGeTensorPtr> &inputs, std::vector<GeTensorPtr> &outputs,
    OpsKernelInfoStore *kernel_executor) {
  ComputeResult result;
  return Compute(node, inputs, outputs, kernel_executor, result);
}

Status HostKernelExecutor::Compute(const NodePtr &node, const std::vector<ConstGeTensorPtr> &inputs, std::vector<GeTensorPtr> &outputs,
    OpsKernelInfoStore *kernel_executor, ComputeResult &result) {
  uint64_t start_time = GetCurrentTimestamp();
  // 优先通过host cpu kernel执行
  Status ret = ComputeWithHostCpuKernel(node, inputs, outputs, kernel_executor);
  if (ret == SUCCESS) {
    result.host_kernel_type = HostKernelType::HOST_CPU;
    result.cost_time = GetCurrentTimestamp() - start_time;
    GELOGD("[HostKernelExecutor] node %s computed by host cpu kernel", node->GetName().c_str());
    return SUCCESS;
  }

  // 若host cpu kernel执行失败，则通过built-in kernel执行
  GELOGD("[HostKernelExecutor] host cpu kernel compute failed for %s, fallback to built-in kernel.", node->GetName().c_str());
  ret = ComputeWithBuiltInKernel(node, inputs, outputs);
  result.host_kernel_type = HostKernelType::BUILT_IN;
  result.cost_time = GetCurrentTimestamp() - start_time;

  GELOGD("[HostKernelExecutor] built-in kernel compute for node %s finished, ret=%u", node->GetName().c_str(), ret);
  return ret;
}

Status HostKernelExecutor::DimensionCompute(const NodePtr &node, std::vector<GeTensorPtr> &outputs) {
  auto op_kernel = GetKernelByType(node);
  if (op_kernel == nullptr) {
    GELOGD("No op kernel for node %s type %s, skip compute", node->GetName().c_str(),
           node->GetType().c_str());
    return UNSUPPORTED;
  }
  auto ret = op_kernel->Compute(node, outputs);
  return ret;
}

bool HostKernelExecutor::HasHostKernel(const NodePtr &node) {
  const auto &node_type = node->GetType();
  return (OpKernelRegistry::GetInstance().IsRegistered(node_type) || GetKernelByType(node) != nullptr);
}


} // namespace ge
