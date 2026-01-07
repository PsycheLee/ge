/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef EXECUTOR_GRAPH_LOAD_MODEL_MANAGER_KERNEL_MANAGER_CUST_AICPU_KERBEL_HANDLES_MANAGER_H
#define EXECUTOR_GRAPH_LOAD_MODEL_MANAGER_KERNEL_MANAGER_CUST_AICPU_KERBEL_HANDLES_MANAGER_H

#include "kernel_handles_manager.h"

namespace ge {
class CustAicpuKernelHandlesManager : public KernelHandlesManager {
 public:
  CustAicpuKernelHandlesManager() = default;
  ~CustAicpuKernelHandlesManager() override = default;
  std::string GenerateKey(const KernelRegisterInfo &register_info) override;
 protected:
  rtBinHandle RegisterKernel(const KernelRegisterInfo &register_info,
      const std::string &bin_name) override;
};
} // namespace ge

#endif // EXECUTOR_GRAPH_LOAD_MODEL_MANAGER_KERNEL_MANAGER_CUST_AICPU_KERBEL_HANDLES_MANAGER_H