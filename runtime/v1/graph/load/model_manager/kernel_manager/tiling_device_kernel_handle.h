/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef EXECUTOR_GRAPH_LOAD_MODEL_MANAGER_KERNEL_MANAGER_TILING_DEVICE_KERBEL_HANDLE_H
#define EXECUTOR_GRAPH_LOAD_MODEL_MANAGER_KERNEL_MANAGER_TILING_DEVICE_KERBEL_HANDLE_H

#include "kernel_handle.h"

namespace ge {
class TilingDeviceKernelHandle : public KernelHandle {
 public:
  TilingDeviceKernelHandle() = default;
  ~TilingDeviceKernelHandle() override = default;
  graphStatus RegisterKernel(const domi::TaskDef &task_def,
      const OpDescPtr &op_desc, const std::string &bin_handle_name) override;
  std::string GenerateKey(const domi::TaskDef &task_def,
      const OpDescPtr &op_desc, uint32_t model_id) override;
};
}

#endif // EXECUTOR_GRAPH_LOAD_MODEL_MANAGER_KERNEL_MANAGER_TILING_DEVICE_KERBEL_HANDLE_H