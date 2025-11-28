/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef EXECUTOR_GRAPH_LOAD_MODEL_MANAGER_KERNEL_MANAGER_KERBEL_HANDLE_H
#define EXECUTOR_GRAPH_LOAD_MODEL_MANAGER_KERNEL_MANAGER_KERBEL_HANDLE_H

#include <mutex>
#include <unordered_map>
#include "rts/rts_kernel.h"
#include "graph/ge_error_codes.h"
#include "proto/task.pb.h"
#include "graph/op_desc.h"

namespace ge {
struct KernelBinInfo {
  rtBinHandle bin_handle{nullptr};
  int64_t refer_cnt{0};
};

class KernelHandle {
 public:
  KernelHandle() = default;
  virtual ~KernelHandle() = default;
  virtual graphStatus RegisterKernel(const domi::TaskDef &task_def,
      const OpDescPtr &op_desc, const std::string &bin_handle_name) = 0;
  virtual std::string GenerateKey(const domi::TaskDef &task_def,
      const OpDescPtr &op_desc, uint32_t model_id) = 0;
  rtBinHandle GetOrRegisterKernel(const domi::TaskDef &task_def,
      const OpDescPtr &op_desc, const std::string &bin_handle_name);
  rtBinHandle FindKernel(const std::string &bin_handle_name) const;
  graphStatus ClearKernel();
 protected:
  std::unordered_map<std::string, int64_t> local_refer_cnt_;
  static std::unordered_map<std::string, KernelBinInfo> global_bin_store_;
  static std::mutex mtx_;
};
} // namespace ge

#endif // EXECUTOR_GRAPH_LOAD_MODEL_MANAGER_KERNEL_MANAGER_KERBEL_HANDLE_H