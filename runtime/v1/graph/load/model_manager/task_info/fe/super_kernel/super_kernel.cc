/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "graph/load/model_manager/task_info/fe/super_kernel/super_kernel.h"

#include "graph/def_types.h"

namespace ge {
namespace skt {
Status SuperKernel::Launch(rtStream_t stream, const uint32_t dump_flag,
                           const char_t *const op_name) {
  const void *func_stub = this->GetFuncStub();

  const void *args[] = {this->GetNavTablePtr(),
                        ValueToPtr(this->GetNavTableSize())};

  device_args_addr_ = davinci_model_->MallocDynamicMemory(sizeof(args));
  GE_ASSERT_NOTNULL(device_args_addr_);
  GE_CHK_RT_RET(rtMemcpy(reinterpret_cast<void *>(device_args_addr_), sizeof(args), reinterpret_cast<void *>(args),
                         sizeof(args), RT_MEMCPY_HOST_TO_DEVICE));
  SetTaskTag(op_name);
  rtArgsEx_t args_ex = {};
  args_ex.args = device_args_addr_;
  args_ex.argsSize = static_cast<uint32_t>(sizeof(args));
  args_ex.isNoNeedH2DCopy = 1U;
  GE_CHK_RT_RET(rtKernelLaunchWithFlagV2(func_stub, block_dim_, &args_ex, nullptr, stream, dump_flag, nullptr));
  return SUCCESS;
}

Status SuperKernel::Launch(rtStream_t stream, const uint32_t dump_flag) {
  return Launch(stream, dump_flag, nullptr);
}

void SuperKernel::SetTaskTag(const char_t *const op_name) {
  if (op_name != nullptr) {
    GE_CHK_RT(rtSetTaskTag(op_name));
  }
}
}  // namespace skt
}  // namespace ge
