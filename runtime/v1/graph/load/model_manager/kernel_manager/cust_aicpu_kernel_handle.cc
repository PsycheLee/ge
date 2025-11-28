/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "cust_aicpu_kernel_handle.h"
#include "common/tbe_handle_store/kernel_store.h"
#include "common/checker.h"
#include "common/opskernel/ops_kernel_info_types.h"
#include "ge/ge_api_error_codes.h"

namespace ge {
graphStatus CustAicpuKernelHandle::RegisterKernel(const domi::TaskDef &task_def,
    const OpDescPtr &op_desc, const std::string &bin_handle_name) {
  (void)task_def;
  GE_ASSERT_NOTNULL(op_desc);
  GE_ASSERT_TRUE(!bin_handle_name.empty());
  {
    std::lock_guard<std::mutex> lock(mtx_);
    auto iter = global_bin_store_.find(bin_handle_name);
    if (iter != global_bin_store_.end()) {
      GELOGI("[%s][%s] Cust aicpu kernel has been register, bin_handle_name: %s",
          op_desc->GetNamePtr(), op_desc->GetTypePtr(), bin_handle_name.c_str());
      local_refer_cnt_[bin_handle_name]++;
      iter->second.refer_cnt++;
      return SUCCESS;
    }
  }
  const auto cust_aicpu_bin_ptr = op_desc->TryGetExtAttr(OP_EXTATTR_CUSTAICPU_KERNEL, CustAICPUKernelPtr());
  GE_ASSERT_NOTNULL(cust_aicpu_bin_ptr, "[%s][%s] Get cust aicpu kernel bin from attr %s failed.",
      op_desc->GetNamePtr(), op_desc->GetTypePtr(), OP_EXTATTR_CUSTAICPU_KERNEL);
  rtLoadBinaryConfig_t load_options;
  rtLoadBinaryOption_t option;
  load_options.numOpt = 1;
  load_options.options = &option;
  option.optionId = RT_LOAD_BINARY_OPT_CPU_KERNEL_MODE;
  constexpr const int32_t cust_cpu_kernel_mode = 2;
  option.value.cpuKernelMode = cust_cpu_kernel_mode;
  rtBinHandle bin_handle;
  GE_ASSERT_RT_OK(rtsBinaryLoadFromData(static_cast<const void *>(cust_aicpu_bin_ptr->GetBinData()),
      cust_aicpu_bin_ptr->GetBinDataSize(), &load_options, &bin_handle));
  KernelBinInfo kernel_bin_handle;
  kernel_bin_handle.bin_handle = bin_handle;
  kernel_bin_handle.refer_cnt = 1;
  local_refer_cnt_[bin_handle_name] = 1;
  std::lock_guard<std::mutex> lock(mtx_);
  global_bin_store_.emplace(bin_handle_name, kernel_bin_handle);
  GELOGI("[%s][%s] Cust aicpu kernel register success, kernel bin_handle_name: %s",
      op_desc->GetNamePtr(), op_desc->GetTypePtr(), bin_handle_name.c_str());
  return SUCCESS;
}

std::string CustAicpuKernelHandle::GenerateKey(const domi::TaskDef &task_def,
    const OpDescPtr &op_desc, uint32_t model_id) {
  (void)model_id;
  GE_ASSERT_TRUE(task_def.type() == static_cast<int32_t>(ModelTaskType::MODEL_TASK_KERNEL));
  const auto cust_aicpu_bin_ptr = op_desc->TryGetExtAttr(OP_EXTATTR_CUSTAICPU_KERNEL, CustAICPUKernelPtr());
  GE_ASSERT_NOTNULL(cust_aicpu_bin_ptr, "[%s][%s] Get cust aicpu kernel bin from attr %s failed.",
      op_desc->GetNamePtr(), op_desc->GetTypePtr(), OP_EXTATTR_CUSTAICPU_KERNEL);
  // 使用二进制做hash
  size_t hash_id =
      std::hash<std::string>{}(std::string(cust_aicpu_bin_ptr->GetBinData(),
      cust_aicpu_bin_ptr->GetBinData() + cust_aicpu_bin_ptr->GetBinDataSize()));
  const std::string bin_handle_name = std::to_string(hash_id) + "_CustAicpuKernel";
  GELOGI("[%s][%s] Cust aicpu kernel generate bin_handle_name: %s",
      op_desc->GetNamePtr(), op_desc->GetTypePtr(), bin_handle_name.c_str());
  return bin_handle_name;
}
}