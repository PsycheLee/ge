/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "tiling_device_kernel_handle.h"
#include "graph/load/model_manager/model_manager.h"

namespace ge {
graphStatus TilingDeviceKernelHandle::RegisterKernel(const domi::TaskDef &task_def,
    const OpDescPtr &op_desc, const std::string &bin_handle_name) {
  GE_ASSERT_NOTNULL(op_desc);
  {
    std::lock_guard<std::mutex> lock(mtx_);
    auto iter = global_bin_store_.find(bin_handle_name);
    if (iter != global_bin_store_.end()) {
      GELOGI("[%s][%s] Tiling device kernel has been register, bin_handle_name: %s",
          op_desc->GetNamePtr(), op_desc->GetTypePtr(), bin_handle_name.c_str());
      local_refer_cnt_[bin_handle_name]++;
      iter->second.refer_cnt++;
      return SUCCESS;
    }
  }
  GE_ASSERT_TRUE(task_def.type() == static_cast<int32_t>(ModelTaskType::MODEL_TASK_PREPROCESS_KERNEL));
  auto context = task_def.kernel().context();
  KernelBinPtr tiling_device_bin_ptr = nullptr;
  if (static_cast<ccKernelType>(context.kernel_type()) == ccKernelType::CUST_AI_CPU) {
    tiling_device_bin_ptr = ModelManager::GetInstance().GetCustTilingDeviceSoBin(bin_handle_name);
  } else if (static_cast<ccKernelType>(context.kernel_type()) == ccKernelType::AI_CPU) {
    tiling_device_bin_ptr = ModelManager::GetInstance().GetBuiltinTilingDeviceSoBin(bin_handle_name);
  } else {
    // misra
  }
  GE_ASSERT_NOTNULL(tiling_device_bin_ptr, "[%s][%s] Get tiling device kernel bin by bin_handle_name: %s failed.",
      op_desc->GetNamePtr(), op_desc->GetTypePtr(), bin_handle_name.c_str());
  rtLoadBinaryConfig_t load_options;
  rtLoadBinaryOption_t option;
  load_options.numOpt = 1;
  load_options.options = &option;
  option.optionId = RT_LOAD_BINARY_OPT_CPU_KERNEL_MODE;
  constexpr const int32_t cust_cpu_kernel_mode = 2;
  option.value.cpuKernelMode = cust_cpu_kernel_mode;
  rtBinHandle bin_handle;
  GE_ASSERT_RT_OK(rtsBinaryLoadFromData(static_cast<const void *>(tiling_device_bin_ptr->GetBinData()),
      tiling_device_bin_ptr->GetBinDataSize(), &load_options, &bin_handle));
  KernelBinInfo kernel_bin_handle;
  kernel_bin_handle.bin_handle = bin_handle;
  kernel_bin_handle.refer_cnt = 1;
  local_refer_cnt_[bin_handle_name] = 1;
  std::lock_guard<std::mutex> lock(mtx_);
  global_bin_store_.emplace(bin_handle_name, kernel_bin_handle);
  GELOGI("[%s][%s] Tiling device kernel register success, kernel bin_handle_name: %s",
      op_desc->GetNamePtr(), op_desc->GetTypePtr(), bin_handle_name.c_str());
  return SUCCESS;
}

std::string TilingDeviceKernelHandle::GenerateKey(const domi::TaskDef &task_def,
    const OpDescPtr &op_desc, uint32_t model_id) {
  GE_ASSERT_NOTNULL(op_desc);
  GE_ASSERT_TRUE(task_def.type() == static_cast<int32_t>(ModelTaskType::MODEL_TASK_PREPROCESS_KERNEL));
  auto kernel_def = task_def.kernel();
  const std::string so_path = kernel_def.so_name();
  std::string bin_handle_name;
  // tiling下沉算子的key需要去modelManager中查找so，所以不能添加TilingDeviceKernel
  if (static_cast<ccKernelType>(kernel_def.context().kernel_type()) == ccKernelType::CUST_AI_CPU) {
    bin_handle_name = ModelManager::GetInstance().GetCustTilingDeviceUniqueSoName(model_id, so_path);
  } else if (static_cast<ccKernelType>(kernel_def.context().kernel_type()) == ccKernelType::AI_CPU) {
    bin_handle_name = ModelManager::GetInstance().GetBuiltinTilingDeviceSoName(so_path);
  } else {
    // misra
  }
  GELOGI("[%s][%s] Tiling Device kernel generate bin_handle_name: %s",
      op_desc->GetNamePtr(), op_desc->GetTypePtr(), bin_handle_name.c_str());
  return bin_handle_name;
}
}