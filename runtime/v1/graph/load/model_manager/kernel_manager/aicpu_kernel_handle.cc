/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "aicpu_kernel_handle.h"
#include <fstream>
#include <cstdio>
#include <unordered_map>
#include "mmpa/mmpa_api.h"
#include "ge/ge_api_error_codes.h"
#include "framework/common/taskdown_common.h"
#include "common/checker.h"
#include "common/ge_common/scope_guard.h"
#include "common/opskernel/ops_kernel_info_types.h"
#include "framework/common/util.h"

namespace ge {
namespace {
constexpr uint32_t kMaxJsonFileLen = 512U;
const static std::map<ccKernelType, std::string> kernel_type_to_op_kernel_libs_map_ = {
    {ccKernelType::AI_CPU, "AICPUKernel"},
    {ccKernelType::AI_CPU_KFC, "KFCKernel"}};

graphStatus GenerateJsonFile(const domi::TaskDef &task_def, const std::string &op_type,
    std::string &json_path) {
  json_path = "/tmp/temp_ops_info_" + std::to_string(GetCurrentTimestamp()) + ".json";
  std::string json_data_format = R"(
{
    "%s":{
        "opInfo":{
            "opKernelLib":"%s",
            "kernelSo":"%s",
            "functionName":"%s"
        }
    }
}
)";
  char json_data[kMaxJsonFileLen];
  std::string op_kernel_lib;
  std::string so_name;
  std::string kernel_name;
  if (task_def.type() == static_cast<int32_t>(ModelTaskType::MODEL_TASK_KERNEL_EX)) {
    op_kernel_lib = "TFKernel";
    so_name = "libtf_kernels.so";
    kernel_name = "TFOperateAPI";
  } else {
    GE_ASSERT_TRUE(task_def.type() == static_cast<int32_t>(ModelTaskType::MODEL_TASK_KERNEL));
    auto kernel_def = task_def.kernel();
    so_name = kernel_def.so_name();
    kernel_name = kernel_def.kernel_name();
    if (kernel_def.context().kernel_type() == static_cast<uint32_t>(ccKernelType::AI_CPU)) {
      op_kernel_lib = "AICPUKernel";
    } else if (kernel_def.context().kernel_type() == static_cast<uint32_t>(ccKernelType::AI_CPU_KFC)) {
      op_kernel_lib = "KFCKernel";
    } else {
      // misra
    }
  }
  auto ret = snprintf_s(json_data, kMaxJsonFileLen, kMaxJsonFileLen - 1U,
      json_data_format.c_str(), op_type.c_str(), op_kernel_lib.c_str(), so_name.c_str(), kernel_name.c_str());
  GE_ASSERT_TRUE(ret >= 0, "snprintf_s failed, ret: %d", ret);
  std::ofstream ofs(json_path.c_str(), std::ios::trunc);
  GE_ASSERT_TRUE(ofs, "Cannot open kernel json file: %s", json_path.c_str());
  ofs << json_data;
  GELOGD("Generate aicpu json data: ");
  GELOGD("%s", json_data);
  GELOGI("[%s] Aicpu json file path: %s", op_type.c_str(), json_path.c_str());
  return SUCCESS;
}
}
graphStatus AicpuKernelHandle::RegisterKernel(const domi::TaskDef &task_def,
    const OpDescPtr &op_desc, const std::string &bin_handle_name) {
  GE_ASSERT_NOTNULL(op_desc);
  GE_ASSERT_TRUE(!bin_handle_name.empty());
  {
    std::lock_guard<std::mutex> lock(mtx_);
    auto iter = global_bin_store_.find(bin_handle_name);
    if (iter != global_bin_store_.end()) {
      GELOGI("[%s][%s] Aicpu kernel has been register, kernel bin_handle_name: %s",
          op_desc->GetNamePtr(), op_desc->GetTypePtr(), bin_handle_name.c_str());
      local_refer_cnt_[bin_handle_name]++;
      iter->second.refer_cnt++;
      return SUCCESS;
    }
  }
  std::string json_path;
  GE_ASSERT_SUCCESS(GenerateJsonFile(task_def, op_desc->GetType(), json_path));
  GE_MAKE_GUARD(json_guard, [&json_path]() {
    (void)std::remove(json_path.c_str());
  });
  GE_ASSERT_TRUE(!json_path.empty());
  rtLoadBinaryConfig_t load_options;
  rtLoadBinaryOption_t option;
  load_options.numOpt = 1;
  load_options.options = &option;
  option.optionId = RT_LOAD_BINARY_OPT_CPU_KERNEL_MODE;
  constexpr const int32_t cpu_kernel_mode = 0;
  option.value.cpuKernelMode = cpu_kernel_mode;
  rtBinHandle bin_handle;
  GE_ASSERT_RT_OK(rtsBinaryLoadFromFile(json_path.c_str(), &load_options, &bin_handle));

  KernelBinInfo kernel_bin_handle;
  kernel_bin_handle.bin_handle = bin_handle;
  kernel_bin_handle.refer_cnt = 1;
  local_refer_cnt_[bin_handle_name] = 1;
  std::lock_guard<std::mutex> lock(mtx_);
  global_bin_store_.emplace(bin_handle_name, kernel_bin_handle);
  GELOGI("[%s][%s] Aicpu kernel register success, kernel bin_handle_name: %s",
      op_desc->GetNamePtr(), op_desc->GetTypePtr(), bin_handle_name.c_str());
  return SUCCESS;
}

std::string AicpuKernelHandle::GenerateKey(const domi::TaskDef &task_def, const OpDescPtr &op_desc,
    uint32_t model_id) {
  (void)model_id;
  GE_ASSERT_NOTNULL(op_desc);
  std::string so_name;
  if (task_def.type() == static_cast<int32_t>(ModelTaskType::MODEL_TASK_KERNEL_EX)) {
    so_name = "libtf_kernels.so";
  } else {
    GE_ASSERT_TRUE(task_def.type() == static_cast<int32_t>(ModelTaskType::MODEL_TASK_KERNEL));
    so_name = task_def.kernel().so_name();
  }
  const std::string bin_handle_name = op_desc->GetType() + "_" + so_name + "_AicpuKernel";
  GELOGI("[%s][%s] Aicpu kernel generate bin_handle_name: %s",
      op_desc->GetNamePtr(), op_desc->GetTypePtr(), bin_handle_name.c_str());
  return bin_handle_name;
}
}