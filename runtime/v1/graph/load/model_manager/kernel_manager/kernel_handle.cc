/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "kernel_handle.h"
#include "common/checker.h"
#include "ge/ge_api_error_codes.h"

namespace ge {
std::unordered_map<std::string, KernelBinInfo> KernelHandle::global_bin_store_;
std::mutex KernelHandle::mtx_;
rtBinHandle KernelHandle::FindKernel(const std::string &bin_handle_name) const {
  std::lock_guard<std::mutex> lock(mtx_);
  auto iter = global_bin_store_.find(bin_handle_name);
  if (iter != global_bin_store_.end()) {
    GELOGI("Find kernel by bin_handle_name: %s", bin_handle_name.c_str());
    return iter->second.bin_handle;
  }
  return nullptr;
}

graphStatus KernelHandle::ClearKernel() {
  std::lock_guard<std::mutex> lock(mtx_);
  for (const auto &local_refer_iter : local_refer_cnt_) {
    auto bin_iter = global_bin_store_.find(local_refer_iter.first);
    GE_ASSERT_TRUE(bin_iter != global_bin_store_.end(),
        "Cannot find bin handle in global bin store, bin_handle_name: %s", local_refer_iter.first.c_str());
    GE_ASSERT_TRUE(bin_iter->second.refer_cnt >= local_refer_iter.second,
        "Global refer cnt: %ld should more than local refer cnt: %ld",
        bin_iter->second.refer_cnt, local_refer_iter.second);
    bin_iter->second.refer_cnt -= local_refer_iter.second;
    if (bin_iter->second.refer_cnt == 0) {
      GE_ASSERT_RT_OK(rtsBinaryUnload(bin_iter->second.bin_handle));
      (void)global_bin_store_.erase(bin_iter);
    }
  }
  return SUCCESS;
}

rtBinHandle KernelHandle::GetOrRegisterKernel(const domi::TaskDef &task_def,
    const OpDescPtr &op_desc, const std::string &bin_handle_name) {
  auto bin_handle = FindKernel(bin_handle_name);
  if (bin_handle != nullptr) {
    return bin_handle;
  }
  GE_ASSERT_SUCCESS(RegisterKernel(task_def, op_desc, bin_handle_name));
  return FindKernel(bin_handle_name);
}
}