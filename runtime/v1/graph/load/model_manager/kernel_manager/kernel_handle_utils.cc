/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "kernel_handle_utils.h"
#include "common/checker.h"

namespace ge {
rtFuncHandle KernelHandleUtils::GetFuncHandle(const rtBinHandle &bin_handle, const std::string &kernel_name) {
  GE_ASSERT_NOTNULL(bin_handle);
  rtFuncHandle func_handle;
  GE_ASSERT_RT_OK(rtsFuncGetByName(bin_handle, kernel_name.c_str(), &func_handle),
      "Get func handle of node: %s failed.", kernel_name.c_str());
  GELOGI("Get func from bin handle by kernel name: %s.", kernel_name.c_str());
  return func_handle;
}
rtFuncHandle KernelHandleUtils::GetFuncHandle(const rtBinHandle &bin_handle, const uint64_t &tiling_key) {
  GE_ASSERT_NOTNULL(bin_handle);
  rtFuncHandle func_handle;
  GE_ASSERT_RT_OK(rtsFuncGetByEntry(bin_handle, tiling_key, &func_handle),
      "Get func handle by entry: %lu failed.", tiling_key);
  GELOGI("Get func from bin handle by entry: %llu.", tiling_key);
  return func_handle;
}

rtFuncHandle KernelHandleUtils::GetFuncHandle(const rtBinHandle &bin_handle,
    const std::string &op_type, const std::string &func_name) {
  GE_ASSERT_NOTNULL(bin_handle);
  rtFuncHandle func_handle;
  GE_ASSERT_RT_OK(rtsRegisterCpuFunc(bin_handle, func_name.c_str(),
      op_type.c_str(), &func_handle), "Get func handle by kernel name:%s and func name: %s failed",
      op_type.c_str(), func_name.c_str());
  GELOGI("Get func from bin handle by op type: %s, func name: %s.", op_type.c_str(), func_name.c_str());
  return func_handle;
}
}