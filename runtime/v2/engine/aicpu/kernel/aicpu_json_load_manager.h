/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_CXX_RUNTIME_V2_KERNEL_LAUNCH_KERNEL_AICPU_JSON_LOAD_MANAGER_H_
#define AIR_CXX_RUNTIME_V2_KERNEL_LAUNCH_KERNEL_AICPU_JSON_LOAD_MANAGER_H_
 
#include <string>
#include <mutex>
#include "external/ge/ge_api_error_codes.h"
#ifdef ONLY_COMPILE_OPEN_SRC
#include "rts_stub.h"
#else
#include "rts/rts_kernel.h"
#endif
 
namespace gert {
class JsonLoadManger {
public:
  static ge::graphStatus LoadAicpuBinaryFromJson(std::string json_path);
  static rtBinHandle GetAicpuBinaryHandle() {
    return aicpu_bin_handle_;
  }
  static ge::graphStatus LoadTfBinaryFromJson(std::string json_path);
  static rtBinHandle GetTfBinaryHandle() {
    return tf_bin_handle_;
  }
  static ge::graphStatus SetSuportedNewLaunchFlag();

  static bool IsSupportedNewLaunch()
  {
    return is_supported_newlaunch_;
  }
private:
  JsonLoadManger() = default;
  ~JsonLoadManger();
  JsonLoadManger(const JsonLoadManger &) = delete;
  JsonLoadManger(JsonLoadManger &&) = delete;
  JsonLoadManger &operator=(const JsonLoadManger &) = delete;
  JsonLoadManger &operator=(JsonLoadManger &&) = delete;
  static ge::graphStatus loadBinaryFromJson(std::string ops_json_path, rtBinHandle &binHandle);
  static bool has_aicpu_load_;
  static rtBinHandle aicpu_bin_handle_;
  static std::mutex aicpu_bin_mutex_;
  static bool has_tf_load_;
  static rtBinHandle tf_bin_handle_;
  static std::mutex tf_bin_mutex_;
  static bool is_supported_newlaunch_;
  static std::string soc_version_;
  static std::mutex soc_vesion_mutex_;
};
} // namespace gert

#endif // AIR_CXX_RUNTIME_V2_KERNEL_LAUNCH_KERNEL_AICPU_JSON_LOAD_MANAGER_H_