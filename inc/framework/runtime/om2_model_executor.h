/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_CXX_RUNTIME_V2_CORE_OM2_MODEL_EXECUTOR_H_
#define AIR_CXX_RUNTIME_V2_CORE_OM2_MODEL_EXECUTOR_H_
#include "common/ge_visibility.h"
#include "runtime/rts/rts_stream.h"

namespace gert {
class VISIBILITY_EXPORT Om2ModelExecutor {
 public:
  explicit Om2ModelExecutor(const std::string &archive_path)
      : archive_path_(archive_path), lib_name_{}, dll_handle_(nullptr), om2_container_handle_(nullptr) {}
  Om2ModelExecutor(const Om2ModelExecutor &) = delete;
  Om2ModelExecutor(Om2ModelExecutor &&) = delete;
  Om2ModelExecutor &operator=(const Om2ModelExecutor &) = delete;
  Om2ModelExecutor &operator=(Om2ModelExecutor &&) = delete;
  ge::graphStatus Initialize();
  ge::graphStatus Load();
  ge::graphStatus Execute(void *const stream, Tensor **inputs, size_t input_num, Tensor **outputs, size_t output_num);
  ~Om2ModelExecutor();

 private:
  ge::graphStatus PrepareLib();
  ge::graphStatus LoadLib();
  void UnloadLib();
  std::string archive_path_;
  std::string lib_name_;
  std::string ws_dir_;
  void *dll_handle_;
  void *om2_container_handle_;
};
}  // namespace gert

#endif  // AIR_CXX_RUNTIME_V2_CORE_OM2_MODEL_EXECUTOR_H_
