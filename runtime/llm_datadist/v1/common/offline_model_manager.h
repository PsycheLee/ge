/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_RUNTIME_LLM_ENGINE_COMMON_OFFLINE_MODEL_MANAGER_H_
#define AIR_RUNTIME_LLM_ENGINE_COMMON_OFFLINE_MODEL_MANAGER_H_

#include <map>
#include <string>
#include <thread>
#include <vector>
#include "ge/ge_api_types.h"
#include "llm_datadist/llm_engine_types.h"
#include "external/ge/ge_ir_build.h"

namespace llm {
class OfflineModelManager {
 public:
  OfflineModelManager(uint64_t cluster_id, std::map<ge::AscendString, ge::AscendString> engine_options);
  ~OfflineModelManager() = default;

  ge::Status LoadModel(uint32_t model_id,
                       const std::vector<ge::ModelBufferData> &model_buffer_datas,
                       const std::map<ge::AscendString, ge::AscendString> &model_options);
  static ge::Status ExecuteModelDistribute(uint64_t model_id,
                                           const std::map<int32_t, std::vector<ge::Tensor>> &device_id_to_inputs,
                                           std::vector<ge::Tensor> &outputs);
 private:
  uint64_t cluster_id_;
  std::map<ge::AscendString, ge::AscendString> engine_options_;
};
}  // namespace llm
#endif  // AIR_RUNTIME_LLM_ENGINE_COMMON_OFFLINE_MODEL_MANAGER_H_
