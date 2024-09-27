/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "common/offline_model_manager.h"
#include "common/flow_graph_manager.h"
#include "ge/ge_api_error_codes.h"
#include "graph/ge_local_context.h"

namespace llm {
OfflineModelManager::OfflineModelManager(uint64_t cluster_id,
                                         std::map<ge::AscendString, ge::AscendString> engine_options)
    : cluster_id_(cluster_id), engine_options_(std::move(engine_options)) {}

ge::Status OfflineModelManager::LoadModel(
    uint32_t model_id,
    const std::vector<ge::ModelBufferData> &model_buffer_datas,
    const std::map<ge::AscendString, ge::AscendString> &model_options) {
  FlowGraphManager flow_graph_manager(cluster_id_);
  flow_graph_manager.SetCacheEngineMode(true);
  std::map<ge::AscendString, std::vector<ge::ModelBufferData>> model_defines;
  model_defines[LLM_MODEL_TYPE_INFERENCE] = model_buffer_datas;
  const auto exist_input_shapes = model_options.count(LLM_OPTION_MODEL_INPUTS_SHAPES);
  const auto exist_input_dtypes = model_options.count(LLM_OPTION_MODEL_INPUTS_DTYPES);
  GE_ASSERT_TRUE(exist_input_shapes == exist_input_dtypes,
                 "%s exist = %zu, while %s exist = %zu",
                 LLM_OPTION_MODEL_INPUTS_SHAPES, exist_input_shapes,
                 LLM_OPTION_MODEL_INPUTS_DTYPES, exist_input_dtypes);
  if (exist_input_shapes == 0U) {
    flow_graph_manager.SetParseModelIo(false);
  }
  GE_CHK_STATUS_RET(flow_graph_manager.PrepareFlowGraphInfo({model_defines}, {model_options}, engine_options_),
                    "Failed to convert to flow model om");
  const auto &om_paths = flow_graph_manager.GetInferenceModelOmPath(0U);
  GE_ASSERT_TRUE(om_paths.size() == 1U, "expect 1 om_path, but got %zu", om_paths.size());
  const auto graph_id = model_id;
  const auto ret = GeApi::GetInstance().LoadGraph(graph_id, model_options, om_paths.front());
  GE_CHK_STATUS_RET(ret, "Failed to load model");
  GELOGI("[Load][Model] success, model_id = %u", model_id);
  return ge::SUCCESS;
}

ge::Status OfflineModelManager::ExecuteModelDistribute(
    uint64_t model_id,
    const std::map<int32_t, std::vector<ge::Tensor>> &device_id_to_inputs,
    std::vector<ge::Tensor> &outputs) {
  std::map<int32_t, std::vector<ge::Tensor>> device_id_to_outputs;
  auto ret = GeApi::GetInstance().RunGraphDistribute(model_id, device_id_to_inputs, device_id_to_outputs);
  GE_CHK_STATUS_RET(ret, "Failed to invoke RunGraphDistribute");
  outputs = std::move(device_id_to_outputs.begin()->second);
  return ge::SUCCESS;
}
}  // namespace
