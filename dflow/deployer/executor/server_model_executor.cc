/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "executor/server_model_executor.h"
#include "graph/load/graph_loader.h"
#include "deploy/resource/model_load_planner.h"
#include "graph/ge_local_context.h"

namespace ge {
ServerModelExecutor::ServerModelExecutor() {}

ServerModelExecutor::~ServerModelExecutor() {}

Status ServerModelExecutor::SetExecRankMapOption(const std::vector<uint64_t> &inputs,
                                                 const std::vector<uint64_t> &outputs) const {
  std::vector<EventNode> event_nodes;
  for (const uint64_t &input : inputs) {
    GE_CHK_BOOL_RET_STATUS(input != 0UL, PARAM_INVALID, "[Check][Input] failed, input is null.");
    const auto event_node = static_cast<const EventNode *>(ValueToPtr(input));
    event_nodes.emplace_back(*event_node);
  }
  for (const uint64_t &output : outputs) {
    GE_CHK_BOOL_RET_STATUS(output != 0UL, PARAM_INVALID, "[Check][Output] failed, input is null.");
    const auto event_node = static_cast<const EventNode *>(ValueToPtr(output));
    event_nodes.emplace_back(*event_node);
  }
  if (event_nodes.empty()) {
    return SUCCESS;
  }
  const auto rank_map_json_str = HcomExecUtils::ToJson(event_nodes);
  GE_CHK_BOOL_RET_STATUS(!rank_map_json_str.empty(), FAILED,
                         "[To][Json] failed, inputs size = %zu, outputs size = %zu.",
                         inputs.size(), outputs.size());
  std::map<std::string, std::string> graph_options = GetThreadLocalContext().GetAllGraphOptions();
  graph_options[OPTION_EXEC_RANK_MAP] = rank_map_json_str;
  GetThreadLocalContext().SetGraphOption(graph_options);
  GELOGI("Update option key = %s, rank_map = %s.", OPTION_EXEC_RANK_MAP, rank_map_json_str.c_str());
  return SUCCESS;
}

Status ServerModelExecutor::LoadModel(const GeRootModelPtr &root_model, int32_t load_mode, uint32_t &model_id) {
  GE_CHK_RT_RET(rtGetDevice(&device_id_));
  GE_CHK_STATUS_RET_NOLOG(DoLoadModel(root_model, load_mode));
  model_id = model_id_;
  return SUCCESS;
}

void ServerModelExecutor::UnloadModel() const {
  GE_CHK_STATUS(GraphLoader::UnloadModel(model_id_));
  GELOGI("Unload model successfully, model_id = %u", model_id_);
}

Status ServerModelExecutor::DoLoadModelOnline(const shared_ptr<GeRootModel> &root_model) {
  auto graph_node = MakeShared<GraphNode>(0U);
  GE_CHECK_NOTNULL(graph_node);
  graph_node->SetAsync(true);
  GE_CHK_STATUS_RET(GraphLoader::LoadModelOnline(model_id_,
                                                 root_model,
                                                 graph_node,
                                                 device_id_,
                                                 ErrorManager::GetInstance().GetErrorManagerContext(),
                                                 std::numeric_limits<int64_t>::max()),
                    "Failed to load model");
  return SUCCESS;
}

Status ServerModelExecutor::DoLoadModel(const shared_ptr<GeRootModel> &root_model, int32_t load_mode) {
  if (load_mode == static_cast<int32_t>(DeployPlan::LoadMode::kLoadOnline)) {
    GE_CHK_STATUS_RET_NOLOG(DoLoadModelOnline(root_model));
  } else {
    GELOGE(FAILED, "Load mode[%d] is not supported.", load_mode);
    return FAILED;
  }
  return SUCCESS;
}
}  // namespace ge
