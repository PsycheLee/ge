/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "user_graphs_manager.h"
#include "common/checker.h"
#include "graph/utils/graph_utils_ex.h"
#include "common/memory/tensor_trans_utils.h"

namespace ge {
Status UserGraphsManager::AddGraph(uint32_t user_graph_id, const Graph &graph, const std::map<std::string, std::string> &options) {
  auto compute_graph = GraphUtilsEx::GetComputeGraph(graph);
  GE_ASSERT_NOTNULL(compute_graph);
  SetLocalOmgContext(domi::GetContext());
  inner_session_.UpdateThreadContext(options);
  std::lock_guard<std::mutex> locker(user_graph_ctrl_mutex_);
  auto iter = ids_to_user_graph_ctrl_.find(user_graph_id);
  if (iter == ids_to_user_graph_ctrl_.end()) {
    auto user_graph_ctrl = MakeUnique<UserGraphControl>(user_graph_id, compute_graph, compile_context_, inner_session_);
    GE_ASSERT_NOTNULL(user_graph_ctrl);
    GE_ASSERT_SUCCESS(user_graph_ctrl->ConstructInputTensors(compute_graph));
    GE_ASSERT_SUCCESS(user_graph_ctrl->AddGraphInstance());
    ids_to_user_graph_ctrl_[user_graph_id] = std::move(user_graph_ctrl);
  } else {
    GE_ASSERT_SUCCESS(iter->second->AddGraphInstance());
  }
  return SUCCESS;
}

Status UserGraphsManager::BuildGraph(uint32_t user_graph_id, const std::vector<ge::Tensor> &inputs) const {
  (void)user_graph_id;
  (void)inputs;
  return SUCCESS;
}

Status UserGraphsManager::RunGraphAsync(uint32_t user_graph_id, const std::vector<Tensor> &inputs,
                                        const RunAsyncCallback &callback) {
  UserGraphControl *user_graph_control = nullptr;
  {
    std::lock_guard<std::mutex> locker(user_graph_ctrl_mutex_);
    auto iter = ids_to_user_graph_ctrl_.find(user_graph_id);
    GE_ASSERT_TRUE(iter != ids_to_user_graph_ctrl_.end());
    user_graph_control = iter->second.get();
  }
  GE_ASSERT_NOTNULL(user_graph_control, "Failed to find user graph ctrl of graph[%u], session[]", user_graph_id);
  auto exe_task = MakeUnique<UserGraphExecution>(user_graph_id, inputs, callback);
  user_graph_control->RunGraphAsync(exe_task);
  return SUCCESS;
}

Status UserGraphsManager::CompileGraph(uint32_t user_graph_id) {
  UserGraphControl *user_graph_control = nullptr;
  {
    std::lock_guard<std::mutex> locker(user_graph_ctrl_mutex_);
    auto iter = ids_to_user_graph_ctrl_.find(user_graph_id);
    GE_ASSERT_TRUE(iter != ids_to_user_graph_ctrl_.end());
    user_graph_control = iter->second.get();
  }
  GE_ASSERT_NOTNULL(user_graph_control, "Failed to find user graph ctrl of graph[%u], session[]", user_graph_id);
  bool is_unknown_input_shape;
  auto inputs = user_graph_control->GetInputTensors(is_unknown_input_shape);
  if (is_unknown_input_shape) {
    GELOGI("CompileGraph dynamic graph %u skip.", user_graph_id);
    return SUCCESS;
  }
  auto exe_task = MakeUnique<UserGraphExecution>(user_graph_id, std::move(inputs), nullptr);
  GE_ASSERT_NOTNULL(exe_task);
  GE_ASSERT_SUCCESS(user_graph_control->CompileGraph(exe_task));
  return SUCCESS;
}

Status UserGraphsManager::GetCompiledGraphSummary(uint32_t user_graph_id, CompiledGraphSummaryPtr &summary) {
  UserGraphControl *user_graph_control = nullptr;
  {
    std::lock_guard<std::mutex> locker(user_graph_ctrl_mutex_);
    auto iter = ids_to_user_graph_ctrl_.find(user_graph_id);
    GE_ASSERT_TRUE(iter != ids_to_user_graph_ctrl_.end());
    user_graph_control = iter->second.get();
  }
  GE_ASSERT_NOTNULL(user_graph_control, "Failed to find user graph ctrl of graph[%u], session[]", user_graph_id);
  bool is_unknown_input_shape;
  auto inputs = user_graph_control->GetInputTensors(is_unknown_input_shape);
  if (is_unknown_input_shape) {
    GELOGI("dynamic graph %u skip.", user_graph_id);
    return SUCCESS;
  }
  auto exe_task = MakeUnique<UserGraphExecution>(user_graph_id, std::move(inputs), nullptr);
  GE_ASSERT_NOTNULL(exe_task);
  summary = user_graph_control->GetCompiledGraphSummary(exe_task);
  return SUCCESS;
}

Status UserGraphsManager::LoadGraph(const uint32_t user_graph_id, const std::map<AscendString, AscendString> &options,
                                    void *stream) {
    UserGraphControl *user_graph_control = nullptr;
    {
      std::lock_guard<std::mutex> locker(user_graph_ctrl_mutex_);
      auto iter = ids_to_user_graph_ctrl_.find(user_graph_id);
      GE_ASSERT_TRUE(iter != ids_to_user_graph_ctrl_.end());
      user_graph_control = iter->second.get();
    }
    GE_ASSERT_NOTNULL(user_graph_control, "Failed to find user graph ctrl of graph[%u], session[]", user_graph_id);
    bool is_unknown_input_shape;
    auto inputs = user_graph_control->GetInputTensors(is_unknown_input_shape);
    if (is_unknown_input_shape) {
      GELOGI("CompileGraph dynamic graph %u skip.", user_graph_id);
      user_graph_control->SetLoadOptions(options);
      return SUCCESS;
    }
    auto exe_task = MakeUnique<UserGraphExecution>(user_graph_id, std::move(inputs), nullptr);
    GE_ASSERT_NOTNULL(exe_task);
    exe_task->stream = stream;
    exe_task->load_options = options;
    GE_ASSERT_SUCCESS(user_graph_control->LoadGraph(exe_task));
    return SUCCESS;
}

Status UserGraphsManager::ExecuteGraphWithStreamAsync(uint32_t user_graph_id, void *stream, 
                                                      const std::vector<gert::Tensor> &inputs,
                                                      std::vector<gert::Tensor> &outputs) {
  UserGraphControl *user_graph_control = nullptr;
  {
    std::lock_guard<std::mutex> locker(user_graph_ctrl_mutex_);
    auto iter = ids_to_user_graph_ctrl_.find(user_graph_id);
    GE_ASSERT_TRUE(iter != ids_to_user_graph_ctrl_.end());
    user_graph_control = iter->second.get();
  }
  GE_ASSERT_NOTNULL(user_graph_control, "Failed to find user graph ctrl of graph[%u], session[]", user_graph_id);
  std::vector<Tensor> jit_inputs;
  GE_ASSERT_SUCCESS(TensorTransUtils::TransRtTensorToTensor(inputs, jit_inputs, true));
  auto exe_task = MakeUnique<UserGraphExecution>(user_graph_id, std::move(jit_inputs), nullptr);
  GE_ASSERT_NOTNULL(exe_task);
  exe_task->stream = stream;
  exe_task->rt_outputs = &outputs;
  exe_task->load_options = user_graph_control->GetLoadOptions();
  GE_ASSERT_SUCCESS(user_graph_control->ExecuteGraphWithStreamAsync(exe_task));
  return SUCCESS;
}

Status UserGraphsManager::Finalize() {
  ids_to_user_graph_ctrl_.clear();
  return SUCCESS;
}

Status UserGraphsManager::RemoveGraph(uint32_t user_graph_id) {
  std::lock_guard<std::mutex> locker(user_graph_ctrl_mutex_);
  auto iter = ids_to_user_graph_ctrl_.find(user_graph_id);
  if (iter == ids_to_user_graph_ctrl_.end()) {
    GELOGE(PARAM_INVALID, "Failed to remove graph %u which does not exist.", user_graph_id);
    return FAILED;
  }
  GE_ASSERT_SUCCESS(iter->second->Finalize());
  (void)ids_to_user_graph_ctrl_.erase(user_graph_id);
  GELOGI("Remove graph %u success.", user_graph_id);
  return SUCCESS;
}

bool UserGraphsManager::IsGraphNeedRebuild(uint32_t user_graph_id) {
  std::lock_guard<std::mutex> locker(user_graph_ctrl_mutex_);
  auto iter = ids_to_user_graph_ctrl_.find(user_graph_id);
  if (iter == ids_to_user_graph_ctrl_.end()) {
    REPORT_INNER_ERROR("E19999", "Graph:%u does not exist, check rebuild invalid", user_graph_id);
    GELOGE(PARAM_INVALID, "Graph %u need rebuild when does not exist.", user_graph_id);
    return true;
  }
  return iter->second->IsUserGraphNeedRebuild();
}

}  // namespace ge