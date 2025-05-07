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
    GE_ASSERT_SUCCESS(user_graph_ctrl->AddGraphInstance());
    ids_to_user_graph_ctrl_[user_graph_id] = std::move(user_graph_ctrl);
  } else {
    GE_ASSERT_SUCCESS(iter->second->AddGraphInstance());
  }
  return SUCCESS;
}

Status UserGraphsManager::BuildGraph(uint32_t user_graph_id, const std::vector<ge::Tensor> &inputs) {
  (void)user_graph_id;
  (void)inputs;
  return SUCCESS;
}

Status UserGraphsManager::RunGraphAsync(uint32_t user_graph_id, std::vector<Tensor> inputs,
                                        RunAsyncCallback callback) {
  UserGraphControl *user_graph_control = nullptr;
  {
    std::lock_guard<std::mutex> locker(user_graph_ctrl_mutex_);
    auto iter = ids_to_user_graph_ctrl_.find(user_graph_id);
    GE_ASSERT_TRUE(iter != ids_to_user_graph_ctrl_.end());
    user_graph_control = iter->second.get();
  }
  GE_ASSERT_NOTNULL(user_graph_control, "Failed to find user graph ctrl of graph[%u], session[]", user_graph_id);
  auto exe_task = std::unique_ptr<UserGraphExecution>(
      new UserGraphExecution(user_graph_id, std::move(inputs), std::move(callback)));
  user_graph_control->RunGraphAsync(std::move(exe_task));
  return SUCCESS;
}

Status UserGraphsManager::Finalize() {
  for (auto iter = ids_to_user_graph_ctrl_.cbegin(); iter != ids_to_user_graph_ctrl_.cend(); ++iter) {
    iter->second->Finalize();
  }
  ids_to_user_graph_ctrl_.clear();
  return SUCCESS;
}

Status UserGraphsManager::RemoveGraph(uint32_t user_graph_id) {
  std::lock_guard<std::mutex> locker(user_graph_ctrl_mutex_);
  auto iter = ids_to_user_graph_ctrl_.find(user_graph_id);
  if (iter == ids_to_user_graph_ctrl_.end()) {
    GELOGE(PARAM_INVALID, "Failed to remove graph %u which is not exist.", user_graph_id);
    return FAILED;
  }
  GE_ASSERT_SUCCESS(iter->second->Finalize());
  ids_to_user_graph_ctrl_.erase(user_graph_id);
  GELOGI("Remove graph %u success.", user_graph_id);
  return SUCCESS;
}

bool UserGraphsManager::IsGraphNeedRebuild(uint32_t user_graph_id) {
  std::lock_guard<std::mutex> locker(user_graph_ctrl_mutex_);
  auto iter = ids_to_user_graph_ctrl_.find(user_graph_id);
  if (iter == ids_to_user_graph_ctrl_.end()) {
    GELOGE(PARAM_INVALID, "Failed to check graph %u need rebuild which is not exist.", user_graph_id);
    return FAILED;
  }
  return iter->second->IsUserGraphNeedRebuild();
}

}  // namespace ge