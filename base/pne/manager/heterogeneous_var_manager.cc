/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "pne/manager/heterogeneous_var_manager.h"
#include "framework/common/types.h"
#include "framework/common/util.h"
#include "graph/utils/tensor_adapter.h"
#include "graph/debug/ge_attr_define.h"

namespace ge {
namespace {
constexpr int32_t kVarStateCompiled = 1;
}  // namespace
std::map<uint64_t, std::shared_ptr<HeterogeneousVarManager>> HeterogeneousVarManager::var_manager_map_;
std::mutex HeterogeneousVarManager::mu_;

Status HeterogeneousVarManager::Initialize(const uint64_t session_id) {
  const std::lock_guard<std::mutex> lk(mu_);
  auto &instance = var_manager_map_[session_id];
  if (instance == nullptr) {
    instance = MakeShared<HeterogeneousVarManager>();
  }
  GE_CHECK_NOTNULL(instance, ", failed to create HeterogeneousVarManager");
  return SUCCESS;
}

void HeterogeneousVarManager::Finalize(const uint64_t session_id) {
  const std::lock_guard<std::mutex> lk(mu_);
  (void) var_manager_map_.erase(session_id);
}

std::shared_ptr<HeterogeneousVarManager> HeterogeneousVarManager::GetInstance(const uint64_t session_id) {
  const std::lock_guard<std::mutex> lk(mu_);
  return var_manager_map_[session_id];
}

void HeterogeneousVarManager::SetInitGraphNode(const GraphNodePtr &graph_node) {
  init_graph_states_[graph_node->GetGraphId()].graph_node = graph_node;
  ordered_init_graph_ids_.emplace_back(graph_node->GetGraphId());
  GELOGI("Init graph node cached, id = %u", graph_node->GetGraphId());
}

void HeterogeneousVarManager::RemoveInitGraphNode(const GraphId graph_id) {
  (void)init_graph_states_.erase(graph_id);
  (void)ordered_init_graph_ids_.erase(
      std::remove(ordered_init_graph_ids_.begin(), ordered_init_graph_ids_.end(), graph_id),
      ordered_init_graph_ids_.cend());
  GELOGI("Remove graph node, id = %u", graph_id);
}

std::vector<GraphNodePtr> HeterogeneousVarManager::GetInitGraphNodes() const {
  std::vector<GraphNodePtr> ret;
  for (const auto &graph_id : ordered_init_graph_ids_) {
    ret.emplace_back(init_graph_states_.at(graph_id).graph_node);
  }
  return ret;
}

bool HeterogeneousVarManager::IsSuspended(const uint32_t graph_id) const {
  return init_graph_states_.count(graph_id) > 0U;
}

Status HeterogeneousVarManager::RecordInitOp(const uint32_t graph_id, const std::vector<GeTensor> &inputs) {
  auto &init_graph_state = init_graph_states_[graph_id];
  HeterogeneousVarManager::InitVarOperation operation{};
  operation.graph_id = graph_id;
  operation.inputs = inputs;
  for (size_t i = 0U; i < inputs.size(); ++i) {
    auto &recorded_input = operation.inputs[i];
    recorded_input.MutableData().clear();  // force copy, owning tensor data
    GE_CHK_GRAPH_STATUS_RET(recorded_input.SetData(inputs[i].GetData()));
  }

  for (auto &partial_model : init_graph_state.partial_models) {
    InitVarOperation partial_init_op{};
    GE_CHK_STATUS_RET_NOLOG(GetPartialModelInput(partial_model, operation.inputs, partial_init_op.inputs));
    partial_model.pending_init_operations.emplace_back(partial_init_op);
  }
  init_graph_state.pending_init_operations.emplace_back(std::move(operation));
  GELOGI("Init operation recorded, graph id = %u, num_inputs = %zu", graph_id, inputs.size());
  return SUCCESS;
}

void HeterogeneousVarManager::UpdateVarDeployments(const std::map<std::string, DeploymentInfo> &var_deployments) {
  for (const auto &var_name_and_deployment : var_deployments) {
    auto &var_deployment = var_deployments_[var_name_and_deployment.first];
    var_deployment.state = kVarStateCompiled;
    var_deployment.deployment_info = var_name_and_deployment.second;
    GELOGD("The state of variable [%s] transferred to COMPILED", var_name_and_deployment.first.c_str());
  }
}

Status HeterogeneousVarManager::RegisterInitModel(const FlowModelPtr &flow_model,
                                                  const std::vector<size_t> &data_indices,
                                                  const bool is_last) {
  const auto &root_graph = flow_model->GetRootGraph();
  GE_CHECK_NOTNULL(root_graph);
  const auto graph_id = root_graph->GetGraphID();
  GE_CHK_BOOL_RET_STATUS(!flow_model->GetSubmodels().empty(),
                         PARAM_INVALID,
                         "submodel is empty, graph_id = %u",
                         graph_id);
  auto &init_graph_state = init_graph_states_[graph_id];
  auto &partial_models = init_graph_state.partial_models;
  PartialModel partial_model{};
  partial_model.model_id = UINT32_MAX;
  partial_model.flow_model = flow_model;
  partial_model.input_indices = data_indices;
  init_graph_state.is_completed = is_last;
  for (const auto &pending_init_op : init_graph_state.pending_init_operations) {
    InitVarOperation partial_init_op;
    GE_CHK_STATUS_RET(GetPartialModelInput(partial_model, pending_init_op.inputs, partial_init_op.inputs),
                      "Failed to get partial model input");
    partial_model.pending_init_operations.emplace_back(std::move(partial_init_op));
  }
  partial_models.emplace_back(std::move(partial_model));
  GELOGI("Suspended model initialized, graph_id = %u, is_last = %d", graph_id, static_cast<int32_t>(is_last));
  return SUCCESS;
}

Status HeterogeneousVarManager::LoadPendingModels(const HeterogeneousVarManager::LoadModelFunc &load_model_func) {
  for (auto &graph_id_and_init_state : init_graph_states_) {
    const uint32_t graph_id = graph_id_and_init_state.first;
    auto &partial_models = graph_id_and_init_state.second.partial_models;
    const auto &graph_node = graph_id_and_init_state.second.graph_node;
    GE_CHECK_NOTNULL(graph_node);
    const auto &orig_flow_model = graph_node->GetFlowModel();
    for (auto &partial_model : partial_models) {
      if (partial_model.model_id == UINT32_MAX) {
        GELOGD("Load pending model, graph_id = %u", graph_id);
        graph_node->SetFlowModel(partial_model.flow_model);
        GE_CHK_STATUS_RET(load_model_func(partial_model.flow_model, graph_node),
                          "Failed to load model");
        partial_model.model_id = partial_model.flow_model->GetModelId();
        GELOGD("Pending model loaded, graph_id = %u, model_id = %u", graph_id, partial_model.model_id);
      }
    }
    graph_node->SetFlowModel(orig_flow_model);
  }
  return SUCCESS;
}

Status HeterogeneousVarManager::ExecutePendingInitOps(const ExecModelFunc &execute_model_func) {
  for (auto &graph_id_and_init_state : init_graph_states_) {
    const uint32_t graph_id = graph_id_and_init_state.first;
    auto &init_graph_state = graph_id_and_init_state.second;
    GE_CHK_STATUS_RET(ExecutePendingInitOps(graph_id, init_graph_state, execute_model_func),
                      "Failed to execute pending init ops, graph_id = %u",
                      graph_id);
  }
  return SUCCESS;
}

Status HeterogeneousVarManager::ExecutePendingInitOps(
    const uint32_t graph_id,
    InitGraphState &init_graph_state,
    const HeterogeneousVarManager::ExecModelFunc &execute_model_func) {
  const auto &graph_node = init_graph_state.graph_node;
  GE_CHECK_NOTNULL(graph_node, ", graph node is null, graph id = %u", graph_id);
  const auto &orig_flow_model = graph_node->GetFlowModel();
  auto &partial_models = init_graph_state.partial_models;
  for (auto &partial_model : partial_models) {
    GE_CHK_BOOL_RET_STATUS(partial_model.model_id != UINT32_MAX, INTERNAL_ERROR, "Partial model not loaded yet");
    graph_node->SetFlowModel(partial_model.flow_model);
    for (auto &init_op : partial_model.pending_init_operations) {
      GE_CHK_STATUS_RET(execute_model_func(graph_node, init_op.inputs),
                        "Failed to execute model, graph_id = %u, model_id = %u", graph_id, partial_model.model_id);
      GELOGD("Pending model executed, graph_id = %u, model_id = %u", graph_id, partial_model.model_id);
      init_op.inputs.clear();
    }
    partial_model.pending_init_operations.clear();
  }
  graph_node->SetFlowModel(orig_flow_model);
  GELOGI("Pending init operation executed successfully, graph_id = %u", graph_id);
  if (init_graph_state.is_completed) {
    init_graph_state.pending_init_operations.clear();
  }
  return SUCCESS;
}

Status HeterogeneousVarManager::GetPartialModelInput(const HeterogeneousVarManager::PartialModel &partial_model,
                                                     const std::vector<GeTensor> &inputs,
                                                     std::vector<GeTensor> &partial_inputs) {
  for (const auto &input_index : partial_model.input_indices) {
    GE_CHK_BOOL_RET_STATUS(input_index < inputs.size(),
                           PARAM_INVALID,
                           "input out of range, model_id = %u, index = %zu, total input size = %zu",
                           partial_model.model_id, input_index, inputs.size());
    partial_inputs.emplace_back(inputs[input_index]);
  }
  return SUCCESS;
}

const HeterogeneousVarManager::DeploymentInfo *HeterogeneousVarManager::GetVarDeployment(
    const std::string &var_name) const {
  const decltype(var_deployments_)::const_iterator it = var_deployments_.find(var_name);
  if (it == var_deployments_.cend()) {
    return nullptr;
  }
  return &it->second.deployment_info;
}

Status HeterogeneousVarManager::UnloadGraph(const uint32_t graph_id, const UnloadModelFunc &unload_model_func) {
  const Status ret = UnloadPartialModels(graph_id, unload_model_func);
  (void) init_graph_states_.erase(graph_id);
  const auto &it = std::find(ordered_init_graph_ids_.cbegin(), ordered_init_graph_ids_.cend(), graph_id);
  GE_CHK_BOOL_RET_STATUS(it != ordered_init_graph_ids_.cend(), INTERNAL_ERROR, "graph id not found");
  (void) ordered_init_graph_ids_.erase(it);
  return ret;
}

Status HeterogeneousVarManager::UnloadPartialModels(
    const uint32_t graph_id,
    const HeterogeneousVarManager::UnloadModelFunc &unload_model_func) {
  Status ret = SUCCESS;
  for (const auto &partial_model : init_graph_states_[graph_id].partial_models) {
    if (unload_model_func(partial_model.flow_model, graph_id) != SUCCESS) {
      ret = FAILED;
      GELOGW("Failed to unload model, model_id = %u, graph_id = %u", partial_model.flow_model->GetModelId(), graph_id);
    } else {
      GELOGI("unload model successfully, model_id = %u, graph_id = %u",
             partial_model.flow_model->GetModelId(),
             graph_id);
      partial_model.flow_model->SetModelId(UINT32_MAX);
    }
  }
  return ret;
}
}  // namespace ge
