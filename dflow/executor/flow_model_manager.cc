/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/
#include "flow_model_manager.h"
#include "exec_runtime/execution_runtime.h"
#include "graph/ge_global_options.h"
#include "common/file_constant_utils.h"
#include "dflow/base/model/flow_model_om_loader.h"

namespace ge {
namespace {
void UpdateDeployMode() {
  auto &global_options_mutex = GetGlobalOptionsMutex();
  const std::lock_guard<std::mutex> lock(global_options_mutex);
  auto &global_options = GetMutableGlobalOptions();
  std::string deploy_mode;
  (void)GetThreadLocalContext().GetOption(OPTION_EXEC_MODEL_DEPLOY_MODE, deploy_mode);
  std::string dev_list;
  (void)GetThreadLocalContext().GetOption(OPTION_EXEC_MODEL_DEPLOY_DEVICELIST, dev_list);
  if (!deploy_mode.empty()) {
    global_options[OPTION_EXEC_MODEL_DEPLOY_MODE] = deploy_mode;
  }
  if (!dev_list.empty()) {
    global_options[OPTION_EXEC_MODEL_DEPLOY_DEVICELIST] = dev_list;
  }
}
}  // namespace
FlowModelManager &FlowModelManager::GetInstance() {
  static FlowModelManager instance;
  return instance;
}

Status FlowModelManager::LoadAsHeterogeneousModel(uint32_t model_id, const FlowModelPtr &flow_model,
                                                  const OmeContext &ome_context) {
  auto *const execution_runtime = ExecutionRuntime::GetInstance();
  GE_CHECK_NOTNULL(execution_runtime);
  auto &model_deployer = execution_runtime->GetModelDeployer();
  DeployResult deploy_result;
  GE_CHK_STATUS_RET_NOLOG(model_deployer.DeployModel(flow_model, deploy_result));
  auto executor = MakeShared<HeterogeneousModelExecutor>(flow_model, deploy_result);
  GE_CHECK_NOTNULL(executor);
  executor->SetModelId(model_id);
  executor->SetOmeContext(ome_context);
  GE_CHK_STATUS_RET_NOLOG(executor->Initialize());

  const std::lock_guard<std::mutex> lk(map_mutex_);
  (void)heterogeneous_model_map_.emplace(model_id, std::move(executor));
  return SUCCESS;
}

Status FlowModelManager::LoadFlowModel(uint32_t &model_id, const FlowModelPtr &flow_model,
                                       const GraphNodePtr &graph_node) {
  GenModelId(model_id);
  GELOGD("Generate new model_id:%u", model_id);

  domi::GetContext().is_online_model = true;
  const OmeContext &ome_context = graph_node->GetOmeContext();
  LoadAsHeterogeneousModel(model_id, flow_model, ome_context);
  return SUCCESS;
}

Status FlowModelManager::LoadFlowModelOffline(const ModelData &model, uint32_t &model_id, uint64_t session_id,
                                              uint32_t graph_id) {
  domi::GetContext().is_online_model = false;
  GenModelId(model_id);
  GE_CHK_BOOL_RET_STATUS(session_id != INVALID_SESSION_ID, FAILED, "Session id can not be invalid value.");
  GE_CHK_BOOL_RET_STATUS(graph_id != INVALID_GRAPH_ID, FAILED, "Graph id can not be invalid value.");
  // 1.load flow model
  FlowModelPtr flow_model;
  GE_CHK_STATUS_RET_NOLOG(FlowModelOmLoader::LoadToFlowModel(model, flow_model));
  GE_CHECK_NOTNULL(flow_model);
  GELOGI("Set graph id:%u to model map, model_id: %u.", graph_id, model_id);
  // 2.recover fileconstant
  std::string file_constant_weight_dir;
  GE_ASSERT_SUCCESS(FileConstantUtils::GetExternalWeightDirFromOmPath(model.om_path, file_constant_weight_dir));
  GE_CHK_STATUS_RET(FlowModelOmLoader::AssignConstantVarMem(flow_model, file_constant_weight_dir, session_id, graph_id),
                    "Failed to assign constant mem for flow model, model id:%u", model_id);
  const OmeContext ome_context;
  flow_model->SetModelId(model_id);

  // 3.update deploy mode
  UpdateDeployMode();

  // 4.load as heterogeneous model
  const auto ret = LoadAsHeterogeneousModel(model_id, flow_model, ome_context);
  GE_CHK_STATUS_RET(ret, "Parse model %u fail.", model_id);
  GELOGI("Parse model %u success.", model_id);
  return SUCCESS;
}

Status FlowModelManager::ExecuteFlowModel(GraphId graph_id, uint32_t model_id, const std::vector<GeTensor> &inputs,
                                          std::vector<GeTensor> &outputs) {
  const auto executor = GetHeterogeneousModelExecutor(model_id);
  GE_CHECK_NOTNULL(executor);
  return executor->Execute(graph_id, inputs, outputs);
}

Status FlowModelManager::ExecuteFlowModel(GraphId graph_id, uint32_t model_id,
                                          const std::map<int32_t, std::vector<Tensor>> &device_to_inputs,
                                          std::map<int32_t, std::vector<Tensor>> &device_to_outputs) {
  const auto executor = GetHeterogeneousModelExecutor(model_id);
  GE_CHECK_NOTNULL(executor);
  return executor->Execute(graph_id, device_to_inputs, device_to_outputs);
}

FlowModelPtr FlowModelManager::GetFlowModelByModelId(uint32_t model_id) {
  const std::lock_guard<std::mutex> lk(map_mutex_);
  const auto iter = heterogeneous_model_map_.find(model_id);
  if ((iter == heterogeneous_model_map_.cend()) || (iter->second == nullptr)) {
    GELOGW("Can not get valid flow model.");
    return nullptr;
  }
  return iter->second->GetFlowModel();
}

bool FlowModelManager::IsLoadedByFlowModel(uint32_t model_id) {
  const std::lock_guard<std::mutex> lk(map_mutex_);
  return heterogeneous_model_map_.find(model_id) != heterogeneous_model_map_.cend();
}

Status FlowModelManager::Start(uint32_t model_id) {
  const auto &heterogeneous_model = GetHeterogeneousModelExecutor(model_id);
  GE_ASSERT_NOTNULL(heterogeneous_model, "heterogeneous model %u is not loaded.", model_id);

  GE_CHK_STATUS_RET_NOLOG(heterogeneous_model->ModelRunStart());
  GELOGI("Start heterogeneous model %u success.", model_id);
  return SUCCESS;
}

Status FlowModelManager::Unload(uint32_t model_id) {
  const auto executor = GetHeterogeneousModelExecutor(model_id);
  if (executor == nullptr) {
    GELOGW("heterogeneous model %u is not loaded, no need unload.", model_id);
    return SUCCESS;
  }
  GE_CHK_STATUS_RET_NOLOG(executor->ModelRunStop());
  auto *const execution_runtime = ExecutionRuntime::GetInstance();
  GE_ASSERT_NOTNULL(execution_runtime);

  const auto deployed_model_id = executor->GetDeployedModelId();
  {
    // minimize lock time
    const std::lock_guard<std::mutex> lk(map_mutex_);
    (void)heterogeneous_model_map_.erase(model_id);
  }

  (void)execution_runtime->GetModelDeployer().Undeploy(deployed_model_id);
  return SUCCESS;
}

std::shared_ptr<HeterogeneousModelExecutor> FlowModelManager::GetHeterogeneousModelExecutor(uint32_t model_id) {
  const std::lock_guard<std::mutex> lk(map_mutex_);
  const auto it = heterogeneous_model_map_.find(model_id);
  if (it == heterogeneous_model_map_.end()) {
    return nullptr;
  }
  return it->second;
}

void FlowModelManager::GenModelId(uint32_t &id) {
  const std::lock_guard<std::mutex> lk(map_mutex_);
  ++max_model_id_;
  id = max_model_id_;
}
}  // namespace ge