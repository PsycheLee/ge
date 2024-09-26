/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "runtime/deploy/local_model_deployer.h"
#include "exec_runtime/execution_runtime.h"
#include "graph/load/model_manager/model_manager.h"
#include "runtime/deploy/local_exchange_deployer.h"
#include "runtime/dev.h"

namespace ge {
Status LocalModelDeployer::Finalize() {
  GELOGI("Finalizing LocalModelDeployer.");
  for (auto &it : deployed_models_) {
    GELOGI("Unload model: %u", it.first);
    (void)UndeployModel(it.second);
  }
  deployed_models_.clear();
  GELOGI("LocalModelDeployer finalized successfully.");
  return SUCCESS;
}

bool LocalModelDeployer::EverDeployedModel() const {
  return ever_deployed_model_;
}

Status LocalModelDeployer::DeployModel(const FlowModelPtr &flow_model,
                                       const std::vector<uint32_t> &input_queue_ids,
                                       const std::vector<uint32_t> &output_queue_ids,
                                       DeployResult &deploy_result) {
  (void)input_queue_ids;
  (void)output_queue_ids;
  GE_CHECK_NOTNULL(flow_model);
  ever_deployed_model_.store(true);
  if (flow_model->GetSubmodels().size() != 1U) {
    GELOGE(PARAM_INVALID, "Only support one model, but got %zu", flow_model->GetSubmodels().size());
    return PARAM_INVALID;
  }
  // 1. build deploy plan
  auto &ge_root_model = flow_model->GetSubmodels().begin()->second;
  DeployPlanner planner(ge_root_model);
  DeployPlan deploy_plan;
  GE_CHK_STATUS_RET(planner.BuildPlan(deploy_plan), "Failed to build DeployPlan.");

  // it'll take 136 years to exhaust model id if load one model per second
  deploy_result.model_id = model_id_gen_++;
  GE_CHECK_LE(deploy_result.model_id, UINT32_MAX - 1U);

  // 2. build exchange(create queues, bind queues)
  int32_t device_id = 0;
  GE_CHK_RT_RET(rtGetDevice(&device_id));
  const auto execution_runtime = ExecutionRuntime::GetInstance();
  GE_CHECK_NOTNULL(execution_runtime);
  auto &exchange_service = execution_runtime->GetExchangeService();
  LocalExchangeDeployer ex_deployer(&exchange_service, &deploy_plan, device_id);
  DeployedModel deployed_model;
  GE_CHK_STATUS_RET(ex_deployer.DeployModelExchange(deployed_model.deployed_exchange),
                    "Failed to deploy model exchange");
  for (auto queue_id : deployed_model.deployed_exchange.GetInputQueueIds()) {
    DeployQueueAttr queue_attr = {};
    queue_attr.queue_id = queue_id;
    queue_attr.device_id = device_id;
    queue_attr.device_type = static_cast<int32_t>(CPU);
    deploy_result.input_queue_attrs.emplace_back(queue_attr);
  }

  for (auto queue_id : deployed_model.deployed_exchange.GetOutputQueueIds()) {
    DeployQueueAttr queue_attr = {};
    queue_attr.queue_id = queue_id;
    queue_attr.device_id = device_id;
    queue_attr.device_type = static_cast<int32_t>(CPU);
    deploy_result.output_queue_attrs.emplace_back(queue_attr);
  }
  GE_DISMISSABLE_GUARD(deployed_model, [&]() {
    (void)UndeployModel(deployed_model);
  });

  // 3. deploy submodels
  GE_CHK_STATUS_RET(LoadSubmodels(deploy_plan, deployed_model), "Failed to deploy model.");

  // 4. record DeployInfo
  const std::lock_guard<std::mutex> lk(mu_);
  (void)deployed_models_.emplace(deploy_result.model_id, std::move(deployed_model));
  GE_DISMISS_GUARD(deployed_model);
  return SUCCESS;
}

Status LocalModelDeployer::Undeploy(const uint32_t model_id) {
  const std::lock_guard<std::mutex> lk(mu_);
  const std::map<uint32_t, DeployedModel>::const_iterator it = deployed_models_.find(model_id);
  if (it == deployed_models_.cend()) {
    GELOGE(GE_EXEC_MODEL_ID_INVALID, "Model not found, id = %u", model_id);
    return GE_EXEC_MODEL_ID_INVALID;
  }

  (void)UndeployModel(it->second);
  (void)deployed_models_.erase(it);
  GELOGI("Model undeployed successfully, model id = %u", model_id);
  return SUCCESS;
}

Status LocalModelDeployer::UndeployModel(const DeployedModel &deployed_model) {
  for (const auto submodel_id : deployed_model.submodel_ids) {
    GE_CHK_STATUS(UnloadSubmodel(submodel_id));
  }
  const auto execution_runtime = ExecutionRuntime::GetInstance();
  GE_CHECK_NOTNULL(execution_runtime);
  auto &exchange_service = execution_runtime->GetExchangeService();
  GE_CHK_STATUS(LocalExchangeDeployer::UndeployModelExchange(&exchange_service, deployed_model.deployed_exchange));
  return SUCCESS;
}

Status LocalModelDeployer::UpdateProfilingInfo(const bool is_prof_start) {
  (void)is_prof_start;
  return SUCCESS;
}

Status LocalModelDeployer::LoadSubmodels(const DeployPlan &deploy_plan,
                                         LocalModelDeployer::DeployedModel &deployed_model) {
  for (const auto &it : deploy_plan.GetSubmodels()) {
    const auto &model_name = it.first;
    const auto &submodel = it.second;
    const auto submodel_queues = deployed_model.deployed_exchange.GetSubmodelQueues(model_name);
    GE_CHECK_NOTNULL(submodel_queues);
    uint32_t submodel_id = 0U;
    GE_CHK_STATUS_RET(LoadSubmodelWithQueue(std::dynamic_pointer_cast<GeRootModel>(submodel.model),
                                            submodel_queues->input_queue_ids,
                                            submodel_queues->output_queue_ids,
                                            submodel_id),
                      "Failed to execute LoadModelWithQ, submodel name = %s", model_name.c_str());
    deployed_model.submodel_ids.emplace_back(submodel_id);
  }
  return SUCCESS;
}

Status LocalModelDeployer::LoadSubmodelWithQueue(const GeRootModelPtr &root_model,
                                                 const std::vector<uint32_t> &input_queue_ids,
                                                 const std::vector<uint32_t> &output_queue_ids,
                                                 uint32_t &model_id) {
  ModelQueueParam model_queue_param{};
  model_queue_param.input_queues = input_queue_ids;
  model_queue_param.output_queues = output_queue_ids;
  model_queue_param.input_queues_attrs.resize(input_queue_ids.size());
  for (size_t index = 0U; index < input_queue_ids.size(); index++) {
    model_queue_param.input_queues_attrs[index].queue_id = input_queue_ids[index];
  }
  model_queue_param.output_queues_attrs.resize(output_queue_ids.size());
  for (size_t index = 0U; index < output_queue_ids.size(); index++) {
    model_queue_param.output_queues_attrs[index].queue_id = output_queue_ids[index];
  }
  return ModelManager::GetInstance().LoadModelWithQueueParam(model_id, root_model, model_queue_param);
}

Status LocalModelDeployer::UnloadSubmodel(const uint32_t model_id) {
  return ModelManager::GetInstance().Unload(model_id);
}
}  // namespace ge
