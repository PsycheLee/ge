/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "deploy/resource/model_load_planner.h"
#include "external/ge/ge_api_types.h"
#include "graph/ge_context.h"
#include "graph/utils/node_utils.h"
#include "deploy/resource/spmd_deploy_planner.h"
#include "executor/executor_context.h"
#include "graph/utils/op_type_utils.h"
#include "exec_runtime/deploy/model_events_builder.h"

namespace ge {
Status ModelLoadPlanner::ResolveLoadPlans(DeployState &deploy_state) {
  if (!deploy_state.local_submodel_descs_.empty()) {
    GELOGD("Load plan already resolved");
    return SUCCESS;
  }
  auto &deploy_plan = deploy_state.MutableDeployPlan();
  GE_CHK_STATUS_RET(SpmdDeployPlanner().BuildPlan(deploy_plan), "Failed to build SPMD deploy plan.");
  GE_CHK_STATUS_RET_NOLOG(BuildLoadPlan(deploy_state, deploy_plan));
  AddSubmodels(deploy_state);
  return SUCCESS;
}

Status ModelLoadPlanner::BuildLoadPlan(DeployState &deploy_state, DeployPlan &deploy_plan) {
  if (deploy_plan.GetSubmodels().size() == 1U) {
    GELOGD("Deploy with single model.");
    auto &model_info = deploy_plan.MutableSubmodels().begin()->second;
    deploy_state.SetInputModelName(model_info.model->GetModelName());
    if (model_info.model->GetModelType() == PNE_ID_PS) {
      model_info.load_info.process_mode = DeployPlan::ProcessMode::kProcess;
      model_info.load_info.load_mode = DeployPlan::LoadMode::kLoadWithEvent;
      return SUCCESS;
    } else if (model_info.model->GetModelType() == PNE_ID_CPU) {
      model_info.load_info.process_mode = DeployPlan::ProcessMode::kProcess;
      model_info.load_info.load_mode = DeployPlan::LoadMode::kLoadWithSyncEvent;
      return SUCCESS;
    } else {
      model_info.load_info.process_mode = DeployPlan::ProcessMode::kThread;
      model_info.load_info.load_mode = DeployPlan::LoadMode::kLoadOnline;
      return SUCCESS;
    }
  }

  for (auto &it : deploy_plan.MutableSubmodels()) {
    auto &model_info = it.second;
    if (model_info.model != nullptr) {
      GE_CHK_STATUS_RET_NOLOG(ParseLoadInfo(model_info, deploy_state));
    }
  }
  return SUCCESS;
}

Status ModelLoadPlanner::ParseLoadInfo(DeployPlan::SubmodelInfo &submodel_info, DeployState &deploy_state) {
  const PneModelPtr &pne_model = submodel_info.model;
  DeployPlan::LoadInfo &load_info = submodel_info.load_info;
  if (pne_model->GetModelType() == PNE_ID_PS && submodel_info.event_infos.empty()) {
    load_info.process_mode = DeployPlan::ProcessMode::kProcess;
    load_info.load_mode = DeployPlan::LoadMode::kLoadWithEvent;
    GELOGD("Parse model load info success, model name = %s, process mode = %d, load mode = %d",
           pne_model->GetModelName().c_str(),
           static_cast<int32_t>(load_info.process_mode),
           static_cast<int32_t>(load_info.load_mode));
  } else if (pne_model->GetModelType() == PNE_ID_CPU) {
    load_info.process_mode = DeployPlan::ProcessMode::kProcess;
    load_info.load_mode = DeployPlan::LoadMode::kLoadWithSyncEvent;
  } else {
    load_info.process_mode = DeployPlan::ProcessMode::kProcess;
    load_info.load_mode = DeployPlan::LoadMode::kLoadWithQ;
    if (GetIsInputOutputModel(deploy_state, pne_model)) {
      load_info.process_mode = DeployPlan::ProcessMode::kThread;
      load_info.load_mode = DeployPlan::LoadMode::kLoadOnline;
    }
  }
  GELOGD("Parse model load info success, model name = %s, process mode = %d, load mode = %d",
         pne_model->GetModelName().c_str(),
         static_cast<int32_t>(load_info.process_mode),
         static_cast<int32_t>(load_info.load_mode));
  return SUCCESS;
}

bool ModelLoadPlanner::GetIsInputOutputModel(DeployState &deploy_state, const PneModelPtr &pne_model) {
  bool is_input_model = false;
  bool is_output_model = false;
  for (const auto &node : pne_model->GetRootGraph()->GetDirectNode()) {
    if (OpTypeUtils::IsDataNode(NodeUtils::GetNodeType(node))) {
      is_input_model = true;
      deploy_state.SetInputModelName(pne_model->GetModelName());
      GELOGD("Matched input model success, input model name = %s", pne_model->GetModelName().c_str());
    }

    if (NodeUtils::GetNodeType(node) == NETOUTPUT) {
      is_output_model = true;
      deploy_state.SetOutputModelName(pne_model->GetModelName());
      GELOGD("Matched output model success, output model name = %s", pne_model->GetModelName().c_str());
    }

    if (is_input_model && is_output_model) {
      return true;
    }
  }
  return (is_input_model || is_output_model);
}

void ModelLoadPlanner::AddSubmodels(DeployState &deploy_state) {
  std::map<std::string, const DeployPlan::SubmodelInfo *> grouped_submodels;
  for (const auto &name_and_submodel_desc : deploy_state.GetDeployPlan().GetSubmodels()) {
    const auto &submodel_desc = name_and_submodel_desc.second;
    grouped_submodels[submodel_desc.model->GetModelName()] = &submodel_desc;
  }

  auto root_model_id = deploy_state.GetRootModelId();
  for (const auto &it : grouped_submodels) {
    const auto &submodel_info = *(it.second);
    auto model_id = deploy_state.GetSubmodelId(submodel_info.model->GetModelName());
    ExecutorContext().LocalContext().AddLocalModel(root_model_id, model_id, submodel_info.model);
  }
}
}  // namespace ge
