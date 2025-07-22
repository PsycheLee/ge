/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef RUNTIME_DEPLOY_MODEL_LOAD_PLANNER_H_
#define RUNTIME_DEPLOY_MODEL_LOAD_PLANNER_H_

#include "exec_runtime/deploy/deploy_planner.h"
#include "deploy/deployer/deploy_state.h"
#include "dflow/inc/data_flow/model/flow_model.h"

namespace ge {
class ModelLoadPlanner {
 public:
  static Status ResolveLoadPlans(DeployState &deploy_state);

 private:
  static Status BuildLoadPlan(DeployState &deploy_state, DeployPlan &deploy_plan);
  static Status ParseLoadInfo(DeployPlan::SubmodelInfo &submodel_info, DeployState &deploy_state);
  static void AddSubmodels(DeployState &deploy_state);
  static bool GetIsInputOutputModel(DeployState &deploy_state, const PneModelPtr &pne_model);
};
}  // namespace ge
#endif  // RUNTIME_DEPLOY_MODEL_LOAD_PLANNER_H_
