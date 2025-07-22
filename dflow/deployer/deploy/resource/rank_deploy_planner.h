/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef RUNTIME_DEPLOY_RANK_DEPLOY_PLANNER_H_
#define RUNTIME_DEPLOY_RANK_DEPLOY_PLANNER_H_

#include "exec_runtime/deploy/deploy_planner.h"
#include "deploy/deployer/deploy_state.h"
#include "deploy/hcom/comm_domain_manager.h"
#include "dflow/inc/data_flow/model/flow_model.h"

namespace ge {
class RankDeployPlanner {
 public:
  static Status BuildPlan(DeployState &deploy_state, DeployPlan &deploy_plan);

 private:
  static bool CheckWithRank(const FlowModel &flow_model);
  static Status SetHcomClusterInfo(const FlowModel &flow_model, DeployPlan &deploy_plan);
  static Status AddRankToDevices(const FlowModel &flow_model, std::vector<DeviceInfo> &device_list);
  static Status GenerateRankTables(const FlowModel &flow_model, DeployPlan &deploy_plan);
  static Status GenerateRankTable(const HcomClusterDesc &hcom_cluster_desc,
                                  std::vector<DeviceInfo> &device_list,
                                  std::string &rank_table);
  static Status GetDeviceUsed(const DeployPlan &deploy_plan, std::vector<DeviceInfo> &device_list);
  static Status SyncClusterDevices(std::vector<DeviceInfo> &device_list, DeployPlan &deploy_plan);
  static Status UpdateRankInfo(std::vector<DeviceInfo> &device_list, DeployPlan &deploy_plan);
  static Status SetHcomRankTable(DeployPlan &deploy_plan, const std::string &rank_table);
  static Status SetHcomRoleTable(DeployState &deploy_state, const std::string &role_table);
  static Status UpdateRankInfoForClusterSpec(DeployPlan &deploy_plan);
  static Status UpdateGroupRanksForClusterSpec(const FlowModel &flow_model, DeployPlan &deploy_plan);
};
}  // namespace ge
#endif  // RUNTIME_DEPLOY_RANK_DEPLOY_PLANNER_H_
