/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef RUNTIME_DEPLOY_SPMD_DEPLOY_PLANNER_H_
#define RUNTIME_DEPLOY_SPMD_DEPLOY_PLANNER_H_

#include "exec_runtime/deploy/deploy_planner.h"
#include "dflow/inc/data_flow/model/flow_model.h"

namespace ge {
class SpmdDeployPlanner {
 public:
  Status BuildPlan(DeployPlan &deploy_plan) const;

 private:
  static Status GetDeviceList(std::vector<int32_t> &device_id_list,
                              std::vector<DeployPlan::DeviceInfo> &device_list);
  static Status ParseDeviceList(const std::string &device_id_list_str,
                                std::vector<int32_t> &device_id_list);
  static void GetLocalDeviceList(const std::vector<int32_t> &device_id_list,
                                 std::vector<DeployPlan::DeviceInfo> &device_list);
  static Status FilterLocalSubmodels(const std::vector<DeployPlan::DeviceInfo> &device_list,
                                     DeployPlan &deploy_plan);
};
}  // namespace ge
#endif  // RUNTIME_DEPLOY_SPMD_DEPLOY_PLANNER_H_
