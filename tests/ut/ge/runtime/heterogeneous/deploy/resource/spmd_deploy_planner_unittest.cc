/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include <gtest/gtest.h>
#include <gmock/gmock.h>

#include "macro_utils/dt_public_scope.h"
#include "deploy/resource/spmd_deploy_planner.h"
#include "deploy/resource/resource_manager.h"
#include "macro_utils/dt_public_unscope.h"

#include "graph/ge_local_context.h"
#include "graph/ge_context.h"

using namespace std;

namespace ge {
class SpmdDeployPlannerTest : public testing::Test {
 protected:
  void SetUp() override {
  }
  void TearDown() override {
  }

  void AddSubmodelInfo(const std::string &model_name,
                       const DeployPlan::DeviceInfo &device_info,
                       const PneModelPtr &pne_model,
                       DeployPlan &deploy_plan) {
    auto &submodels = deploy_plan.MutableSubmodels();
    DeployPlan::SubmodelInfo info;
    info.device_info = device_info;
    info.model = pne_model;
    submodels[model_name] = info;
  }
};

TEST_F(SpmdDeployPlannerTest, TestBuildPlan) {
  DeployPlan deploy_plan;
  auto model1 = MakeShared<FlowModel>();
  DeployPlan::DeviceInfo device1_info(0, 0, 0);
  AddSubmodelInfo("m1", device1_info, model1, deploy_plan);
  auto model2 = MakeShared<FlowModel>();
  DeployPlan::DeviceInfo device2_info(0, 0, 1);
  AddSubmodelInfo("m2", device2_info, model2, deploy_plan);
  auto model3 = MakeShared<FlowModel>();
  DeployPlan::DeviceInfo device3_info(0, 0, 2);
  AddSubmodelInfo("m3", device3_info, model3, deploy_plan);
  auto submodels = deploy_plan.GetSubmodels();
  ASSERT_EQ(submodels.size(), 3);

  auto local_node_id = ResourceManager::GetInstance().GetLocalNodeId();
  ResourceManager::GetInstance().local_node_id_ = 0;
  auto graph_options = GetThreadLocalContext().GetAllGraphOptions();
  graph_options[OPTION_EXEC_MODEL_DEPLOY_MODE] = "SPMD";
  graph_options[OPTION_EXEC_MODEL_DEPLOY_DEVICELIST] = "[0,1]";
  GetThreadLocalContext().SetGraphOption(graph_options);
  ASSERT_EQ(SpmdDeployPlanner().BuildPlan(deploy_plan), SUCCESS);
  submodels = deploy_plan.GetSubmodels();
  ASSERT_EQ(submodels.size(), 2);

  graph_options[OPTION_EXEC_MODEL_DEPLOY_DEVICELIST] = "[0]";
  GetThreadLocalContext().SetGraphOption(graph_options);
  ASSERT_EQ(SpmdDeployPlanner().BuildPlan(deploy_plan), SUCCESS);
  submodels = deploy_plan.GetSubmodels();
  ASSERT_EQ(submodels.size(), 1);
  graph_options[OPTION_EXEC_MODEL_DEPLOY_MODE] = "";
  GetThreadLocalContext().SetGraphOption(graph_options);
  ResourceManager::GetInstance().local_node_id_ = local_node_id;
}

TEST_F(SpmdDeployPlannerTest, TestBuildPlanForClusterSpec) {
  setenv("RANK_ID", "0", 1);
  DeployPlan deploy_plan;
  auto model1 = MakeShared<FlowModel>();
  DeployPlan::DeviceInfo device1_info(0, 0, 0);
  AddSubmodelInfo("m1", device1_info, model1, deploy_plan);
  auto model2 = MakeShared<FlowModel>();
  DeployPlan::DeviceInfo device2_info(0, 0, 1);
  AddSubmodelInfo("m2", device2_info, model2, deploy_plan);
  auto model3 = MakeShared<FlowModel>();
  DeployPlan::DeviceInfo device3_info(0, 0, 2);
  AddSubmodelInfo("m3", device3_info, model3, deploy_plan);
  auto submodels = deploy_plan.GetSubmodels();
  ASSERT_EQ(submodels.size(), 3);

  ClusterSpec::GetInstance().cluster_spec_ = "test";
  auto device_id = GetContext().DeviceId();
  GetContext().SetCtxDeviceId(0);

  DeployerProxy deployer_proxy;
  {
    auto deployer_1 = MakeUnique<LocalDeployer>();
    deployer_1->node_info_.AddDeviceInfo(DeviceInfo(0, CPU, 0));
    DeployerProxy::GetInstance().deployers_.emplace_back(std::move(deployer_1));
  }
  {
    auto deployer_2 = MakeUnique<LocalDeployer>();
    deployer_2->node_info_.AddDeviceInfo(DeviceInfo(1, NPU, 0));
    DeployerProxy::GetInstance().deployers_.emplace_back(std::move(deployer_2));
  }
  ASSERT_EQ(DeployerProxy::GetInstance().NumNodes(), 2);

  auto local_node_id = ResourceManager::GetInstance().GetLocalNodeId();
  ResourceManager::GetInstance().local_node_id_ = 0;

  ASSERT_EQ(SpmdDeployPlanner().BuildPlan(deploy_plan), SUCCESS);
  submodels = deploy_plan.GetSubmodels();
  ASSERT_EQ(submodels.size(), 1);
  ASSERT_EQ(submodels.begin()->first, "m1");

  ResourceManager::GetInstance().local_node_id_ = local_node_id;
  ClusterSpec::GetInstance().cluster_spec_.clear();
  GetContext().SetCtxDeviceId(device_id);
  unsetenv("RANK_ID");
}

TEST_F(SpmdDeployPlannerTest, TestParseDeviceListFailed) {
  std::vector<int32_t> device_id_list;
  ASSERT_NE(SpmdDeployPlanner().ParseDeviceList("[aaa, b]", device_id_list), SUCCESS);
  ASSERT_NE(SpmdDeployPlanner().ParseDeviceList("[100000000000, 2]", device_id_list), SUCCESS);
}
}  // namespace ge
