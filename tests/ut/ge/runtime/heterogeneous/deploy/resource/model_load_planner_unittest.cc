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
#include "deploy/resource/model_load_planner.h"
#include "macro_utils/dt_public_unscope.h"

#include "graph/utils/graph_utils.h"

using namespace std;

namespace ge {
class ModelLoadPlannerTest : public testing::Test {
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

TEST_F(ModelLoadPlannerTest, TestBuildPlan) {
  DeployPlan deploy_plan;
  auto graph1 = std::make_shared<ComputeGraph>("g1");
  auto op1 = std::make_shared<OpDesc>("data", "Data");
  graph1->AddNode(op1);
  auto model1 = MakeShared<FlowModel>(graph1);
  DeployPlan::DeviceInfo device1_info(0, 0, 0);
  AddSubmodelInfo("m1", device1_info, model1, deploy_plan);
  auto graph2 = std::make_shared<ComputeGraph>("g2");
  auto op2 = std::make_shared<OpDesc>("test", "Test");
  graph2->AddNode(op2);
  auto model2 = MakeShared<FlowModel>(graph2);
  DeployPlan::DeviceInfo device2_info(0, 0, 1);
  AddSubmodelInfo("m2", device2_info, model2, deploy_plan);
  auto graph3 = std::make_shared<ComputeGraph>("g3");
  auto op3 = std::make_shared<OpDesc>("out", "NetOutput");
  graph3->AddNode(op3);
  auto model3 = MakeShared<FlowModel>(graph3);
  DeployPlan::DeviceInfo device3_info(0, 0, 2);
  AddSubmodelInfo("m3", device3_info, model3, deploy_plan);

  auto flow_model = MakeShared<FlowModel>();
  DeployState deploy_state(flow_model);
  deploy_state.SetDeployPlan(std::move(deploy_plan));

  ASSERT_EQ(ModelLoadPlanner::ResolveLoadPlans(deploy_state), SUCCESS);
  auto submodels = deploy_state.GetDeployPlan().GetSubmodels();
  ASSERT_EQ(submodels.size(), 3);
  
  ASSERT_EQ(submodels["m1"].load_info.process_mode, DeployPlan::ProcessMode::kThread);
  ASSERT_EQ(submodels["m1"].load_info.load_mode, DeployPlan::LoadMode::kLoadOnline);
  ASSERT_EQ(submodels["m3"].load_info.process_mode, DeployPlan::ProcessMode::kThread);
  ASSERT_EQ(submodels["m3"].load_info.load_mode, DeployPlan::LoadMode::kLoadOnline);
}

TEST_F(ModelLoadPlannerTest, TestBuildPlanSingleModel) {
  DeployPlan deploy_plan;
  auto graph1 = std::make_shared<ComputeGraph>("g1");
  auto op1 = std::make_shared<OpDesc>("data", "Data");
  graph1->AddNode(op1);
  auto model1 = MakeShared<FlowModel>(graph1);
  DeployPlan::DeviceInfo device1_info(0, 0, 0);
  AddSubmodelInfo("m1", device1_info, model1, deploy_plan);

  auto flow_model = MakeShared<FlowModel>();
  DeployState deploy_state(flow_model);
  deploy_state.SetDeployPlan(std::move(deploy_plan));

  ASSERT_EQ(ModelLoadPlanner::ResolveLoadPlans(deploy_state), SUCCESS);
  auto submodels = deploy_state.GetDeployPlan().GetSubmodels();
  ASSERT_EQ(submodels.size(), 1);

  ASSERT_EQ(submodels["m1"].load_info.process_mode, DeployPlan::ProcessMode::kThread);
  ASSERT_EQ(submodels["m1"].load_info.load_mode, DeployPlan::LoadMode::kLoadOnline);
}

TEST_F(ModelLoadPlannerTest, BuildLoadPlan_Success_PSSingleModel) {
  DeployPlan deploy_plan;
  auto graph1 = std::make_shared<ComputeGraph>("g1");
  auto op1 = std::make_shared<OpDesc>("data", "Data");
  graph1->AddNode(op1);
  auto model1 = MakeShared<FlowModel>(graph1);
  model1->SetModelType(PNE_ID_PS);
  DeployPlan::DeviceInfo device1_info(0, 0, 0);
  AddSubmodelInfo("m1", device1_info, model1, deploy_plan);

  auto flow_model = MakeShared<FlowModel>();
  DeployState deploy_state(flow_model);
  deploy_state.SetDeployPlan(std::move(deploy_plan));

  ASSERT_EQ(ModelLoadPlanner::ResolveLoadPlans(deploy_state), SUCCESS);
  auto submodels = deploy_state.GetDeployPlan().GetSubmodels();
  ASSERT_EQ(submodels.size(), 1);

  ASSERT_EQ(submodels["m1"].load_info.process_mode, DeployPlan::ProcessMode::kProcess);
  ASSERT_EQ(submodels["m1"].load_info.load_mode, DeployPlan::LoadMode::kLoadWithEvent);
}

TEST_F(ModelLoadPlannerTest, BuildLoadPlan_Success_PSMultiModel) {
  DeployPlan deploy_plan;
  auto graph1 = std::make_shared<ComputeGraph>("g1");
  auto op1 = std::make_shared<OpDesc>("data", "Data");
  graph1->AddNode(op1);
  auto model1 = MakeShared<FlowModel>(graph1);
  model1->SetModelType(PNE_ID_PS);
  DeployPlan::DeviceInfo device1_info(0, 0, 0);
  AddSubmodelInfo("m1", device1_info, model1, deploy_plan);
  auto graph2 = std::make_shared<ComputeGraph>("g2");
  auto op2 = std::make_shared<OpDesc>("test", "Test");
  graph2->AddNode(op2);
  auto model2 = MakeShared<FlowModel>(graph2);
  model2->SetModelType(PNE_ID_PS);
  DeployPlan::DeviceInfo device2_info(0, 0, 1);
  AddSubmodelInfo("m2", device2_info, model2, deploy_plan);

  auto flow_model = MakeShared<FlowModel>();
  DeployState deploy_state(flow_model);
  deploy_state.SetDeployPlan(std::move(deploy_plan));

  ASSERT_EQ(ModelLoadPlanner::ResolveLoadPlans(deploy_state), SUCCESS);
  auto submodels = deploy_state.GetDeployPlan().GetSubmodels();
  ASSERT_EQ(submodels.size(), 2);

  ASSERT_EQ(submodels["m1"].load_info.process_mode, DeployPlan::ProcessMode::kProcess);
  ASSERT_EQ(submodels["m1"].load_info.load_mode, DeployPlan::LoadMode::kLoadWithEvent);
  ASSERT_EQ(submodels["m2"].load_info.process_mode, DeployPlan::ProcessMode::kProcess);
  ASSERT_EQ(submodels["m2"].load_info.load_mode, DeployPlan::LoadMode::kLoadWithEvent);
}

TEST_F(ModelLoadPlannerTest, BuildLoadPlan_Success_CPUMultiModel) {
  DeployPlan deploy_plan;
  auto graph1 = std::make_shared<ComputeGraph>("g1");
  auto op1 = std::make_shared<OpDesc>("data", "Data");
  graph1->AddNode(op1);
  auto model1 = MakeShared<FlowModel>(graph1);
  model1->SetModelType(PNE_ID_CPU);
  DeployPlan::DeviceInfo device1_info(0, 0, 0);
  AddSubmodelInfo("m1", device1_info, model1, deploy_plan);
  auto graph2 = std::make_shared<ComputeGraph>("g2");
  auto op2 = std::make_shared<OpDesc>("test", "Test");
  graph2->AddNode(op2);
  auto model2 = MakeShared<FlowModel>(graph2);
  model2->SetModelType(PNE_ID_CPU);
  DeployPlan::DeviceInfo device2_info(0, 0, 1);
  AddSubmodelInfo("m2", device2_info, model2, deploy_plan);

  auto flow_model = MakeShared<FlowModel>();
  DeployState deploy_state(flow_model);
  deploy_state.SetDeployPlan(std::move(deploy_plan));

  ASSERT_EQ(ModelLoadPlanner::ResolveLoadPlans(deploy_state), SUCCESS);
  auto submodels = deploy_state.GetDeployPlan().GetSubmodels();
  ASSERT_EQ(submodels.size(), 2);

  ASSERT_EQ(submodels["m1"].load_info.process_mode, DeployPlan::ProcessMode::kProcess);
  ASSERT_EQ(submodels["m1"].load_info.load_mode, DeployPlan::LoadMode::kLoadWithSyncEvent);
  ASSERT_EQ(submodels["m2"].load_info.process_mode, DeployPlan::ProcessMode::kProcess);
  ASSERT_EQ(submodels["m2"].load_info.load_mode, DeployPlan::LoadMode::kLoadWithSyncEvent);
}
}  // namespace ge
