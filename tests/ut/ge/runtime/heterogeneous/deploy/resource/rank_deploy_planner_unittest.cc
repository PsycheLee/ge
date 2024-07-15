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
#include "deploy/resource/rank_deploy_planner.h"
#include "deploy/resource/resource_manager.h"
#include "macro_utils/dt_public_unscope.h"

#include "graph/ge_local_context.h"
#include "common/env_path.h"

using namespace std;

namespace ge {
class RankDeployPlannerTest : public testing::Test {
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

TEST_F(RankDeployPlannerTest, TestBuildPlan) {
  ClusterSpec::GetInstance().cluster_spec_.clear();
  DeployPlan deploy_plan;
  auto model1 = MakeShared<FlowModel>();
  model1->SetModelName("m1");
  DeployPlan::DeviceInfo device1_info(0, 0, 0);
  AddSubmodelInfo("m1", device1_info, model1, deploy_plan);
  auto model2 = MakeShared<FlowModel>();
  model2->SetModelName("m2");
  DeployPlan::DeviceInfo device2_info(0, 0, 1);
  AddSubmodelInfo("m2", device2_info, model2, deploy_plan);
  auto model3 = MakeShared<FlowModel>();
  model3->SetModelName("m3");
  DeployPlan::DeviceInfo device3_info(0, 0, 2);
  AddSubmodelInfo("m3", device3_info, model3, deploy_plan);
  auto submodels = deploy_plan.GetSubmodels();
  ASSERT_EQ(submodels.size(), 3);

  auto flow_model = MakeShared<FlowModel>();
  HcomClusterDesc hcom_cluster_desc;
  hcom_cluster_desc.name = "hcom_desc_0";
  hcom_cluster_desc.device_to_rank_ids["0:0:0:0"].emplace_back(0);
  hcom_cluster_desc.device_to_rank_ids["0:0:0:1"].emplace_back(1);
  hcom_cluster_desc.device_to_rank_ids["0:0:0:2"].emplace_back(2);
  hcom_cluster_desc.group_name_to_rank_ids["g1"] = std::vector<uint32_t>{0, 1};
  hcom_cluster_desc.group_name_to_rank_ids["g2"] = std::vector<uint32_t>{1, 2};
  hcom_cluster_desc.group_name_to_rank_ids["g3"] = std::vector<uint32_t>{0, 2};
  std::map<std::string, HcomClusterDesc> hcom_cluster_descs;
  hcom_cluster_descs["hcom_desc_0"] = hcom_cluster_desc;

  std::map<std::string, std::pair<std::string, uint32_t>> model_name_to_cluster_and_rank_id;
  model_name_to_cluster_and_rank_id["m1"] = std::make_pair("hcom_desc_0", 0);
  model_name_to_cluster_and_rank_id["m2"] = std::make_pair("hcom_desc_0", 1);
  model_name_to_cluster_and_rank_id["m3"] = std::make_pair("hcom_desc_0", 2);
  flow_model->SetModelNameToClusterAndRankId(model_name_to_cluster_and_rank_id);
  flow_model->SetHcomClusterDescs(hcom_cluster_descs);
  DeployState deploy_state(flow_model);
  deployer::HcomCommGroup comm_group;
  deploy_state.AddLocalCommGroup(0, 0, comm_group);

  auto device0 = DeviceInfo(0, NPU, 0);
  auto device1 = DeviceInfo(0, NPU, 1);
  auto device2 = DeviceInfo(0, NPU, 2);
  ResourceManager::GetInstance().device_info_map_[0][0][NPU] = &device0;
  ResourceManager::GetInstance().device_info_map_[0][1][NPU] = &device1;
  ResourceManager::GetInstance().device_info_map_[0][2][NPU] = &device2;
  ASSERT_EQ(RankDeployPlanner::BuildPlan(deploy_state, deploy_plan), SUCCESS);
  submodels = deploy_plan.GetSubmodels();
  ASSERT_EQ(submodels.size(), 3);
  
  ASSERT_TRUE(submodels["m1"].rank_info.deploy_with_rank);
  ASSERT_TRUE(submodels["m2"].rank_info.deploy_with_rank);
  ASSERT_TRUE(submodels["m3"].rank_info.deploy_with_rank);

  auto rank_table = deploy_state.GetHcomRankTable();
  ASSERT_TRUE(rank_table.empty());
  rank_table = deploy_plan.GetHcomRankTable("hcom_desc_0");
  ASSERT_FALSE(rank_table.empty());
}

TEST_F(RankDeployPlannerTest, GenerateRankTables) {
  RankDeployPlanner rank_deploy_planner;
  HcomClusterDesc hcom_cluster_desc;
  hcom_cluster_desc.name = "hcom_desc_0";
  hcom_cluster_desc.device_to_rank_ids["0:0:0:0"].emplace_back(0);
  hcom_cluster_desc.device_to_rank_ids["0:0:0:1"].emplace_back(1);
  hcom_cluster_desc.device_to_rank_ids["0:0:0:2"].emplace_back(2);

  auto device0 = DeviceInfo(0, NPU, 0);
  device0.SetNodeMeshIndex(std::vector<int32_t>{0, 0, 0});
  device0.SetAvailablePorts("61000~65535");
  auto device1 = DeviceInfo(0, NPU, 1);
  device1.SetAvailablePorts("61000~65535");
  device1.SetNodeMeshIndex(std::vector<int32_t>{0, 0, 0});
  auto device2 = DeviceInfo(0, NPU, 2);
  device2.SetNodeMeshIndex(std::vector<int32_t>{0, 0, 0});
  device2.SetAvailablePorts("61000~65535");
  std::vector<DeviceInfo> device_list {device0, device1, device2};

  std::string rank_table;
  EXPECT_EQ(rank_deploy_planner.GenerateRankTable(hcom_cluster_desc, device_list, rank_table), SUCCESS);
  EXPECT_FALSE(rank_table.empty());
}

TEST_F(RankDeployPlannerTest, GenerateRankTables_AlreadyHasRankTable) {
  HcomClusterDesc hcom_cluster_desc;
  hcom_cluster_desc.name = "hcom_desc_0";
  hcom_cluster_desc.rank_table = "rank_table";
  std::map<std::string, HcomClusterDesc> hcom_cluster_descs;
  hcom_cluster_descs[hcom_cluster_desc.name] = hcom_cluster_desc;
  auto flow_model = MakeShared<FlowModel>();
  flow_model->SetHcomClusterDescs(hcom_cluster_descs);

  DeployPlan deploy_plan;
  EXPECT_EQ(RankDeployPlanner().GenerateRankTables(*flow_model, deploy_plan), SUCCESS);
  EXPECT_EQ(deploy_plan.GetHcomRankTable(hcom_cluster_desc.name), hcom_cluster_desc.rank_table);
}

TEST_F(RankDeployPlannerTest, SetHcomClusterInfo) {
  HcomClusterDesc hcom_cluster_desc;
  hcom_cluster_desc.name = "hcom_desc_0";
  hcom_cluster_desc.rank_table = "rank_table";
  hcom_cluster_desc.group_name_to_rank_ids["g1"] = std::vector<uint32_t>{0, 1};
  hcom_cluster_desc.group_name_to_rank_ids["g2"] = std::vector<uint32_t>{0, 2};
  hcom_cluster_desc.group_name_to_rank_ids["g3"] = std::vector<uint32_t>{1, 2};

  std::map<std::string, HcomClusterDesc> hcom_cluster_descs;
  hcom_cluster_descs[hcom_cluster_desc.name] = hcom_cluster_desc;
  auto flow_model = MakeShared<FlowModel>();
  flow_model->SetHcomClusterDescs(hcom_cluster_descs);

  std::map<std::string, std::pair<std::string, uint32_t>> model_to_cluster_rank_id;
  model_to_cluster_rank_id["submodel_1"] = std::make_pair("hcom_desc_0", 0);
  flow_model->SetModelNameToClusterAndRankId(model_to_cluster_rank_id);

  auto submodel = MakeShared<GeRootModel>();
  submodel->SetModelName("submodel");
  flow_model->AddSubModel(submodel);
  auto submodel_1 = MakeShared<GeRootModel>();
  submodel_1->SetModelName("submodel_1");
  flow_model->AddSubModel(submodel_1);

  DeployPlan deploy_plan;
  deploy_plan.MutableSubmodels()["submodel"].model = MakeShared<GeRootModel>();
  deploy_plan.MutableSubmodels()["submodel"].model->SetModelName("submodel");
  deploy_plan.MutableSubmodels()["submodel_1"].model = MakeShared<GeRootModel>();
  deploy_plan.MutableSubmodels()["submodel_1"].model->SetModelName("submodel_1");
  RankDeployPlanner().SetHcomClusterInfo(*flow_model, deploy_plan);
  EXPECT_EQ(deploy_plan.GetCommGroups("hcom_desc_0").size(), 3);
  EXPECT_EQ(deploy_plan.GetCommGroups("hcom_desc_1").size(), 0);
  EXPECT_FALSE(deploy_plan.MutableSubmodels()["submodel"].rank_info.deploy_with_rank);
  EXPECT_TRUE(deploy_plan.MutableSubmodels()["submodel_1"].rank_info.deploy_with_rank);
}

TEST_F(RankDeployPlannerTest, EmbeddingBuildPlan_Success) {
  ClusterSpec::GetInstance().Finalize();
  std::string real_path =
      PathUtils::Join({EnvPath().GetAirBasePath(), "tests/ut/ge/runtime/data/valid/host/cluster_spec.json"});
  setenv("ESCLUSTER_CONFIG_PATH", real_path.c_str(), 1);
  ClusterSpec::GetInstance().init_flag_ = false;
  ClusterSpec::GetInstance().InitClusterSpec();

  DeployPlan deploy_plan;
  auto model1 = MakeShared<FlowModel>();
  model1->SetModelName("m1");
  DeployPlan::DeviceInfo device1_info(0, 0, 0);
  AddSubmodelInfo("m1", device1_info, model1, deploy_plan);
  auto submodels = deploy_plan.GetSubmodels();
  ASSERT_EQ(submodels.size(), 1);

  auto flow_model = MakeShared<FlowModel>();
  std::map<std::string, std::vector<uint32_t>> group_name_to_rank_ids;
  group_name_to_rank_ids["test"] = std::vector<uint32_t>();
  flow_model->SetGroupNameToRankIds(group_name_to_rank_ids);
  DeployState deploy_state(flow_model);

  DeviceInfo device_info(0, NPU, 0);
  device_info.SetHostIp("172.16.10.24");
  device_info.SetDeviceIp("192.168.10.254");
  ResourceManager::GetInstance().device_info_map_.clear();
  ResourceManager::GetInstance().device_info_map_[0][0][NPU] = &device_info;
  DeployerProxy::GetInstance().worker_node_ids_ = {0};
  ResourceManager::GetInstance().AddWorkerResources();
  std::map<std::string, std::string> options;
  std::string config_file = PathUtils::Join(
      {EnvPath().GetAirBasePath(), "tests/ut/ge/runtime/data/valid/server/rank_table_file_1_1_version.json"});
  options[OPTION_EXEC_RANK_TABLE_FILE] = config_file;
  ge::GetThreadLocalContext().SetGlobalOption(options);
  ASSERT_EQ(RankDeployPlanner::BuildPlan(deploy_state, deploy_plan), SUCCESS);

  auto hcom_desc_name = deploy_plan.MutableSubmodels().begin()->second.rank_info.hcom_cluster_name;
  auto rank_table = deploy_plan.GetHcomRankTable(hcom_desc_name);
  ASSERT_TRUE(!rank_table.empty());
  ClusterSpec::GetInstance().Finalize();
  ResourceManager::GetInstance().Finalize();
  DeployerProxy::GetInstance().node_ip_2_node_ids_.clear();
  DeployerProxy::GetInstance().ps_node_ids_.clear();
  DeployerProxy::GetInstance().worker_node_ids_.clear();
  std::map<std::string, std::string> options1;
  ge::GetThreadLocalContext().SetGlobalOption(options1);
  unsetenv("ESCLUSTER_CONFIG_PATH");
}

TEST_F(RankDeployPlannerTest, TestAddRankToDevices) {
    Configurations::GetInstance().information_.has_cluster_define = true;
    auto flow_model = MakeShared<FlowModel>();
    std::map<std::string, std::vector<uint32_t>> device_to_rank_ids;
    device_to_rank_ids["0:0:0"] = {1};
    flow_model->SetDeviceToRankIds(device_to_rank_ids);

    DeviceInfo device_info(0, NPU, 0);
    device_info.SetNodeMeshIndex({0, 0, 0});
    const auto model = flow_model.get();
    std::vector<DeviceInfo> devices = {device_info};
    ASSERT_EQ(RankDeployPlanner::AddRankToDevices(*model, devices), SUCCESS);
}
}  // namespace ge
