/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include <gtest/gtest.h>

#include "macro_utils/dt_public_scope.h"
#include "deploy/hcom/comm_domain_manager.h"
#include "deploy/hcom/cluster/cluster_data.h"
#include "deploy/resource/resource_manager.h"
#include "macro_utils/dt_public_unscope.h"

#include "framework/common/ge_inner_error_codes.h"
#include "hccl/hccl_types.h"
#include "depends/mmpa/src/mmpa_stub.h"
#include "graph/ge_local_context.h"
#include "common/env_path.h"

namespace ge {
class CommDomainManagerTest : public testing::Test {
 public:
  CommDomainManagerTest() {}

 protected:
  void SetUp() override {}
  void TearDown() override {
    const std::string data_path = PathUtils::Join({EnvPath().GetAirBasePath(), "tests/ut/ge/runtime/data"});
  }
};

namespace {
void *mock_handle = nullptr;

HcclResult HcomSetRankTable(const std::string &rankTable) {
  return HCCL_SUCCESS;
}

class MockMmpa : public MmpaStubApiGe {
 public:
  void *DlSym(void *handle, const char *func_name) override {
    if (std::string(func_name) == "HcomSetRankTable") {
      return (void *) &HcomSetRankTable;
    }
    return dlsym(handle, func_name);
  }

  int32_t RealPath(const CHAR *path, CHAR *realPath, INT32 realPathLen) override {
    strncpy(realPath, path, realPathLen);
    return EN_OK;
  }

  void *DlOpen(const char *file_name, int32_t mode) override {
    if (std::string(file_name).find("libhcom_graph_adaptor.so") != std::string::npos) {
      return (void *) mock_handle;
    }
    return dlopen(file_name, mode);
  }
  int32_t DlClose(void *handle) override {
    return 0L;
  }
};

struct CommDomainTestCfg {
  std::string master_ip;
  std::string master_port;
  std::string meta_ipaddr;
  int32_t node_cnt;
  int32_t meta_rank_id;
  int32_t rank_num;
  int32_t device_num;
};

CommDomainTestCfg kCommTestRankTable = {
    .master_ip = "10.1.1.1",
    .master_port = "18001",
    .meta_ipaddr = "10.1.1.2",
    .node_cnt = 2,
    .meta_rank_id = 0,
    .rank_num = 2,
    .device_num = 2,
};

struct CommDomainRank {
  std::string rank_id;
  std::string device_id;
  std::string port;
  std::string rank_ip;
};

struct CommDomainNode {
  std::string node_addr;
  std::vector<CommDomainRank> ranks;
};

struct CommDomainRankTable {
  std::string collective_id;
  std::vector<CommDomainNode> nodes;
  std::string status;
  std::string version;
};

struct CommDomainRole {
  std::string ipaddr;
  int32_t port;
  int32_t id;
};

struct CommDomainRoleTable {
  std::vector<CommDomainRole> servers;
  std::vector<CommDomainRole> clients;
};

void from_json(const nlohmann::json &j, CommDomainRank &p) {
  j.at("rank_id").get_to(p.rank_id);
  j.at("device_id").get_to(p.device_id);
  j.at("port").get_to(p.port);
  j.at("rank_ip").get_to(p.rank_ip);
}

void from_json(const nlohmann::json &j, CommDomainNode &p) {
  j.at("node_addr").get_to(p.node_addr);
  j.at("ranks").get_to(p.ranks);
}

void from_json(const nlohmann::json &j, CommDomainRankTable &p) {
  j.at("collective_id").get_to(p.collective_id);
  j.at("node_list").get_to(p.nodes);
  j.at("status").get_to(p.status);
  j.at("version").get_to(p.version);
}

void InitDeviceList(std::vector<DeviceInfo> &device_list) {
  DeviceInfo device0(0, NPU, 0);
  device0.SetHostIp("0.0.0.0");
  device0.SetDeviceIp("0.0.0.0");
  device0.AddRankId(0);
  device0.AddRankId(1);
  device0.SetAvailablePorts("61000~65535");
  device_list.emplace_back(device0);

  DeviceInfo device1(0, NPU, 1);
  device1.SetHostIp("0.0.0.0");
  device1.SetDeviceIp("10.0.0.1");
  device1.AddRankId(2);
  device1.AddRankId(3);
  device1.SetAvailablePorts("61000~65535");
  device_list.emplace_back(device1);
}

TEST_F(CommDomainManagerTest, run_cluster_parser_right_format) {
  std::vector<DeviceInfo> device_list;
  InitDeviceList(device_list);
  std::string rank_table;
  CommDomainManager domain;
  ClusterSpec::GetInstance().cluster_spec_.clear();
  domain.GenerateRankTable(device_list, rank_table);

  auto j = nlohmann::json::parse(rank_table.c_str());
  auto ret_rank_table = j.get<CommDomainRankTable>();
  ASSERT_EQ(ret_rank_table.nodes.size(), 1);
}

TEST_F(CommDomainManagerTest, GenerateNewRankTableFromClusterSpec_Success) {
  std::string es_config_file = PathUtils::Join(
      {EnvPath().GetAirBasePath(), "tests/ut/ge/runtime/data/valid/host/cluster_spec.json"});
  setenv("ESCLUSTER_CONFIG_PATH", es_config_file.c_str(), 1);
  EXPECT_EQ(ClusterSpec::GetInstance().InitClusterSpec(), SUCCESS);

  DeviceInfo device_info(0, NPU, 0);
  device_info.SetHostIp("172.16.10.24");
  device_info.SetDeviceIp("192.168.10.254");
  device_info.AddRankId(0);
  ResourceManager::GetInstance().device_info_map_[0][0][NPU] = &device_info;
  DeployerProxy::GetInstance().worker_node_ids_ = {0};
  ResourceManager::GetInstance().AddWorkerResources();

  DeviceInfo device_info1(0, CPU, 0);
  device_info1.SetSuperDeviceId(0);
  ResourceManager::GetInstance().device_info_map_[0][0][CPU] = &device_info1;
  std::vector<int32_t> ps_node_ids = {0};
  DeployerProxy::GetInstance().ps_node_ids_ = ps_node_ids;
  ResourceManager::GetInstance().AddPsResources();

  CommDomainManager domain_manager;
  std::string rank_table_str = "";
  std::string role_table_str = "";
  std::map<std::string, std::string> options;
  std::string config_file = PathUtils::Join(
      {EnvPath().GetAirBasePath(), "tests/ut/ge/runtime/data/valid/server/rank_table_file_1_2_version.json"});
  options[OPTION_EXEC_RANK_TABLE_FILE] = config_file;
  options[OPTION_EXEC_RANK_ID] = "0";
  setenv("RANK_ID", "0", 1);
  ge::GetThreadLocalContext().SetGlobalOption(options);
  EXPECT_EQ(Configurations::GetInstance().InitHostInformation(), SUCCESS);
  auto ret1 = domain_manager.GenerateRankTableFromClusterSpec(rank_table_str, role_table_str);
  EXPECT_EQ(ret1, SUCCESS);

  std::string rank_table = domain_manager.GetRankTable();
  std::string role_table = domain_manager.GetRoleTable();
  domain_manager.DestroyRankTable();
  std::map<std::string, std::string> null_options;
  ge::GetThreadLocalContext().SetGlobalOption(null_options);
  DeployerProxy::GetInstance().Finalize();
  ResourceManager::GetInstance().Finalize();
  ClusterSpec::GetInstance().Finalize();
  Configurations::GetInstance().Finalize();
  unsetenv("ESCLUSTER_CONFIG_PATH");
  unsetenv("RANK_ID");
}

TEST_F(CommDomainManagerTest, GenerateNewRankTableFromClusterSpec_FAILED) {
  std::string es_config_file = PathUtils::Join(
      {EnvPath().GetAirBasePath(), "tests/ut/ge/runtime/data/valid/host/cluster_spec.json"});
  setenv("ESCLUSTER_CONFIG_PATH", es_config_file.c_str(), 1);
  EXPECT_EQ(ClusterSpec::GetInstance().InitClusterSpec(), SUCCESS);

  DeviceInfo device_info(0, NPU, 0);
  device_info.SetHostIp("172.16.10.24");
  device_info.SetDeviceIp("192.168.10.254");
  device_info.AddRankId(0);
  ResourceManager::GetInstance().device_info_map_[0][0][NPU] = &device_info;
  DeployerProxy::GetInstance().worker_node_ids_ = {0};
  ResourceManager::GetInstance().AddWorkerResources();

  DeviceInfo device_info1(0, CPU, 0);
  device_info1.SetSuperDeviceId(0);
  ResourceManager::GetInstance().device_info_map_[0][0][CPU] = &device_info1;
  std::vector<int32_t> ps_node_ids = {0};
  DeployerProxy::GetInstance().ps_node_ids_ = ps_node_ids;
  ResourceManager::GetInstance().AddPsResources();
  CommDomainManager domain_manager;
  std::string rank_table_str = "";
  std::string role_table_str = "";
  std::map<std::string, std::string> options;
  std::string config_file = PathUtils::Join(
      {EnvPath().GetAirBasePath(), "tests/ut/ge/runtime/data/valid/server/rank_table_file_1_2_not_fit.json"});
  options[OPTION_EXEC_RANK_TABLE_FILE] = config_file;
  options[OPTION_EXEC_RANK_ID] = "0";
  setenv("RANK_ID", "0", 1);
  ge::GetThreadLocalContext().SetGlobalOption(options);
  EXPECT_EQ(Configurations::GetInstance().InitHostInformation(), SUCCESS);
  auto ret1 = domain_manager.GenerateRankTableFromClusterSpec(rank_table_str, role_table_str);
  EXPECT_NE(ret1, SUCCESS);

  std::map<std::string, std::string> null_options;
  ge::GetThreadLocalContext().SetGlobalOption(null_options);
  DeployerProxy::GetInstance().Finalize();
  ResourceManager::GetInstance().Finalize();
  ClusterSpec::GetInstance().Finalize();
  Configurations::GetInstance().Finalize();
  unsetenv("ESCLUSTER_CONFIG_PATH");
  unsetenv("RANK_ID");
}

TEST_F(CommDomainManagerTest, GenerateRankTableFromClusterSpec_Success) {
  std::string es_config_file = PathUtils::Join(
      {EnvPath().GetAirBasePath(), "tests/ut/ge/runtime/data/valid/host/cluster_spec.json"});
  setenv("ESCLUSTER_CONFIG_PATH", es_config_file.c_str(), 1);
  EXPECT_EQ(ClusterSpec::GetInstance().InitClusterSpec(), SUCCESS);

  DeviceInfo device_info(0, NPU, 0);
  device_info.SetHostIp("172.16.10.24");
  device_info.SetDeviceIp("192.168.10.254");
  device_info.AddRankId(0);
  ResourceManager::GetInstance().device_info_map_[0][0][NPU] = &device_info;
  DeployerProxy::GetInstance().worker_node_ids_ = {0};
  ResourceManager::GetInstance().AddWorkerResources();

  CommDomainManager domain_manager;
  std::string rank_table_str = "";
  std::string role_table_str = "";
  std::map<std::string, std::string> options;
  std::string config_file = PathUtils::Join(
      {EnvPath().GetAirBasePath(), "tests/ut/ge/runtime/data/valid/server/rank_table_file_1_1_version.json"});
  options[OPTION_EXEC_RANK_TABLE_FILE] = config_file;
  options[OPTION_EXEC_RANK_ID] = "0";
  setenv("RANK_ID", "0", 1);
  ge::GetThreadLocalContext().SetGlobalOption(options);
  EXPECT_EQ(Configurations::GetInstance().InitHostInformation(), SUCCESS);
  auto ret1 = domain_manager.GenerateRankTableFromClusterSpec(rank_table_str, role_table_str);
  EXPECT_EQ(ret1, SUCCESS);

  std::string rank_table = domain_manager.GetRankTable();
  std::string role_table = domain_manager.GetRoleTable();
  auto j1 = nlohmann::json::parse(rank_table.c_str());
  auto ret_rank_table1 = j1.get<CommDomainRankTable>();
  ASSERT_EQ(ret_rank_table1.nodes.size(), 1);
  std::vector<uint32_t> group_ranks = domain_manager.GetGroupRanks();
  ASSERT_EQ(group_ranks.size(), 2);
  ASSERT_EQ(group_ranks[1], 1);
  domain_manager.DestroyRankTable();
  domain_manager.rank_map_.clear();
  std::map<std::string, std::string> null_options;
  ge::GetThreadLocalContext().SetGlobalOption(null_options);
  DeployerProxy::GetInstance().Finalize();
  ResourceManager::GetInstance().Finalize();
  ClusterSpec::GetInstance().Finalize();
  Configurations::GetInstance().Finalize();
  unsetenv("ESCLUSTER_CONFIG_PATH");
  unsetenv("RANK_ID");
}
}  // namespace

TEST_F(CommDomainManagerTest, run_domain_creater_worker_fail) {
  CommDomainManager domain;
  const std::string &chief_local_addr = "0.0.0.0:50051";
  std::vector<DeviceInfo> device_list;
  InitDeviceList(device_list);

  auto ret = domain.Init(chief_local_addr, device_list);
  ASSERT_NE(ret,SUCCESS);
}

TEST_F(CommDomainManagerTest, DeployRankSize) {
  MmpaStub::GetInstance().Reset();
  std::string rank_table = "test";
  MmpaStub::GetInstance().SetImpl(std::make_shared<MockMmpa>());
  mock_handle = nullptr;
  CommDomainManager domain_manager;
  EXPECT_EQ(domain_manager.SetHcomRankTable(rank_table), INTERNAL_ERROR);
  mock_handle = (void *) 0xFFFFFFFF;
  EXPECT_EQ(domain_manager.SetHcomRankTable(rank_table), SUCCESS);
  MmpaStub::GetInstance().Reset();
  mock_handle = nullptr;
}

TEST_F(CommDomainManagerTest, DestroyRankTable_Run_Success) {
  CommDomainManager domain_manager;
  EXPECT_NO_THROW(domain_manager.DestroyRankTable());
}
}  // namespace ge
