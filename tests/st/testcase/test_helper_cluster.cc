/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include <cstdlib>
#include <chrono>
#include <thread>

#include <gtest/gtest.h>

#include "deploy/hcom/cluster/cluster_server.h"
#include "deploy/hcom/cluster/cluster_client.h"

#include "macro_utils/dt_public_scope.h"
#include "deploy/hcom/rank_parser.h"
#include "common/config/cluster_spec.h"
#include "common/subprocess/subprocess_manager.h"
#include "deploy/deployer/deployer_proxy.h"
#include "deploy/resource/resource_manager.h"
#include "deploy/hcom/comm_domain_manager.h"
#include "deploy/hcom/cluster/cluster_service_impl.h"
#include "deploy/hcom/cluster/cluster_manager.h"
#include "deploy/flowrm/cluster/flow_cluster_service_impl.h"
#include "macro_utils/dt_public_unscope.h"

#include "deploy/flowrm/cluster/flow_cluster_manager.h"
#include "deploy/flowrm/cluster/flow_cluster_proto_utils.h"
#include "deploy/flowrm/cluster/flow_cluster_chief_worker.h"
#include "deploy/flowrm/cluster/flow_cluster_member_worker.h"
#include "graph/ge_local_context.h"
#include "common/env_path.h"

namespace ge {

class STESTClusterServer : public testing::Test {
 public:
  STESTClusterServer() {}

 protected:
  void SetUp() override {}
  void TearDown() override {
    const std::string data_path = PathUtils::Join({EnvPath().GetAirBasePath(), "tests/st/st_run_data/json"});
  }
};

enum ClusterSeverTestCase {
  kServerCreate = 0,
  kClientCreate,
  kClientConstruct,
  kClientMsg,
  kCommDomain,
  kSeverTestCaseMax = kCommDomain + 1,
};

struct ClusterSeverTestConfig {
  std::string server_address;
  const int client_num;
  std::string meta_client_address;
  std::string meta_device_address;
  const int device_num;
  const int node_device_num;
};

static ClusterSeverTestConfig kClusterServeTestCase[kSeverTestCaseMax] = {
  [kServerCreate] = {
    server_address : "0.0.0.0:50051",
    client_num : 0,
  },
  [kClientCreate] = {
    server_address : "0.0.0.0:50051",
    client_num : 10,
  },
  [kClientConstruct] = {
    server_address : "0.0.0.0:50051",
    client_num : 10,
    meta_client_address : "10.0.0.1",
    meta_device_address : "10.0.0.2",
    device_num : 10,
  },
  [kClientMsg] = {
    server_address : "0.0.0.0:50051",
    client_num : 10,
    meta_client_address : "10.0.0.1",
    meta_device_address : "10.0.0.2",
    device_num : 10,
  },
  [kCommDomain] = {
    server_address : "0.0.0.0:50051",
    client_num : 1,
    meta_client_address : "10.0.0.1",
    meta_device_address : "10.0.0.2",
    device_num : 1,
    node_device_num : 2,
  }
};

static const std::string kHcclJsonTestInfo = {
    "{"
    "	\"rankSize\": 4,"
    "	\"rankTable\": [{"
    "			\"rank_id\": 0,"
    "			\"model_instance_id\": 0"
    "		},"
    "		{"
    "			\"rank_id\": 1,"
    "			\"model_instance_id\": 1"
    "		},"
    "		{"
    "			\"rank_id\": 2,"
    "			\"model_instance_id\": 2"
    "		},"
    "		{"
    "			\"rank_id\": 3,"
    "			\"model_instance_id\": 3"
    "		},"
    "		{"
    "			\"rank_id\": 4,"
    "			\"model_instance_id\": 4"
    "		}"
    "	],"
    "	\"subGroups\": [{"
    "			\"group_id\": \"group1\","
    "			\"group_rank_list\": [0,2]"
    "		},"
    "		{"
    "			\"group_id\": \"group2\","
    "			\"group_rank_list\": [1,3]"
    "		}"
    "	]"
    "}",
};

static const std::string kDepolyJsonTestInfo = {
    "[{"
    "		\"model_instance_id\": 0,"
    "		\"device_id\": 0,"
    "		\"model_id\": \"model1\""
    "	},"
    " {"
    "		\"model_instance_id\": 1,"
    "		\"device_id\": 0,"
    "		\"model_id\": \"model1\""
    "	},"
    "	{"
    "		\"model_instance_id\": 2,"
    "		\"device_id\": 0,"
    "		\"model_id\": \"model1\""
    "	},"
    "	{"
    "		\"model_instance_id\": 3,"
    "		\"device_id\": 1,"
    "		\"model_id\": \"model2\""
    "	},"
    "	{"
    "		\"model_instance_id\": 4,"
    "		\"device_id\": 2,"
    "		\"model_id\": \"model3\""
    "	}"
    "]",
};

static const std::string kClusterJsonTestEnv =
    "{\"chief\":\"0.0.0.0:50051\",\"worker\":[\"0.0.0.0:1\"]}";

TEST_F(STESTClusterServer, run_cluster_server_create) {
  // setup
  ClusterServer server;
  // setup
  setenv("HELP_CLUSTER", kClusterJsonTestEnv.c_str(), 1);

  ClusterParser parser;
  ClusterMemberInfo member_info;
  member_info.local_addr = "0.0.0.0:50051";

  auto ret = parser.MemberParser(member_info);
  ASSERT_EQ(ret, SUCCESS);

  ClusterServer::GetInstance().StopClusterServer();
  ret = server.StartClusterServer(member_info.chief_addr);
  ASSERT_EQ(ret, SUCCESS);

  ASSERT_TRUE(server.GetThread().joinable() == true);

  server.StopClusterServer();
  ASSERT_TRUE(server.GetThread().joinable() == false);
  unsetenv("HELP_CLUSTER");
}

#define _ kClusterServeTestCase

static void ConstructMemberInfo(ClusterMemberType type, int member_id, ClusterMemberInfo &member_info) {
  member_info.chief_addr = _[kClientConstruct].server_address;
  member_info.cluster_member_num = _[kClientConstruct].client_num + 1;
  if (type == ClusterMemberType::kChief) {
    member_info.local_addr = _[kClientConstruct].server_address;
  } else {
    member_info.local_addr = _[kClientConstruct].meta_client_address;
    member_info.local_addr += ":";
    member_info.local_addr += std::to_string(member_id);
  }
  member_info.member_type = type;
  for (uint32_t i = 0; i < member_info.cluster_member_num; i++) {
    std::string m = _[kClientConstruct].meta_client_address;
    m += ":" + std::to_string(i);
    member_info.members.insert(make_pair(m, ClusterMemberStatus::kInit));
  }
}

static void ConstructDevices(std::vector<DeviceInfo> &devices, ClusterSeverTestCase type, int32_t client_id) {
  std::string ipaddr = _[type].meta_device_address;
  ipaddr += ":";
  ipaddr += std::to_string(client_id);
  for (int i = 0; i < _[type].device_num; i++) {
    DeviceInfo d(1, i);
    d.SetHostIp(ipaddr + ":" + std::to_string(i/_[type].node_device_num));
    devices.emplace_back(d);
  }
}

static void ConstructDevices(std::vector<DeviceInfo> &devices, ClusterSeverTestCase type) {
  for (int i = 1; i < _[type].device_num + 1; i++) {
    DeviceInfo d(1, i);
    d.SetHostIp(_[type].meta_device_address);
    devices.emplace_back(d);
  }
}

static void ConstructChief(ClusterChiefData &chief) {
  ClusterMemberInfo m;
  std::vector<DeviceInfo> devices;

  ConstructMemberInfo(ClusterMemberType::kChief, 0, m);
  ConstructDevices(devices, kClientConstruct);

  chief.Init(m, devices);

  const std::vector<ClusterNodeInfo> &result = chief.GetNodeList();

  ASSERT_EQ(result.size(), _[kClientConstruct].device_num + 1);
  ASSERT_EQ(result[0].node_type, ClusterNodeType::kHost);
  ASSERT_STREQ(result[0].ipaddr.c_str(), _[kClientConstruct].server_address.c_str());

  for (uint32_t i = 1; i < result.size(); i++) {
    ASSERT_EQ(result[i].node_type, ClusterNodeType::kDevice);
    std::string addr = _[kClientConstruct].meta_device_address;
    ASSERT_STREQ(result[i].ipaddr.c_str(), addr.c_str());
  }
}

static void ConstructMember(int member_id, ClusterMemberData &member) {
  ClusterMemberInfo m;
  std::vector<DeviceInfo> devices;

  ConstructMemberInfo(ClusterMemberType::kMember, member_id, m);
  ConstructDevices(devices, kClientConstruct);

  member.Init(m, devices);

  const std::vector<ClusterNodeInfo> &result = member.GetNodeList();

  ASSERT_EQ(result.size(), _[kClientConstruct].device_num + 1);
  ASSERT_EQ(result[0].node_type, ClusterNodeType::kHost);
  std::string local_addr = _[kClientConstruct].meta_client_address;
  local_addr += ":";
  local_addr += std::to_string(member_id);

  ASSERT_STREQ(result[0].ipaddr.c_str(), local_addr.c_str());

  for (uint32_t i = 1; i < result.size(); i++) {
    ASSERT_EQ(result[i].node_type, ClusterNodeType::kDevice);
    std::string addr = _[kClientConstruct].meta_device_address;
    ASSERT_STREQ(result[i].ipaddr.c_str(), addr.c_str());
  }
}

TEST_F(STESTClusterServer, run_cluster_construct) {
  ClusterChiefData chief;
  ClusterMemberData member;
  ConstructChief(chief);
  ConstructMember(0, member);
}

static void ClusterStartClient() {
  ClusterClient client;
  auto ret = client.CreateClient(kClusterServeTestCase[kClientCreate].server_address);
  ASSERT_TRUE(ret == SUCCESS);
}

TEST_F(STESTClusterServer, run_cluster_client_create) {
  // setup
  ClusterServer server;

  const std::string server_address(kClusterServeTestCase[kClientCreate].server_address);

  auto ret = server.StartClusterServer(server_address);
  ASSERT_EQ(ret, SUCCESS);

  std::unique_ptr<std::thread[]> threads(new std::thread[kClusterServeTestCase[kClientCreate].client_num]);

  for (int i = 0; i < kClusterServeTestCase[kClientCreate].client_num; i++) {
    threads[i] = std::move(std::thread(ClusterStartClient));
  }

  for (int i = 0; i < kClusterServeTestCase[kClientCreate].client_num; i++) {
    threads[i].join();
  }
  server.StopClusterServer();
  ASSERT_TRUE(server.GetThread().joinable() == false);
}

static void ClusterStartClientAndSendMsg(int client_id) {
  // setup
  ClusterClient client;
  ClusterMemberData &member = ClusterMemberData::GetInstance();

  auto ret = client.CreateClient(_[kClientMsg].server_address);
  ASSERT_TRUE(ret == SUCCESS);
  ConstructMember(client_id, member);

  // test
  ASSERT_TRUE(client.RegisterMemberToChief() == SUCCESS);
  int cnt = 20;
  while (cnt--) {
    if (client.QueryAllNodes() == SUCCESS) {
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(500));
  }

  ASSERT_EQ(member.GetNodeList().size(), (_[kClientMsg].client_num + 1) * (_[kClientMsg].device_num + 1));
  ASSERT_TRUE(client.RegisterFinished() == SUCCESS);
}

TEST_F(STESTClusterServer, run_cluster_client_msg) {
  // setup
  ClusterServer server;
  ClusterChiefData &chief = ClusterChiefData::GetInstance();

  setenv("RANK_ID", "1", 1);
  const std::string server_address(kClusterServeTestCase[kClientMsg].server_address);
  auto ret = server.StartClusterServer(server_address);
  ASSERT_EQ(ret, SUCCESS);

  auto &rank_parser = RankParser::GetInstance();
  ret = rank_parser.Init(kHcclJsonTestInfo, kDepolyJsonTestInfo);
  ASSERT_TRUE(ret == SUCCESS);

  ConstructChief(chief);

  // test
  std::unique_ptr<std::thread[]> threads(new std::thread[kClusterServeTestCase[kClientMsg].client_num]);
  for (int i = 0; i < kClusterServeTestCase[kClientMsg].client_num; i++) {
    threads[i] = std::move(std::thread(ClusterStartClientAndSendMsg, i));
  }

  for (int i = 0; i < kClusterServeTestCase[kClientMsg].client_num; i++) {
    threads[i].join();
  }

  server.StopClusterServer();
  unsetenv("RANK_ID");
  ASSERT_TRUE(chief.IsFinished());
  ASSERT_TRUE(server.GetThread().joinable() == false);
}

#undef _

TEST_F(STESTClusterServer, run_cluster_create_chief_manger) {
  ClusterManagerFactory factory;
  setenv("HELP_CLUSTER", kClusterJsonTestEnv.c_str(), 1);
  const std::string &chief_local_addr = "0.0.0.0:50051";
  std::vector<DeviceInfo> devices;
  ConstructDevices(devices, kClientConstruct);
  setenv("RANK_ID", "1", 1);
  auto ret = factory.Create(chief_local_addr, devices);
  ASSERT_NE(ret, nullptr);
  ClusterServer::GetInstance().StopClusterServer();

  const std::string &member_local_addr = "10.0.0.1:0";
  ret = factory.Create(member_local_addr, devices);
  ASSERT_NE(ret, nullptr);
  ClusterServer::GetInstance().StopClusterServer();
  unsetenv("RANK_ID");
  unsetenv("HELP_CLUSTER");
}

TEST_F(STESTClusterServer, run_domain_env_failed) {
  CommDomainManager domain;
  const std::string &chief_local_addr = "0.0.0.0";
  std::vector<DeviceInfo> devices;
  ConstructDevices(devices, kClientConstruct);

  auto ret = domain.Init(chief_local_addr, devices);
  ASSERT_NE(ret,SUCCESS);
}

TEST_F(STESTClusterServer, run_parser_fail) {
  RankParser parser;
  std::string hccl_cluster_info = {};
  std::string model_deploy_info = {};
  Status ret = parser.ParseClusterInfo(hccl_cluster_info, model_deploy_info);
  ASSERT_NE(ret,SUCCESS);
  ret = parser.ParseClusterInfo(kHcclJsonTestInfo, model_deploy_info);
  ASSERT_NE(ret,SUCCESS);
}

TEST_F(STESTClusterServer, run_chief_info_fail) {
  std::string chief_ip,chief_port;
  ClusterMemberInfo member_info;
  member_info.chief_addr = "192.168.1.38";
  std::vector<DeviceInfo> devices;
  std::unique_ptr<ClusterManager> member;
  member = std::unique_ptr<ClusterManager>(new (std::nothrow) ClusterChiefManager(member_info, devices));
  ASSERT_EQ(member->GetChiefInfo(chief_ip, chief_port), FAILED);
  member = std::unique_ptr<ClusterManager>(new (std::nothrow) ClusterMemberManager(member_info, devices));
  ASSERT_EQ(member->GetChiefInfo(chief_ip, chief_port), FAILED);
  member_info.chief_addr = "192.168.1.38:1";
  member = std::unique_ptr<ClusterManager>(new (std::nothrow) ClusterChiefManager(member_info, devices));
  ASSERT_EQ(member->GetChiefInfo(chief_ip, chief_port), SUCCESS);
  member = std::unique_ptr<ClusterManager>(new (std::nothrow) ClusterMemberManager(member_info, devices));
  ASSERT_EQ(member->GetChiefInfo(chief_ip, chief_port), SUCCESS);
}

static void CreateClient(int client_id) {
  CommDomainManager domain;
  std::vector<DeviceInfo> devices;
  ConstructDevices(devices, kCommDomain, client_id);
  std::string client_base_addr = kClusterServeTestCase[kCommDomain].meta_client_address;
  std::string client_local_addr = client_base_addr + ":" + std::to_string(client_id - 1);

  ClusterManagerFactory factory;
  auto worker = factory.Create(client_local_addr, devices);
  ASSERT_NE(worker, nullptr);

  worker->SetTimeout(5);
  worker->SetWaitInterval(1);

  Status ret = worker->Init();
  //ASSERT_EQ(ret, SUCCESS);

  std::string chief_ip,chief_port;
  ASSERT_EQ(worker->GetChiefInfo(chief_ip, chief_port), SUCCESS);

  std::vector<DeviceInfo> cluster_devices;
  domain.TransClusterNodes(worker->GetNodeList(), cluster_devices);

  std::string rank_table;
  ret = domain.GenerateRankTable(cluster_devices, rank_table);
  ASSERT_EQ(ret, SUCCESS);
}

static void CreateServer() {
  CommDomainManager domain;
  const std::string &chief_local_addr = kClusterServeTestCase[kCommDomain].server_address;
  std::vector<DeviceInfo> devices;
  ConstructDevices(devices, kCommDomain, 0);

  ClusterManagerFactory factory;
  auto worker = factory.Create(chief_local_addr, devices);
  ASSERT_NE(worker, nullptr);

  worker->SetTimeout(5);
  worker->SetWaitInterval(1);

  Status ret = worker->Init();
  ASSERT_EQ(ret, SUCCESS);

  std::vector<DeviceInfo> cluster_devices;
  domain.TransClusterNodes(worker->GetNodeList(), cluster_devices);

  std::string rank_table;
  ret = domain.GenerateRankTable(cluster_devices, rank_table);
  ASSERT_EQ(ret, SUCCESS);
}

TEST_F(STESTClusterServer, run_comm_domain) {
  setenv("HELP_CLUSTER", kClusterJsonTestEnv.c_str(), 1);
  auto &rank_parser = RankParser::GetInstance();
  auto ret = rank_parser.Init(kHcclJsonTestInfo, kDepolyJsonTestInfo);
  ASSERT_TRUE(ret == SUCCESS);

  auto pid = fork();
  if (pid == 0) {
    setenv("RANK_ID", "0", 1);
    std::thread server_threads(CreateServer);
    server_threads.join();
    unsetenv("RANK_ID");
    _exit(0);
  }

  setenv("RANK_ID", "1", 1);
  std::unique_ptr<std::thread[]> client_threads(new std::thread[kClusterServeTestCase[kCommDomain].client_num]);
  for (int i = 0; i < kClusterServeTestCase[kCommDomain].client_num; i++) {
    client_threads[i] = std::move(std::thread(CreateClient, i + 1));
  }

  for (int i = 0; i < kClusterServeTestCase[kCommDomain].client_num; i++) {
    client_threads[i].join();
  }
  (void)SubprocessManager::GetInstance().ShutdownSubprocess(pid);
  //server_threads.join();
  unsetenv("RANK_ID");
  unsetenv("HELP_CLUSTER");
}

TEST_F(STESTClusterServer, work_repeat_register) {
  ClusterChiefData &chief = ClusterChiefData::GetInstance();
  ClusterNodeInfo node_info = {ClusterNodeType::kHost, "0.0.0.0:50051", {1,2}, 0, 123};
  Status ret = chief.AddNode(node_info);
  ASSERT_EQ(ret, FAILED);
}
//
//TEST_F(STESTClusterServer, run_generate_rank_table_from_clusterSpec) {
//  CommDomainManager domain;
//  std::vector<EsNodeCfg> vec_cfg1;
//  std::vector<EsNodeCfg> vec_cfg2;
//  std::string ctrl_ip1 = "127.0.0.1";
//  std::vector<EsNodeCfg> vec_es_node_cfg;
//  NetworkInfo ctrl_panel;
//  ctrl_panel.ipaddr = ctrl_ip1;
//  ctrl_panel.available_ports = "3000~5000";
//  NetworkInfo data_panel;
//  data_panel.ipaddr = ctrl_ip1;
//  data_panel.available_ports = "3000~5000";
//  EsNodeCfg es_node_cfg = {"ps", 0, ctrl_panel, data_panel};
//  vec_es_node_cfg.emplace_back(es_node_cfg);
//  vec_cfg1.emplace_back(es_node_cfg);
//  ClusterSpec::GetInstance().ps_nodes_by_ctrl_ip_[ctrl_ip1] = vec_es_node_cfg;
//  ClusterSpec::GetInstance().ps_nodes_by_data_ip_[ctrl_ip1] = vec_es_node_cfg;
//  std::string ctrl_ip2 = "127.0.0.2";
//  std::vector<EsNodeCfg> vec_es_node_cfg2;
//  NetworkInfo ctrl_panel2;
//  ctrl_panel2.ipaddr = ctrl_ip2;
//  ctrl_panel2.available_ports = "2000~5000";
//  NetworkInfo data_panel2;
//  data_panel2.ipaddr = ctrl_ip2;
//  data_panel2.available_ports = "2000~5000";
//  EsNodeCfg es_node_cfg2 = {"worker", 0, ctrl_panel2, data_panel2};
//  vec_es_node_cfg2.emplace_back(es_node_cfg2);
//  vec_cfg2.emplace_back(es_node_cfg2);
//  ClusterSpec::GetInstance().worker_nodes_by_ctrl_ip_[ctrl_ip2] = vec_es_node_cfg2;
//  ClusterSpec::GetInstance().worker_nodes_by_data_ip_[ctrl_ip2] = vec_es_node_cfg2;
//  EsClusterCfg esClusterCfg;
//  esClusterCfg.ps_nodes = vec_cfg1;
//  esClusterCfg.worker_nodes = vec_cfg2;
//  esClusterCfg.ps_num = 1;
//  esClusterCfg.worker_num = 1;
//  ClusterSpec::GetInstance().cluster_cfg_ = esClusterCfg;
//  ClusterSpec::GetInstance().cluster_spec_ = "ClusterSpec";
//
//  DeviceInfo device_info(0, NPU, 0);
//  device_info.SetHostIp("127.0.0.2");
//  ResourceManager::GetInstance().device_info_map_[0][0][NPU] = &device_info;
//  DeployerProxy::GetInstance().worker_node_ids_ = {0};
//  ResourceManager::GetInstance().AddWorkerResources();
//
//  std::vector<DeviceInfo> device_list;
//  std::string rank_table = "";
//  auto ret = domain.GenerateRankTable(device_list, rank_table);
//  ASSERT_EQ(ret, SUCCESS);
//
//  ClusterSpec::GetInstance().Finalize();
//  DeployerProxy::GetInstance().Finalize();
//  ResourceManager::GetInstance().device_info_map_.clear();
//  ResourceManager::GetInstance().Finalize();
//}

// 验证FlowTag同步功能
// cluster_0: Prompt, rank_id: [0, 1]
// cluster_1: Decoder, rank_id: [2, 3]
// sync_kv_0(FlowSend)@Rank0 ->  sync_kv_0(FlowRecv)@Rank2
// sync_kv_1(FlowSend)@Rank1 ->  sync_kv_1(FlowRecv)@Rank3
// pull_req_0(FlowRecv)@Rank0 <-  pull_req_0(FlowSend)@Rank2
// pull_req_1(FlowRecv)@Rank1 <-  pull_req_0(FlowSend)@Rank3
TEST_F(STESTClusterServer, ResolveFlowClusterTags) {
  ClusterServer dumb_server;  // 执行前检测端口是否可用
  if (dumb_server.StartClusterServer("0.0.0.0:50051") != SUCCESS) {
    GELOGE(FAILED, "50051 is unavailable, skip this test");
    return;
  }
  dumb_server.StopClusterServer();

  setenv("HELP_CLUSTER", kClusterJsonTestEnv.c_str(), 1);
  FlowClusterTags prompt_flow_tags;
  {
    prompt_flow_tags.cluster_name = "Prompt";
    prompt_flow_tags.max_tag_id = 20000;
    FlowTagInfo sync_kv_0;
    sync_kv_0.rank_id = 0;
    sync_kv_0.tag_name = "sync_kv_0";
    FlowTagInfo sync_kv_1;
    sync_kv_1.rank_id = 1;
    sync_kv_1.tag_name = "sync_kv_1";

    FlowTagInfo pull_req_0;
    pull_req_0.rank_id = 0;
    pull_req_0.tag_name = "pull_req_0";
    FlowTagInfo pull_req_1;
    pull_req_1.rank_id = 1;
    pull_req_1.tag_name = "pull_req_1";

    prompt_flow_tags.flow_sends.emplace_back(std::move(sync_kv_0));
    prompt_flow_tags.flow_sends.emplace_back(std::move(sync_kv_1));
    prompt_flow_tags.flow_recvs.emplace_back(std::move(pull_req_0));
    prompt_flow_tags.flow_recvs.emplace_back(std::move(pull_req_1));
  }
  FlowClusterTags decoder_flow_tags;
  {
    decoder_flow_tags.cluster_name = "Decoder";
    decoder_flow_tags.max_tag_id = 10000;
    FlowTagInfo sync_kv_0;
    sync_kv_0.rank_id = 2;
    sync_kv_0.tag_name = "sync_kv_0";
    FlowTagInfo sync_kv_1;
    sync_kv_1.rank_id = 3;
    sync_kv_1.tag_name = "sync_kv_1";

    FlowTagInfo pull_req_0;
    pull_req_0.rank_id = 2;
    pull_req_0.tag_name = "pull_req_0";
    FlowTagInfo pull_req_1;
    pull_req_1.rank_id = 3;
    pull_req_1.tag_name = "pull_req_1";
    decoder_flow_tags.flow_recvs.emplace_back(std::move(sync_kv_0));
    decoder_flow_tags.flow_recvs.emplace_back(std::move(sync_kv_1));
    decoder_flow_tags.flow_sends.emplace_back(std::move(pull_req_0));
    decoder_flow_tags.flow_sends.emplace_back(std::move(pull_req_1));
  }

  // 1. start as chief
  Status chief_ret;
  FlowClusterManager chief_flow_cluster_manager;
  std::thread chief_th([&]() {
    chief_ret = chief_flow_cluster_manager.ResolveFlowTags(prompt_flow_tags);
  });

  bool is_chief = false;
  for (int32_t i = 0; i < 1; ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    is_chief = chief_flow_cluster_manager.IsChief();
    if (is_chief) {
      break;
    }
  }
  if (!is_chief) {  // 防止环境原因, 端口被占用
    chief_th.join();
    return;
  }

  // 2. start as member
  Status member_ret;
  FlowClusterManager member_flow_cluster_manager;
  std::thread member_th([&]() {
    member_ret = member_flow_cluster_manager.ResolveFlowTags(decoder_flow_tags);
  });

  // 3. wait sync finish
  chief_th.join();
  member_th.join();

  ASSERT_FALSE(member_flow_cluster_manager.IsChief());
  EXPECT_EQ(chief_ret, SUCCESS);
  EXPECT_EQ(member_ret, SUCCESS);
  EXPECT_EQ(prompt_flow_tags.flow_sends[0].rank_id, 0U);
  EXPECT_EQ(prompt_flow_tags.flow_sends[0].peer_rank_id, 2U);
  EXPECT_EQ(prompt_flow_tags.flow_sends[1].rank_id, 1U);
  EXPECT_EQ(prompt_flow_tags.flow_sends[1].peer_rank_id, 3U);
  EXPECT_EQ(prompt_flow_tags.flow_recvs[0].rank_id, 0U);
  EXPECT_EQ(prompt_flow_tags.flow_recvs[0].peer_rank_id, 2U);
  EXPECT_EQ(prompt_flow_tags.flow_recvs[1].rank_id, 1U);
  EXPECT_EQ(prompt_flow_tags.flow_recvs[1].peer_rank_id, 3U);
  EXPECT_EQ(decoder_flow_tags.flow_sends[0].rank_id, 2U);
  EXPECT_EQ(decoder_flow_tags.flow_sends[0].peer_rank_id, 0U);
  EXPECT_EQ(decoder_flow_tags.flow_sends[1].rank_id, 3U);
  EXPECT_EQ(decoder_flow_tags.flow_sends[1].peer_rank_id, 1U);
  EXPECT_EQ(decoder_flow_tags.flow_recvs[0].rank_id, 2U);
  EXPECT_EQ(decoder_flow_tags.flow_recvs[0].peer_rank_id, 0U);
  EXPECT_EQ(decoder_flow_tags.flow_recvs[1].rank_id, 3U);
  EXPECT_EQ(decoder_flow_tags.flow_recvs[1].peer_rank_id, 1U);

  unsetenv("HELP_CLUSTER");
}

TEST_F(STESTClusterServer, ResolveFlowTags_FastQuit) {
  ClusterServer dumb_server;  // 执行前检测端口是否可用
  if (dumb_server.StartClusterServer("0.0.0.0:50051") != SUCCESS) {
    GELOGE(FAILED, "50051 is unavailable, skip this test");
    return;
  }
  dumb_server.StopClusterServer();

  FlowClusterManager chief_flow_cluster_manager;
  FlowClusterManager member_flow_cluster_manager;

  FlowClusterTags prompt_flow_tags;
  {
    prompt_flow_tags.cluster_name = "Prompt";
    prompt_flow_tags.max_tag_id = 20000;
    FlowTagInfo sync_kv_0;
    sync_kv_0.rank_id = 1;
    sync_kv_0.tag_name = "sync_kv_0";
    prompt_flow_tags.flow_sends.emplace_back(std::move(sync_kv_0));
  }

  FlowClusterTags decoder_flow_tags;
  {
    decoder_flow_tags.cluster_name = "Decoder";
    decoder_flow_tags.max_tag_id = 10000;
    FlowTagInfo pull_req_0;
    pull_req_0.rank_id = 0;
    pull_req_0.tag_name = "pull_req_0";
    decoder_flow_tags.flow_sends.emplace_back(std::move(pull_req_0));
  }
  setenv("HELP_CLUSTER", kClusterJsonTestEnv.c_str(), 1);

  Status chief_ret;
  Status member_ret;
  std::thread chief_th([&]() {
    chief_ret = chief_flow_cluster_manager.ResolveFlowTags(prompt_flow_tags);
  });

  bool is_chief = false;
  for (int32_t i = 0; i < 30; ++i) {
    is_chief = chief_flow_cluster_manager.IsChief();
    if (is_chief) {
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
  }
  if (!is_chief) {  // 防止环境原因, 端口被占用
    chief_th.join();
    return;
  }

  std::thread member_th([&]() {
    member_ret = member_flow_cluster_manager.ResolveFlowTags(decoder_flow_tags);
  });
  chief_th.join();
  member_th.join();
  EXPECT_NE(chief_ret, SUCCESS);
  EXPECT_NE(member_ret, SUCCESS);

  unsetenv("HELP_CLUSTER");
}

TEST_F(STESTClusterServer, CheckStatus) {
  auto status = ::grpc::Status(grpc::StatusCode::OK, "ok");
  auto ret = ClusterGrpcClient::CheckStatus(status);
  EXPECT_EQ(ret, SUCCESS);

  status = ::grpc::Status(grpc::StatusCode::CANCELLED, "failed");
  ret = ClusterGrpcClient::CheckStatus(status);
  EXPECT_EQ(ret, FAILED);
  ret = ClusterGrpcClient::CheckStatus(status, false);
  EXPECT_EQ(ret, FAILED);
}

TEST_F(STESTClusterServer, GenerateNewRankTableFromClusterSpec_Success) {
  std::string es_config_file = PathUtils::Join(
      {EnvPath().GetAirBasePath(), "tests/st/st_run_data/json/helper_runtime/host/cluster_spec.json"});
  setenv("ESCLUSTER_CONFIG_PATH", es_config_file.c_str(), 1);
  EXPECT_EQ(ClusterSpec::GetInstance().InitClusterSpec(), SUCCESS);

  DeviceInfo device_info(0, NPU, 0);
  device_info.SetHostIp("127.0.0.1");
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
      {EnvPath().GetAirBasePath(), "tests/st/st_run_data/json/helper_runtime/host/rank_table_file_version_1_2.json"});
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
}  // namespace ge
