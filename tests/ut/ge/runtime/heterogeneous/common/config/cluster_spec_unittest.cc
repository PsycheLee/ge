/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include <gtest/gtest.h>
#include <vector>
#include <string>
#include <stdlib.h>

#include "framework/common/debug/ge_log.h"
#include "external/ge/ge_error_codes.h"
#include "common/env_path.h"

#include "macro_utils/dt_public_scope.h"
#include "common/config/cluster_spec.h"
#include "macro_utils/dt_public_unscope.h"

using namespace std;
namespace ge {
class UtClusterSpec : public testing::Test {
 public:
  UtClusterSpec() {}

 protected:
  void SetUp() override {}
  void TearDown() override {}
  const std::string data_path = PathUtils::Join({EnvPath().GetAirBasePath(), "tests/ut/ge/runtime/data"});
};

TEST_F(UtClusterSpec, InitClusterSpec_Sucess) {
  ClusterSpec cluster_spec;
  ASSERT_EQ(cluster_spec.InitClusterSpec(), SUCCESS);

  // psNum is invalid
  std::string real_path = PathUtils::Join({data_path, "wrong_value/host/cluster_spec.json"});
  setenv("ESCLUSTER_CONFIG_PATH", real_path.c_str(), 1);
  auto ret_1 = ClusterSpec::GetInstance().InitClusterSpec();
  ASSERT_EQ(ret_1, ACL_ERROR_GE_PARAM_INVALID);

  // workerNum is invalid
  real_path = PathUtils::Join({data_path, "wrong_value/host/cluster_spec2.json"});
  setenv("ESCLUSTER_CONFIG_PATH", real_path.c_str(), 1);
  auto ret_2 = ClusterSpec::GetInstance().InitClusterSpec();
  ASSERT_EQ(ret_2, ACL_ERROR_GE_PARAM_INVALID);

  real_path = PathUtils::Join({data_path, "valid/host/cluster_spec.json"});
  setenv("ESCLUSTER_CONFIG_PATH", real_path.c_str(), 1);
  auto ret_3 = ClusterSpec::GetInstance().InitClusterSpec();
  ASSERT_EQ(ret_3, SUCCESS);
  auto node1 = ClusterSpec::GetInstance().GetAllNodesByType(EsNodeType::PS);
  ASSERT_EQ(node1.size(), 1);
  auto node2 = ClusterSpec::GetInstance().GetAllNodesByType(EsNodeType::WORKER);
  ASSERT_EQ(node2.size(), 1);
  ClusterSpec::GetInstance().init_flag_ = false;
  ClusterSpec::GetInstance().Finalize();
  unsetenv("ESCLUSTER_CONFIG_PATH");
}

TEST_F(UtClusterSpec, InitClusterSpec_InvalidFormat) {
  ClusterSpec cluster_spec;
  // json format is invalid
  std::string real_path = PathUtils::Join({data_path, "wrong_value/host/cluster_invaid_format.json"});
  setenv("ESCLUSTER_CONFIG_PATH", real_path.c_str(), 1);
  auto ret = cluster_spec.InitClusterSpec();
  ASSERT_EQ(ret, ACL_ERROR_GE_PARAM_INVALID);

  // without psNum
  real_path = PathUtils::Join({data_path, "wrong_value/host/cluster_without_ps_num.json"});
  setenv("ESCLUSTER_CONFIG_PATH", real_path.c_str(), 1);
  ret = cluster_spec.InitClusterSpec();
  ASSERT_EQ(ret, ACL_ERROR_GE_PARAM_INVALID);
  // without workerNum
  real_path = PathUtils::Join({data_path, "wrong_value/host/cluster_without_worker_num.json"});
  setenv("ESCLUSTER_CONFIG_PATH", real_path.c_str(), 1);
  ret = cluster_spec.InitClusterSpec();
  ASSERT_EQ(ret, ACL_ERROR_GE_PARAM_INVALID);
  unsetenv("ESCLUSTER_CONFIG_PATH");
}

TEST_F(UtClusterSpec, ParsePortsRange_Failed) {
  ClusterSpec cluster_spec;
  std::string ports_range = "3000~5000~7000";
  int32_t start_port = 0;
  int32_t end_port = 0;
  // PortsRange is invalid
  auto ret = cluster_spec.ParsePortsRange(ports_range, start_port, end_port);
  ASSERT_EQ(ret, ACL_ERROR_GE_PARAM_INVALID);
  ports_range = "invalid_num~invalid_num";
  ret = cluster_spec.ParsePortsRange(ports_range, start_port, end_port);
  ASSERT_EQ(ret, ACL_ERROR_GE_PARAM_INVALID);
  ports_range = "5000~3000";
  ret = cluster_spec.ParsePortsRange(ports_range, start_port, end_port);
  ASSERT_EQ(ret, ACL_ERROR_GE_PARAM_INVALID);
}

TEST_F(UtClusterSpec, ParsePortsRange_Ok) {
  ClusterSpec cluster_spec;
  int32_t start_port = 0;
  int32_t end_port = 0;
  const std::string ports_range2 = "3000~5000";
  auto ret = cluster_spec.ParsePortsRange(ports_range2, start_port, end_port);
  ASSERT_EQ(ret, SUCCESS);
  ClusterSpec::GetInstance().Finalize();
}

TEST_F(UtClusterSpec, GetPsNodesByCtrlIp_WrongCtrlIp) {
  ClusterSpec cluster_spec;
  string ctrl_ip1 = "172.16.10.124";
  std::vector<EsNodeCfg> vec_es_node_cfg;
  NetworkInfo ctrl_panel;
  NetworkInfo data_panel;
  EsNodeCfg es_node_cfg = {"ps", 0, ctrl_panel, data_panel};
  vec_es_node_cfg.emplace_back(es_node_cfg);
  cluster_spec.ps_nodes_by_ctrl_ip_[ctrl_ip1] = vec_es_node_cfg;

  string ctrl_ip = "172.16.10.20";
  auto es_node_cfg1 = cluster_spec.GetPsNodesByCtrlIp(ctrl_ip);
  ASSERT_EQ(es_node_cfg1.size(), 0);
  ClusterSpec::GetInstance().Finalize();
}

TEST_F(UtClusterSpec, GetPsNodesByCtrlIp_CorrectCtrlIp) {
  ClusterSpec cluster_spec;
  string ctrl_ip1 = "172.16.10.124";
  std::vector<EsNodeCfg> vec_es_node_cfg;
  NetworkInfo ctrl_panel;
  NetworkInfo data_panel;
  EsNodeCfg es_node_cfg = {"ps", 0, ctrl_panel, data_panel};
  vec_es_node_cfg.emplace_back(es_node_cfg);
  cluster_spec.ps_nodes_by_ctrl_ip_[ctrl_ip1] = vec_es_node_cfg;

  string ctrl_ip = "172.16.10.20";
  auto es_node_cfg1 = cluster_spec.GetPsNodesByCtrlIp(ctrl_ip);
  ASSERT_EQ(es_node_cfg1.size(), 0);
  ClusterSpec::GetInstance().Finalize();
}

TEST_F(UtClusterSpec, GetAvailPortsForDataPanel_BadCount) {
  ClusterSpec cluster_spec;
  std::string ports_range = "3000~7000";
  int32_t count = 5000;
  std::vector<int32_t> avail_ports = {};
  auto ret = cluster_spec.GetAvailPortsForDataPanel(ports_range, count, avail_ports);
  ASSERT_EQ(ret, ACL_ERROR_GE_PARAM_INVALID);
  ClusterSpec::GetInstance().Finalize();
}

TEST_F(UtClusterSpec, GetAvailPortsForDataPanel_CorrectCount) {
  ClusterSpec cluster_spec;
  std::string ports_range = "3000~7000";
  std::vector<int32_t> avail_ports = {};

  int32_t count = 100;
  auto ret = cluster_spec.GetAvailPortsForDataPanel(ports_range, count, avail_ports);
  ASSERT_EQ(ret, SUCCESS);
  ClusterSpec::GetInstance().Finalize();
}
}
