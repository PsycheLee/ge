/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include <cstdlib>

#include <gtest/gtest.h>

#include "macro_utils/dt_public_scope.h"
#include "deploy/hcom/cluster/cluster_data.h"
#include "deploy/hcom/cluster/cluster_manager.h"
#include "deploy/hcom/cluster/cluster_server.h"
#include "macro_utils/dt_public_unscope.h"

#include "deploy/hcom/cluster/cluster_client.h"

namespace ge {
class ClusterClientTest : public testing::Test {
 protected:
  void SetUp() override {
    setenv("RANK_ID", "0", 1);
  }
  void TearDown() override {
    unsetenv("RANK_ID");
  }
};

namespace {
const std::string kClusterJsonTestEnv =
    "{\"chief\":\"0.0.0.0:50051\"}";

}  // namespace

TEST_F(ClusterClientTest, TestRegisterMemberFailed) {
  auto &chief_data = ClusterChiefData::GetInstance();
  chief_data.member_info_.cluster_member_num = 1;

  ClusterClient client;
  EXPECT_EQ(client.CreateClient("127.0.0.1:6666"), SUCCESS);
  EXPECT_EQ(client.RegisterMemberToChief(), FAILED);
}

TEST_F(ClusterClientTest, TestQueryAllNodesFailed) {
  auto &chief_data = ClusterChiefData::GetInstance();
  chief_data.member_info_.cluster_member_num = 1;

  ClusterClient client;
  EXPECT_EQ(client.CreateClient("127.0.0.1:6666"), SUCCESS);
  EXPECT_EQ(client.QueryAllNodes(), FAILED);
}

TEST_F(ClusterClientTest, TestWaitWorkerTimeout) {
  // construct chief
  std::string help_clu = R"({"chief":"0.0.0.0:50051","worker":["0.0.0.0:1"]})";
  setenv("HELP_CLUSTER", help_clu.c_str(), 1);
  std::vector<DeviceInfo> devices;
  DeviceInfo device_info(1, 0);
  device_info.SetHostIp("10.0.0.1");
  devices.emplace_back(device_info);
  ClusterManagerFactory factory;
  auto chief_manager = factory.Create("0.0.0.0", devices);
  ASSERT_NE(chief_manager, nullptr);
  chief_manager->SetTimeout(1);
  chief_manager->SetWaitInterval(1);
  // Wait worker Timeout
  ASSERT_EQ(chief_manager->Init(), FAILED);
}

TEST_F(ClusterClientTest, TestInitSuccess) {
  // construct chief
  setenv("HELP_CLUSTER", kClusterJsonTestEnv.c_str(), 1);
  std::vector<DeviceInfo> devices;
  DeviceInfo device_info(1, 0);
  device_info.SetHostIp("10.0.0.1");
  devices.emplace_back(device_info);
  ClusterManagerFactory factory;
  auto chief_manager = factory.Create("0.0.0.0", devices);
  ASSERT_NE(chief_manager, nullptr);
  chief_manager->SetTimeout(10);
  chief_manager->SetWaitInterval(1);

  ASSERT_EQ(chief_manager->Init(), SUCCESS);
}

TEST_F(ClusterClientTest, CheckStatus) {
  auto status = ::grpc::Status(grpc::StatusCode::OK, "ok");
  auto ret = ClusterGrpcClient::CheckStatus(status);
  EXPECT_EQ(ret, SUCCESS);

  status = ::grpc::Status(grpc::StatusCode::CANCELLED, "failed");
  ret = ClusterGrpcClient::CheckStatus(status);
  EXPECT_EQ(ret, FAILED);
}

TEST_F(ClusterClientTest, GrpcClientErrorHandle) {
  ClusterClient::GrpcClientErrorHandle(1, "process failed");
  ClusterClient::GrpcClientErrorHandle(1, "process failed", false);
}
}  // namespace ge
