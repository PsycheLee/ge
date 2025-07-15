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
#include <gmock/gmock.h>

#include "deploy/hcom/cluster/cluster_data.h"

namespace ge {
class ClusterDataTest : public testing::Test {
 public:
  ClusterDataTest() {}

 protected:
  void SetUp() override {}
  void TearDown() override {}
};

struct ClusterDataTestConfig {
  const std::string server_address;
  const uint32_t client_num;
  const std::string meta_client_address;
  const std::string meta_device_address;
  const uint32_t device_num;
};

static ClusterDataTestConfig kClusterDataTestCase = {
  server_address : "0.0.0.0:50051",
  client_num : 10,
  meta_client_address : "10.0.0.1",
  meta_device_address : "10.0.0.2",
  device_num : 10,
};

static void ConstructMemberInfo(ClusterMemberType type, uint32_t member_id, ClusterMemberInfo &member_info) {
  member_info.chief_addr = kClusterDataTestCase.server_address;
  member_info.cluster_member_num = kClusterDataTestCase.client_num + 1;
  if (type == ClusterMemberType::kChief) {
    member_info.local_addr = kClusterDataTestCase.server_address;
  } else {
    member_info.local_addr = kClusterDataTestCase.meta_client_address;
    member_info.local_addr += ":";
    member_info.local_addr += std::to_string(member_id);
  }
  member_info.member_type = type;
  for (uint32_t i = 0; i < member_info.cluster_member_num; i++) {
    std::string m = kClusterDataTestCase.meta_client_address;
    m += ":" + std::to_string(i);
    member_info.members.emplace(make_pair(m, ClusterMemberStatus::kInit));
  }
}

static void ConstructDevices(std::vector<DeviceInfo> *devices) {
  for (uint32_t i = 0; i < kClusterDataTestCase.device_num; i++) {
    DeviceInfo d(1, i);
    d.SetHostIp(kClusterDataTestCase.meta_device_address);
    d.SetDgwPort(i);
    devices->emplace_back(d);
  }
}

static void ConstructChief(ClusterChiefData *chief) {
  ClusterMemberInfo m;
  std::vector<DeviceInfo> devices;

  ConstructMemberInfo(ClusterMemberType::kChief, 0, m);
  ConstructDevices(&devices);

  chief->Init(m, devices);

  const std::vector<ClusterNodeInfo> &result = chief->GetNodeList();

  ASSERT_EQ(result.size(), kClusterDataTestCase.device_num + 1);
  ASSERT_EQ(result[0].node_type, ClusterNodeType::kHost);
  ASSERT_STREQ(result[0].ipaddr.c_str(), kClusterDataTestCase.server_address.c_str());

  for (uint32_t i = 1; i < result.size(); i++) {
    ASSERT_EQ(result[i].node_type, ClusterNodeType::kDevice);
    std::string addr = kClusterDataTestCase.meta_device_address;
    ASSERT_STREQ(result[i].ipaddr.c_str(), addr.c_str());
  }
}

static void ConstructMember(ClusterMemberData *member, uint32_t member_id) {
  ClusterMemberInfo m;
  std::vector<DeviceInfo> devices;

  ConstructMemberInfo(ClusterMemberType::kMember, member_id, m);
  ConstructDevices(&devices);

  member->Init(m, devices);

  const std::vector<ClusterNodeInfo> &result = member->GetNodeList();

  ASSERT_EQ(result.size(), kClusterDataTestCase.device_num + 1);
  ASSERT_EQ(result[0].node_type, ClusterNodeType::kHost);
  std::string local_addr = kClusterDataTestCase.meta_client_address;
  local_addr += ":";
  local_addr += std::to_string(member_id);

  ASSERT_STREQ(result[0].ipaddr.c_str(), local_addr.c_str());

  for (uint32_t i = 1; i < result.size(); i++) {
    ASSERT_EQ(result[i].node_type, ClusterNodeType::kDevice);
    std::string addr = kClusterDataTestCase.meta_device_address;
    ASSERT_STREQ(result[i].ipaddr.c_str(), addr.c_str());
  }
}

TEST_F(ClusterDataTest, run_cluster_data_construct) {
  ClusterChiefData chief;
  ClusterMemberData member;
  ConstructChief(&chief);
  ConstructMember(&member, 0);
}

TEST_F(ClusterDataTest, add_node_not_register) {
  ClusterChiefData chief;
  ClusterNodeInfo node{};
  auto ret = chief.AddNode(node);
  ASSERT_NE(ret, SUCCESS);
}
}  // namespace ge
