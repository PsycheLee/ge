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

#include "deploy/hcom/cluster/cluster_manager.h"
#include "deploy/hcom/cluster/cluster_parser.h"
#include "deploy/hcom/cluster/cluster_server.h"

namespace ge {

enum ClusterJsonTestCase {
  kRightJsonFormat = 0,
  kBadJsonFormat,
  kWithRepeatedIP,
  kWithUnknownMember,
  kWithoutWorker,
  kWithoutChief,
  kWithoutIP,
  kJsonTestCaseMax = kWithoutIP + 1
};

static const std::string kClusterJsonTestEnv[kJsonTestCaseMax] = {
    [kRightJsonFormat] = "{\"chief\":\"127.0.0.1:50051\",\"worker\":[\"10.2.1.1:1\",\"10.1.1.1:1\",\"10.1.2.1:1\"]}",
    [kBadJsonFormat] = "a",
    [kWithRepeatedIP] = "{\"chief\":\"127.0.0.1:50051\",\"worker\":[\"10.2.1.1:1\",\"10.1.2.1:1\",\"10.1.2.1:1\"]}",
    [kWithUnknownMember] = "{\"chief\":\"127.0.0.1:50051\",\"worker\":[\"10.2.1.1:1\",\"10.1.1.1:1\",\"10.1.3.1:1\"]}",
    [kWithoutWorker] = "{\"chief\":\"127.0.0.1:50051\"}",
    [kWithoutChief] = "{\"worker\":[\"10.2.1.1:1\",\"10.1.1.1:1\",\"10.1.2.1:1\"]}",
    [kWithoutIP] = "{\"chief\":\"\",\"worker\":[\"10.2.1.1:1\",\"10.1.1.1:1\",\"10.1.2.1:1\"]}"};

class ClusterParserTest : public testing::Test {
 public:
  ClusterParserTest() {}

 protected:
  void SetUp() override {}
  void TearDown() override {
    (void) ClusterServer::GetInstance().StopClusterServer();
  }
};

TEST_F(ClusterParserTest, run_cluster_parser_right_format) {
  // setup
  setenv("HELP_CLUSTER", kClusterJsonTestEnv[kRightJsonFormat].c_str(), 1);

  ClusterParser parser;
  ClusterMemberInfo member_info;
  member_info.local_addr = "127.0.0.1:50051";

  // test
  auto ret = parser.MemberParser(member_info);
  ASSERT_EQ(ret, SUCCESS);

  // check
  ASSERT_EQ(member_info.member_type, ClusterMemberType::kChief);
  ASSERT_STREQ(member_info.local_addr.c_str(), "127.0.0.1:50051");
  ASSERT_STREQ(member_info.chief_addr.c_str(), "127.0.0.1:50051");
  ASSERT_EQ(member_info.cluster_member_num, 4);

  auto it = member_info.members.find("10.2.1.1:1");
  ASSERT_TRUE(it != member_info.members.end());
  ASSERT_EQ(it->second, ClusterMemberStatus::kInit);

  it = member_info.members.find("10.1.1.1:1");
  ASSERT_TRUE(it != member_info.members.end());
  ASSERT_EQ(it->second, ClusterMemberStatus::kInit);

  it = member_info.members.find("10.1.2.1:1");
  ASSERT_TRUE(it != member_info.members.end());
  ASSERT_EQ(it->second, ClusterMemberStatus::kInit);

  it = member_info.members.find("10.1.2.3:1");
  ASSERT_TRUE(it == member_info.members.end());
  // TearDown
  unsetenv("HELP_CLUSTER");
}

TEST_F(ClusterParserTest, run_cluster_parser_repeated_ip) {
  // setup
  setenv("HELP_CLUSTER", kClusterJsonTestEnv[kWithRepeatedIP].c_str(), 1);

  ClusterParser parser;
  ClusterMemberInfo member_info;
  member_info.local_addr = "127.0.0.1:50051";

  // test
  auto ret = parser.MemberParser(member_info);
  ASSERT_NE(ret, SUCCESS);

  // TearDown
  unsetenv("HELP_CLUSTER");
}

TEST_F(ClusterParserTest, run_cluster_parser_unknown_member) {
  // setup
  setenv("HELP_CLUSTER", kClusterJsonTestEnv[kWithUnknownMember].c_str(), 1);

  ClusterParser parser;
  ClusterMemberInfo member_info;
  member_info.local_addr = "10.1.2.1";

  // test
  auto ret = parser.MemberParser(member_info);
  ASSERT_EQ(ret, SUCCESS);

  // TearDown
  unsetenv("HELP_CLUSTER");
}

TEST_F(ClusterParserTest, run_cluster_parser_with_out_worker) {
  // setup
  setenv("HELP_CLUSTER", kClusterJsonTestEnv[kWithoutWorker].c_str(), 1);

  ClusterParser parser;
  ClusterMemberInfo member_info;
  member_info.local_addr = "127.0.0.1:50051";

  // test
  auto ret = parser.MemberParser(member_info);
  ASSERT_EQ(ret, SUCCESS);

  // TearDown
  unsetenv("HELP_CLUSTER");
}

TEST_F(ClusterParserTest, run_cluster_parser_with_out_chief) {
  // setup
  setenv("HELP_CLUSTER", kClusterJsonTestEnv[kWithoutChief].c_str(), 1);

  ClusterParser parser;
  ClusterMemberInfo member_info;
  member_info.local_addr = "10.1.2.1";

  // test
  auto ret = parser.MemberParser(member_info);
  ASSERT_EQ(ret, FAILED);

  // TearDown
  unsetenv("HELP_CLUSTER");
}

TEST_F(ClusterParserTest, run_cluster_parser_with_out_ip) {
  // setup
  setenv("HELP_CLUSTER", kClusterJsonTestEnv[kWithoutIP].c_str(), 1);

  ClusterParser parser;
  ClusterMemberInfo member_info;
  member_info.local_addr = "10.1.2.1";

  // test
  auto ret = parser.MemberParser(member_info);
  ASSERT_NE(ret, SUCCESS);

  // TearDown
  unsetenv("HELP_CLUSTER");
}

TEST_F(ClusterParserTest, run_cluster_parser_with_out_env) {
  // setup

  ClusterParser parser;
  ClusterMemberInfo member_info;
  member_info.local_addr = "10.1.2.1";

  // test
  auto ret = parser.MemberParser(member_info);
  ASSERT_NE(ret, SUCCESS);
}

TEST_F(ClusterParserTest, run_cluster_parser_bad_formate) {
  // setup
  setenv("HELP_CLUSTER", kClusterJsonTestEnv[kBadJsonFormat].c_str(), 1);

  ClusterParser parser;
  ClusterMemberInfo member_info;
  member_info.local_addr = "10.1.2.1";

  // test
  auto ret = parser.MemberParser(member_info);
  ASSERT_NE(ret, SUCCESS);

  // TearDown
  unsetenv("HELP_CLUSTER");
}

}  // namespace ge
