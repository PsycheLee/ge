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
#include <map>
#include "graph/ge_local_context.h"
#include "framework/common/debug/ge_log.h"
#include "common/env_path.h"

#include "macro_utils/dt_public_scope.h"
#include "common/config/rank_table_file_parser.h"
#include "macro_utils/dt_public_unscope.h"

using namespace std;
namespace ge {
class UtRankTableParser : public testing::Test {
 protected:
  void SetUp() override {}
  void TearDown() override {}
  const std::string data_path = PathUtils::Join({EnvPath().GetAirBasePath(), "tests/ut/ge/runtime/data"});
};

TEST_F(UtRankTableParser, parse_rank_table_file_success) {
  std::map<std::string, std::string> options;
  options[OPTION_EXEC_RANK_ID] = "0";
  ge::GetThreadLocalContext().SetGlobalOption(options);
  ge::DeployerConfig information;

  std::string config_file = PathUtils::Join({data_path, "valid/server/rank_table_file.json"});
  auto ret = ge::RankTableFileParser::ParseWorkerInfo(config_file, information);
  ASSERT_EQ(ret, ge::SUCCESS);
  ASSERT_EQ(information.remote_node_config_list.size(), 1);
  ASSERT_EQ(information.node_config.node_id, 0);
  ASSERT_EQ(information.node_config.ipaddr, "192.168.0.25");
  ASSERT_EQ(information.node_config.node_mesh_index.size(), 2);
  ASSERT_EQ(information.node_config.node_mesh_index[0], 0);
  ASSERT_EQ(information.node_config.node_mesh_index[1], 0);
  ASSERT_EQ(information.node_config.device_list.size(), 3);
  ASSERT_EQ(information.node_config.device_list[0].super_device_id, -1);
  ASSERT_EQ(information.node_config.device_list[1].super_device_id, -1);
  ASSERT_EQ(information.node_config.device_list[2].super_device_id, -1);
  ASSERT_EQ(information.node_config.node_type, "ATLAS800");
}

TEST_F(UtRankTableParser, parse_new_rank_table_file_success) {
  std::map<std::string, std::string> options;
  options[OPTION_EXEC_RANK_ID] = "0";
  ge::GetThreadLocalContext().SetGlobalOption(options);
  ge::DeployerConfig information;
  std::string config_file = PathUtils::Join({data_path, "valid/server/rank_table_file_1_1_version.json"});
  auto ret = ge::RankTableFileParser::ParseWorkerInfo(config_file, information);
  ASSERT_EQ(ret, ge::SUCCESS);
}

// Invalid json, server count does not equal server list size.
TEST_F(UtRankTableParser, parse_rank_table_file_failed) {
  ge::DeployerConfig information;
  std::string config_file = PathUtils::Join({data_path, "wrong_value/server/rank_table_file.json"});
  auto ret = ge::RankTableFileParser::ParseWorkerInfo(config_file, information);
  ASSERT_EQ(ret, ge::FAILED);
}

TEST_F(UtRankTableParser, parse_wrong_rank_table_file) {
  std::map<std::string, int32_t> ip_to_rank;
  std::string config_file = PathUtils::Join({data_path, "wrong_value/server/rank_table_invalid.json"});
  auto ret = ge::RankTableFileParser::ParseRankInfo(config_file, ip_to_rank);
  ASSERT_EQ(ret, ge::FAILED);
}

TEST_F(UtRankTableParser, parse_1_2_version_rank_table_file_success) {
  std::map<std::string, std::string> options;
  options[OPTION_EXEC_RANK_ID] = "0";
  ge::GetThreadLocalContext().SetGlobalOption(options);
  ge::DeployerConfig information;

  std::string config_file = PathUtils::Join({data_path, "valid/server/rank_table_file_1_2_version.json"});
  auto ret = ge::RankTableFileParser::ParseWorkerInfo(config_file, information);
  ASSERT_EQ(ret, ge::SUCCESS);
  ASSERT_EQ(information.remote_node_config_list.size(), 0);
  ASSERT_EQ(information.node_config.node_id, 0);
  ASSERT_EQ(information.node_config.ipaddr, "172.16.10.24");
  ASSERT_EQ(information.node_config.server_id, "90.90.97.37");
  ASSERT_EQ(information.node_config.device_list.size(), 2);
  ASSERT_EQ(information.node_config.device_list[0].super_device_id, 146800640);
  ASSERT_EQ(information.node_config.device_list[1].super_device_id, 0);
}
}

