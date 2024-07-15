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
#include "deploy/hcom/rank_parser.h"

namespace ge {

enum ClusterJsonTestCase {
  kRightRankFormat = 0,
  kBadJsonFormat = 1,
  kJasonTestCaseMax = kBadJsonFormat + 1,
};

static const std::string kHcclJsonTestInfo[kJasonTestCaseMax] = {
    [kRightRankFormat] =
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
    [kBadJsonFormat] = "a",
};

static const char *kDepolyJsonTestInfo[kJasonTestCaseMax] = {
    [kRightRankFormat] =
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
    [kBadJsonFormat] = "a",
};

class RankParserTest : public testing::Test {
 public:
  RankParserTest() {}

 protected:
  void SetUp() override {
    AutoArrangeRankParser::GetInstance().Reset();
  }
  void TearDown() override {
    AutoArrangeRankParser::GetInstance().Reset();
  }
};

TEST_F(RankParserTest, run_rank_parser_right_format) {
  auto &rank_parser = RankParser::GetInstance();
  auto ret = rank_parser.Init(kHcclJsonTestInfo[kRightRankFormat], kDepolyJsonTestInfo[kRightRankFormat]);
  ASSERT_TRUE(ret == SUCCESS);

  auto v0 = rank_parser.GetRanks(0);
  std::vector<uint32_t> v_r0 = {0, 1, 2};

  for (auto f : v0) {
    std::cout << f;
  }

  EXPECT_EQ(v0, v_r0);

  auto v1 = rank_parser.GetRanks(1);
  std::vector<uint32_t> v_r1 = {3};
  EXPECT_EQ(v1, v_r1);

  auto v2 = rank_parser.GetRanks(2);
  std::vector<uint32_t> v_r2 = {4};
  EXPECT_EQ(v2, v_r2);

  auto m = rank_parser.GetSubGroups();
  for (auto f : m) {
    if (f.first == "group1") {
      std::vector<uint32_t> v = {0, 2};
      EXPECT_EQ(f.second, v);
    }
    if (f.first == "group2") {
      std::vector<uint32_t> v = {1, 3};
      EXPECT_EQ(f.second, v);
    }
  }

  std::vector<uint32_t> v3;
  for (int32_t i = 0; i < 5; i++) {
    uint32_t device_id;
    rank_parser.GetDeviceFromeRank(i, &device_id);
    v3.emplace_back(device_id);
  }
  std::vector<uint32_t> v_r3 = {0, 0, 0, 1, 2};
  EXPECT_EQ(v3, v_r3);

  std::vector<uint32_t> v4;
  for (int32_t i = 0; i < 5; i++) {
    uint32_t rank_id;
    rank_parser.GetRankFromSubModel(i, &rank_id);
    v4.emplace_back(rank_id);
  }
  std::vector<uint32_t> v_r4 = {0, 1, 2, 3, 4};
  EXPECT_EQ(v4, v_r4);
}

TEST_F(RankParserTest, run_rank_parser_bad_format) {
  auto &rank_parser = RankParser::GetInstance();
  auto ret = rank_parser.Init(kHcclJsonTestInfo[kBadJsonFormat], kDepolyJsonTestInfo[kBadJsonFormat]);
  ASSERT_TRUE(ret == FAILED);

  ret = rank_parser.Init(kHcclJsonTestInfo[kRightRankFormat], kDepolyJsonTestInfo[kBadJsonFormat]);
  ASSERT_TRUE(ret == FAILED);
}
TEST_F(RankParserTest, run_auto_rank_parser_rank_id_0) {
  setenv("RANK_ID", "0", 1);
  uint32_t rank_id = AutoArrangeRankParser::GetInstance().GetAutoArrangeRankId();
  ASSERT_EQ(rank_id, 0);
  for (int32_t i = 0; i < 10; i++) {
    rank_id = AutoArrangeRankParser::GetInstance().GetAutoArrangeRankId();
    ASSERT_EQ(rank_id, i + 1);
  }
  unsetenv("RANK_ID");
}
}  // namespace ge
