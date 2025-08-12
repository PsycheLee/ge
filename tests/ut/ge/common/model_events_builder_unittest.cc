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
#include "dflow/deployer/executor/model_events_builder.h"
#include "macro_utils/dt_public_unscope.h"

using namespace std;

namespace ge {
namespace {
void GetEventRank(EventNode &event_node, const std::pair<int32_t, int32_t> &rank_pair) {
  event_node.model_peer_rank = rank_pair.first;
  event_node.logic_peer_rank = rank_pair.second;
}
}
class ModelEventsBuilderTest : public testing::Test {
 protected:
  void SetUp() override {
  }
  void TearDown() override {
  }
};

/**************************************
  [{
      "model_instance_name":"graph1_instance1",
      "rank_id":0,
      "event_nodes": [
        {
          "type":"HcomSend",
          "group_name":"HcclWorldGroup",
          "event_name":"PartitionedCall0:sr_tag_10001",
          "group_tag":10001,
          "model_peer_rank":1,
          "logic_peer_rank":1
        }
      ]
    },{
      "model_instance_name":"graph1_instance1",
      "rank_id":1,
      "event_nodes": [
        {
          "type":"HcomRecv",
          "group_name":"HcclWorldGroup",
          "event_name":"PartitionedCall0:sr_tag_10002",
          "group_tag":10002,
          "model_peer_rank":0,
          "logic_peer_rank":0
        }
      ]
    }]
**************************************/
TEST_F(ModelEventsBuilderTest, Build_GetModelEvents_NormalModelEventsJson) {
  std::string json_str = R"(
  [
        {
          "event_type":"HcomRecv",
          "group_name":"HcclWorldGroup",
          "event_name":"PartitionedCall0:sr_tag_10002",
          "group_tag":10002,
          "model_peer_rank":0,
          "logic_peer_rank":1
        },
        {
          "event_type":"HcomSend",
          "group_name":"HcclWorldGroup",
          "event_name":"PartitionedCall0:sr_tag_10001",
          "group_tag":10001,
          "model_peer_rank":1,
          "logic_peer_rank":2
        }
  ])";
  auto model_builder = ModelEventsBuilder(json_str);
  auto ret = model_builder.Build();
  const auto event_nodes = model_builder.GetModelEvents();
  ASSERT_TRUE(ret == GRAPH_SUCCESS);
  EXPECT_EQ(event_nodes.size(), 2);
  EXPECT_EQ(event_nodes[0].model_peer_rank, 0);
  EXPECT_EQ(event_nodes[0].logic_peer_rank, 1);
  EXPECT_EQ(event_nodes[0].group_tag, 10002);
  EXPECT_EQ(event_nodes[0].event_name, "PartitionedCall0:sr_tag_10002");
  EXPECT_EQ(event_nodes[0].group_name, "HcclWorldGroup");
  EXPECT_EQ(event_nodes[0].type, "HcomRecv");
  EXPECT_EQ(event_nodes[1].model_peer_rank, 1);
  EXPECT_EQ(event_nodes[1].logic_peer_rank, 2);
  EXPECT_EQ(event_nodes[1].group_tag, 10001);
  EXPECT_EQ(event_nodes[1].event_name, "PartitionedCall0:sr_tag_10001");
  EXPECT_EQ(event_nodes[1].group_name, "HcclWorldGroup");
  EXPECT_EQ(event_nodes[1].type, "HcomSend");
}

TEST_F(ModelEventsBuilderTest, Build_GetModelEvents_EmptyModelEventsJson) {
  std::string empty;
  auto model_builder = ModelEventsBuilder(empty);
  std::vector<EventNode> event_nodes;
  auto ret = model_builder.Build();
  ASSERT_TRUE(ret == GRAPH_SUCCESS);
  std::string json_str = R"(
  {"event_nodes": []}
  )";
  ret = model_builder.Build();
  ASSERT_TRUE(ret == GRAPH_SUCCESS);
  ASSERT_TRUE(event_nodes.empty());
}

/**************************************
{
	"rank_map": [{
		"logic_rank_id": 1,
		"model_rank_id": 0
	}, {
		"logic_rank_id": 2,
		"model_rank_id": 1
	}, {
		"logic_rank_id": 3,
		"model_rank_id": 2
	}, {
		"logic_rank_id": 4,
		"model_rank_id": 3
	}, {
		"logic_rank_id": 5,
		"model_rank_id": 4
	}]
}
**************************************/
TEST_F(ModelEventsBuilderTest, BuildExecRankMap_GetExecRankMap_NormalModelEvents) {
  std::vector<EventNode> event_nodes;
  for (int32_t gen_rank_id = 0; gen_rank_id < 5; gen_rank_id++) {
    EventNode event_node;
    GetEventRank(event_node, {gen_rank_id, gen_rank_id + 1});
    event_nodes.emplace_back(event_node);
  }
  auto exec_rank_map = HcomExecUtils::ToJson(event_nodes);
  std::string expect_json_str =
      R"({"rank_map":[{"logic_rank_id":1,"model_rank_id":0},{"logic_rank_id":2,"model_rank_id":1},{"logic_rank_id":3,"model_rank_id":2},{"logic_rank_id":4,"model_rank_id":3},{"logic_rank_id":5,"model_rank_id":4}]})";
  EXPECT_EQ(expect_json_str, exec_rank_map);
}
}  // namespace ge
