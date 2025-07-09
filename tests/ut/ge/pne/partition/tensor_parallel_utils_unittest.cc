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

#include "dflow/compiler/partition/parallel_partition/tensor_parallel/tensor_parallel_utils.h"
#include "graph/debug/ge_attr_define.h"
#include "graph/compute_graph.h"
#include "common/ge_inner_error_codes.h"
#include "framework/common/types.h"
#include "framework/common/string_util.h"
#include "graph/parallelism/tensor_parallel_attrs.h"
#include "common/util/mem_utils.h"
#include "common/model/endpoint.h"
#include "common/checker.h"
#include "easy_graph/builder/graph_dsl.h"
#include "ge_graph_dsl/op_desc/op_desc_cfg_box.h"
#include "ge_graph_dsl/graph_dsl.h"
#include "graph/utils/graph_utils.h"
#include "graph/ge_local_context.h"

using namespace std;
using namespace testing;

namespace ge {
namespace {
using HcomGroups = std::map<std::string, std::vector<std::string>>;
using DeviceMapping = std::map<tp::DeviceIndex, std::vector<int32_t>>;
using ModelEvents = std::map<std::string, std::map<std::string, std::vector<Endpoint>>>;
class TensorParallelUtilsTest : public testing::Test {
 protected:
  void SetUp() {
  }
  void TearDown() {
  }
};

static std::map<tp::DeviceIndex, std::vector<int32_t>> DeviceIndexToLogicDeviceMap() {
  std::map<tp::DeviceIndex, std::vector<int32_t>> result;
  for (int32_t i = 0; i < 2; ++i) {
    for (int32_t j = 0; j < 8; ++j) {
      result[tp::DeviceIndex{"NPU", std::vector<int32_t>{0, i, j}}] = {0, i, j, 0};
      result[tp::DeviceIndex{"HOST_CPU", std::vector<int32_t>{0, i, j}}] = {0, i, j, 0};
    }
  }
  return result;
}

static ComputeGraphPtr BuildSubGraph(const std::string &graph_name) {
  DEF_GRAPH(g_in_sub1) {
    auto pc_data = OP_CFG(DATA)
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_PARENT_NODE_INDEX, 0)
        .TensorDesc(FORMAT_ND, DT_INT32, {8, 4});

    auto add = OP_CFG(ADDN)
        .InCnt(1)
        .OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, {8, 4});

    auto net_output = OP_CFG(NETOUTPUT)
        .InCnt(1)
        .OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, {8, 4});
    CHAIN(NODE("pc_data", pc_data)->NODE("dst_node", add)->NODE("pc_NetOutput", net_output));
  };
  auto graph = ToComputeGraph(g_in_sub1);
  graph->SetName(graph_name);
  return graph;
}

static ComputeGraphPtr BuildSubGraphWithSubGraph(const ComputeGraphPtr &graph_in_sub1, const std::string &graph_name) {
  DEF_GRAPH(g_sub1) {
    auto pc_data =
        OP_CFG(DATA).InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_PARENT_NODE_INDEX, 0)
        .TensorDesc(FORMAT_ND, DT_INT32, {8, 4});

    auto pc1 = OP_CFG(PARTITIONEDCALL)
        .InCnt(1)
        .OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, {8, 4})
        .Build("root_sub_PartitionedCall1");

    auto net_output = OP_CFG(NETOUTPUT)
        .InCnt(1)
        .OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, {8, 4});
    pc1->RegisterSubgraphIrName("f1", SubgraphType::kStatic);
    pc1->AddSubgraphName(graph_in_sub1->GetName());
    pc1->SetSubgraphInstanceName(0, graph_in_sub1->GetName());
    CHAIN(NODE("pc_data", pc_data)->NODE(pc1)->NODE("pc_NetOutput", net_output));
  };
  auto graph = ToComputeGraph(g_sub1);
  graph->SetName(graph_name);
  return graph;
}

/*
 *
 *          Data
 *            |--------------------------------|
 *      PartitionedCall1(subgraph)    PartitionedCall2   PartitionedCall3(Offload) PartitionedCall4(Offload)
 *            |................................:................:.......................:
 *        NetOutput
 */
static ComputeGraphPtr BuildHeterogeneousRootGraphWith2Devices() {
  auto graph_in_sub1 = BuildSubGraph("g_in_sub1");
  std::vector<ComputeGraphPtr> subgraphs;
  subgraphs.emplace_back(BuildSubGraphWithSubGraph(graph_in_sub1, "g_sub1"));
  subgraphs.emplace_back(BuildSubGraph( "g_sub2"));
  subgraphs.emplace_back(BuildSubGraph( "g_sub3"));
  subgraphs.emplace_back(BuildSubGraph( "g_sub4"));
  for (auto &subgraph : subgraphs) {
    GE_ASSERT_NOTNULL(subgraph);
  }

  DEF_GRAPH(g0) {
    auto constant = OP_CFG(DATA)
        .InCnt(1)
        .OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, {8, 4});

    std::vector<OpDescPtr> partitioned_calls(4, nullptr);
    uint32_t index = 0;
    for (auto &partitioned_call : partitioned_calls) {
      partitioned_call = OP_CFG(PARTITIONEDCALL)
          .InCnt(1)
          .OutCnt(1)
          .TensorDesc(FORMAT_ND, DT_INT32, {8, 4})
          .Build("root_PartitionedCall" + std::to_string(++index));
    }
    auto net_output = OP_CFG(NETOUTPUT)
        .InCnt(1)
        .OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, {8, 4});
    for (uint32_t i = 0; i < 4; i++) {
      partitioned_calls[i]->RegisterSubgraphIrName("f" + std::to_string(index + 1), SubgraphType::kStatic);
      partitioned_calls[i]->AddSubgraphName(subgraphs[i]->GetName());
      partitioned_calls[i]->SetSubgraphInstanceName(0, subgraphs[i]->GetName());
    }
    CHAIN(NODE("root_data", constant)->NODE(partitioned_calls[0])->NODE("root_netoutput", net_output));
    CHAIN(NODE("root_data", constant)->NODE(partitioned_calls[1])->CTRL_EDGE()->NODE("root_netoutput", net_output));
    CHAIN(NODE(partitioned_calls[2])->CTRL_EDGE()->NODE("root_netoutput", net_output));
    CHAIN(NODE(partitioned_calls[3])->CTRL_EDGE()->NODE("root_netoutput", net_output));
  };
  auto root_graph = ToComputeGraph(g0);
  std::vector<std::string> tp_index_strs(4);
  tp_index_strs[0] = tp::TensorParallelAttrs::ToJson(tp::DeviceIndex{"NPU", {0, 0, 0}});
  tp_index_strs[1] = tp::TensorParallelAttrs::ToJson(tp::DeviceIndex{"NPU", {0, 0, 1}});
  tp_index_strs[2] = tp::TensorParallelAttrs::ToJson(tp::DeviceIndex{"HOST_CPU", {0, 0, 0}});
  tp_index_strs[3] = tp::TensorParallelAttrs::ToJson(tp::DeviceIndex{"HOST_CPU", {0, 0, 1}});
  for (uint32_t i = 0; i < 4; i++) {
    (void)AttrUtils::SetStr(subgraphs[i], ATTR_NAME_DEVICE_INDEX, tp_index_strs[i]);
  }
  std::vector<NodePtr> parent_nodes(4, nullptr);
  uint32_t index = 0;
  for (auto &parent_node : parent_nodes) {
    parent_node = root_graph->FindNode("root_PartitionedCall" + std::to_string(index + 1));
    GE_ASSERT_NOTNULL(parent_node);
    index++;
  }
  for (uint32_t i = 0; i < 4; i++) {
    subgraphs[i]->SetParentNode(parent_nodes[i]);
    subgraphs[i]->SetParentGraph(root_graph);
    root_graph->AddSubGraph(subgraphs[i]);
  }
  root_graph->AddSubGraph(graph_in_sub1);
  graph_in_sub1->SetParentGraph(subgraphs[0]);
  graph_in_sub1->SetParentNode(subgraphs[0]->FindNode("root_sub_PartitionedCall1"));
  for (uint32_t i = 0; i < 4; i++) {
    (void)AttrUtils::SetStr(subgraphs[i]->GetParentNode()->GetOpDesc(), ATTR_NAME_DEVICE_INDEX, tp_index_strs[i]);
  }
  (void)AttrUtils::SetBool(root_graph, ATTR_NAME_PARALLEL_SHARDED, true);
  return root_graph;
}
}  // namespace

TEST_F(TensorParallelUtilsTest, SerializeAndDeserializeExtAttrsToShardGraph) {
  std::map<tp::DeviceIndex, std::vector<int32_t>> dev_index_to_logic_dev_id;
  dev_index_to_logic_dev_id[tp::DeviceIndex{"NPU", {0, 0, 0}}] = {1, 0, 0};
  dev_index_to_logic_dev_id[tp::DeviceIndex{"NPU", {0, 0, 1}}] = {1, 0, 1};

  std::map<std::string, std::map<std::string, std::vector<Endpoint>>> graph_name_to_endpoints;
  auto endpoint1 = MakeShared<Endpoint>("endpoint1", EndpointType::kEvent);
  auto endpoint2 = MakeShared<Endpoint>("endpoint2", EndpointType::kEvent);
  ASSERT_NE(endpoint1, nullptr);
  ASSERT_NE(endpoint2, nullptr);
  P2pNode(*endpoint1)
      .SetGroupName("hccl_world_group")
      .SetTag(1001)
      .SetType(HCOMSEND)
      .SetPeerRank(1)
      .SetDeviceIndices("0:0:0:HOST_CPU")
      .SetIsOutput(true);
  P2pNode(*endpoint2)
      .SetGroupName("hccl_world_group")
      .SetTag(1002)
      .SetType(HCOMRECEIVE)
      .SetPeerRank(1)
      .SetDeviceIndices("0:0:0:HOST_CPU")
      .SetIsOutput(false);
  graph_name_to_endpoints["test_graph1"]["endpoint1"] = {*endpoint1};
  graph_name_to_endpoints["test_graph1"]["endpoint2"] = {*endpoint2};

  std::map<std::string, std::vector<std::string>> group_name_to_dev_ids;
  group_name_to_dev_ids["group1"] = {"0:0:0:0", "0:0:1:0"};
  group_name_to_dev_ids["group2"] = {"0:0:0:1", "0:0:1:1"};
  const auto &test_graph1 = ge::MakeShared<ComputeGraph>("test_graph1");
  ASSERT_NE(test_graph1, nullptr);
  ASSERT_TRUE(test_graph1->SetExtAttr(ATTR_NAME_DEVICE_INDEX_TO_LOGIC_DEVICE_ID, dev_index_to_logic_dev_id));
  ASSERT_TRUE(test_graph1->SetExtAttr(ATTR_NAME_HCOM_GROUPS, group_name_to_dev_ids));
  ASSERT_TRUE(test_graph1->SetExtAttr(ATTR_NAME_MODEL_EVENTS, graph_name_to_endpoints));
  ASSERT_EQ(tp::TensorParallelUtils::SerializeExtAttrsToShardGraph(test_graph1), SUCCESS);
  test_graph1->DelExtAttr(ATTR_NAME_DEVICE_INDEX_TO_LOGIC_DEVICE_ID);
  test_graph1->DelExtAttr(ATTR_NAME_HCOM_GROUPS);
  test_graph1->DelExtAttr(ATTR_NAME_MODEL_EVENTS);
  ASSERT_EQ(tp::TensorParallelUtils::DeserializeExtAttrsFromShardGraph(test_graph1), SUCCESS);
  auto dev_index_to_logic_dev_id_from_graph =
      test_graph1->TryGetExtAttr(ATTR_NAME_DEVICE_INDEX_TO_LOGIC_DEVICE_ID, DeviceMapping());
  auto graph_name_to_endpoints_from_graph = test_graph1->TryGetExtAttr(ATTR_NAME_MODEL_EVENTS, ModelEvents());
  auto group_name_to_dev_ids_from_graph = test_graph1->TryGetExtAttr(ATTR_NAME_HCOM_GROUPS, HcomGroups());
  EXPECT_EQ(dev_index_to_logic_dev_id, dev_index_to_logic_dev_id_from_graph);
  EXPECT_EQ(group_name_to_dev_ids, group_name_to_dev_ids_from_graph);
  EXPECT_EQ(graph_name_to_endpoints.size(), graph_name_to_endpoints_from_graph.size());
  for (const auto &iter : graph_name_to_endpoints) {
    auto &graph_name = iter.first;
    auto from_graph_endpoints = graph_name_to_endpoints_from_graph[graph_name];
    ASSERT_EQ(iter.second.size(), from_graph_endpoints.size());
    for (auto iter2 : iter.second) {
      auto &endpoint_name = iter2.first;
      auto endpoints_from_graph = from_graph_endpoints[endpoint_name];
      ASSERT_EQ(iter2.second.size(), endpoints_from_graph.size());
      std::sort(iter2.second.begin(), iter2.second.end(), [](const Endpoint &a, const Endpoint &b) {
        return a.GetName() < b.GetName();
      });
      std::sort(endpoints_from_graph.begin(), endpoints_from_graph.end(), [](const Endpoint &a, const Endpoint &b) {
        return a.GetName() < b.GetName();
      });
      for (size_t i = 0; i < iter2.second.size(); i++) {
        auto p2p_node_utils = P2pNode(iter2.second[i]);
        auto p2p_node_utils_copy = P2pNode(endpoints_from_graph[i]);
        EXPECT_EQ(iter2.second[i].GetEndpointType(), endpoints_from_graph[i].GetEndpointType());
        EXPECT_EQ(iter2.second[i].GetName(), endpoints_from_graph[i].GetName());
        EXPECT_EQ(p2p_node_utils.IsOutput(), p2p_node_utils_copy.IsOutput());
        EXPECT_EQ(p2p_node_utils.GetType(), p2p_node_utils_copy.GetType());
        EXPECT_EQ(p2p_node_utils.GetGroupName(), p2p_node_utils_copy.GetGroupName());
        EXPECT_EQ(p2p_node_utils.GetTag(), p2p_node_utils_copy.GetTag());
        EXPECT_EQ(p2p_node_utils.GetPeerRank(), p2p_node_utils_copy.GetPeerRank());
        EXPECT_EQ(p2p_node_utils.GetLogicPeerRank(), p2p_node_utils_copy.GetLogicPeerRank());
        EXPECT_EQ(p2p_node_utils.GetDeviceIndices(), p2p_node_utils_copy.GetDeviceIndices());
      }
    }
  }
}

TEST_F(TensorParallelUtilsTest, GraphToSubgraphsByDeviceMeshSuccess) {
  std::map<std::string, std::string> options;
  options.emplace(OPTION_EXEC_MODEL_DEPLOY_MODE, "SPMD");
  (void)GetThreadLocalContext().SetGlobalOption(options);
  auto graph = BuildHeterogeneousRootGraphWith2Devices();
  auto subgraph = graph->GetSubgraph("g_sub4");
  ASSERT_NE(subgraph, nullptr);
  auto netoutput = subgraph->FindFirstNodeMatchType(NETOUTPUT);
  ASSERT_NE(netoutput, nullptr);
  EXPECT_EQ(subgraph->RemoveNode(netoutput), GRAPH_SUCCESS);
  auto dev_mapping = DeviceIndexToLogicDeviceMap();
  graph->SetExtAttr(ATTR_NAME_DEVICE_INDEX_TO_LOGIC_DEVICE_ID, dev_mapping);
  ASSERT_NE(graph, nullptr);
  std::vector<ComputeGraphPtr> crop_root_graphs;
  EXPECT_EQ(tp::TensorParallelUtils::GraphToSubgraphsByDeviceMesh(graph, crop_root_graphs), SUCCESS);
  ASSERT_EQ(crop_root_graphs.size(), 2);
  std::set<std::string> valid_crop_graph_name;
  for (const auto &item : dev_mapping) {
    const auto logic_dev_id = item.second;
    auto logic_dev_id_string = StrJoin(logic_dev_id.begin(), logic_dev_id.end(), "_");
    auto graph_name = graph->GetName() + "_" + logic_dev_id_string + "_V0";
    valid_crop_graph_name.insert(graph_name);
  }
  for (const auto &crop_root_graph : crop_root_graphs) {
    EXPECT_TRUE(valid_crop_graph_name.count(crop_root_graph->GetName()) > 0U);
    EXPECT_TRUE(crop_root_graph->GetAllSubgraphs().size() >= 2);
    EXPECT_EQ(crop_root_graph->GetDirectNodesSize(), 4);
  }
  EXPECT_EQ(crop_root_graphs[0]->GetAllSubgraphs().size(), 3);
  EXPECT_EQ(crop_root_graphs[0]->GetAllSubgraphs().at(0)->GetAllSubgraphs().size(), 0);
  EXPECT_EQ(crop_root_graphs[1]->GetAllSubgraphs().size(), 2);
  (void)GetThreadLocalContext().SetGlobalOption({});
}

TEST_F(TensorParallelUtilsTest, ChangeSubgraphsOwnerShipToPartitionGraphSuccess) {
  std::map<std::string, std::string> options;
  options.emplace(OPTION_EXEC_MODEL_DEPLOY_MODE, "SPMD");
  (void)GetThreadLocalContext().SetGlobalOption(options);
  auto graph = BuildHeterogeneousRootGraphWith2Devices();
  auto subgraph = graph->GetSubgraph("g_sub4");
  ASSERT_NE(subgraph, nullptr);
  auto netoutput = subgraph->FindFirstNodeMatchType(NETOUTPUT);
  ASSERT_NE(netoutput, nullptr);
  EXPECT_EQ(subgraph->RemoveNode(netoutput), GRAPH_SUCCESS);
  auto dev_mapping = DeviceIndexToLogicDeviceMap();
  graph->SetExtAttr(ATTR_NAME_DEVICE_INDEX_TO_LOGIC_DEVICE_ID, dev_mapping);
  ASSERT_NE(graph, nullptr);
  std::vector<ComputeGraphPtr> crop_root_graphs;
  EXPECT_EQ(tp::TensorParallelUtils::GraphToSubgraphsByDeviceMesh(graph, crop_root_graphs), SUCCESS);
  ASSERT_EQ(crop_root_graphs.size(), 2);
  std::set<std::string> valid_crop_graph_name;
  for (const auto &item : dev_mapping) {
    const auto logic_dev_id = item.second;
    auto logic_dev_id_string = StrJoin(logic_dev_id.begin(), logic_dev_id.end(), "_");
    auto graph_name = graph->GetName() + "_" + logic_dev_id_string + "_V0";
    valid_crop_graph_name.insert(graph_name);
  }
  for (const auto &crop_root_graph : crop_root_graphs) {
    EXPECT_TRUE(valid_crop_graph_name.count(crop_root_graph->GetName()) > 0U);
    EXPECT_TRUE(crop_root_graph->GetAllSubgraphs().size() >= 2);
    EXPECT_EQ(crop_root_graph->GetDirectNodesSize(), 4);
  }
  EXPECT_EQ(crop_root_graphs[0]->GetAllSubgraphs().size(), 3);
  (void)GetThreadLocalContext().SetGlobalOption({});
}

TEST_F(TensorParallelUtilsTest, MakeSureReuseNodeDumpWeightSuccess) {
  auto test_graph = BuildSubGraph("test");
  const auto &add_n = test_graph->FindFirstNodeMatchType(ADDN);
  ASSERT_NE(add_n, nullptr);
  EXPECT_EQ(AttrUtils::SetBool(add_n->GetOpDesc(), ATTR_NAME_IS_REUSE_EXTERNAL_WEIGHT, true), true);
  std::set<NodePtr> reuse_nodes;
  reuse_nodes.insert(add_n);
  EXPECT_EQ(ge::tp::TensorParallelUtils::MakeSureReuseNodeDumpWeight(reuse_nodes), SUCCESS);
  ASSERT_EQ(reuse_nodes.size(), 1);
  bool need_reuse_weight = true;
  EXPECT_EQ(AttrUtils::GetBool(add_n->GetOpDesc(), ATTR_NAME_IS_REUSE_EXTERNAL_WEIGHT, need_reuse_weight), false);
}
} // namespace ge
