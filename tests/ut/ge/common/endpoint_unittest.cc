/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include <gtest/gtest.h>
#include "compute_graph.h"
#include "common/model/model_relation.h"
#include "graph/normal_graph/compute_graph_impl.h"
#include "framework/common/types.h"
#include "utils/graph_utils.h"
#include "graph/passes/graph_builder_utils.h"
#include "graph/debug/ge_attr_define.h"
#include "common/debug/ge_log.h"

#include "macro_utils/dt_public_scope.h"
#include "common/model/endpoint.h"
#include "macro_utils/dt_public_unscope.h"

namespace ge {
class EndpointTest : public testing::Test {
 protected:
  void SetUp() {}
  void TearDown() {}

 protected:
  static ComputeGraphPtr BuildGraph() {
    NodePtr partitioned_call;
    ComputeGraphPtr root_graph;
    auto builder = ut::GraphBuilder("root_graph");
    auto data0 = builder.AddNode("data0", DATA, 0, 1);
    auto data1 = builder.AddNode("data1", DATA, 0, 1);
    AttrUtils::SetInt(data0->GetOpDesc(), ATTR_NAME_INDEX, 0);
    AttrUtils::SetInt(data1->GetOpDesc(), ATTR_NAME_INDEX, 1);
    partitioned_call = builder.AddNode("partitioned_call", PARTITIONEDCALL, 2, 1);
    auto net_output = builder.AddNode("root_netoutput", NETOUTPUT, 1, 1);

    builder.AddDataEdge(data0, 0, partitioned_call, 0);
    builder.AddDataEdge(data1, 0, partitioned_call, 1);
    builder.AddDataEdge(partitioned_call, 0, net_output, 0);
    root_graph = builder.GetGraph();
    {  // build subgraph
      auto builder_subgraph = ut::GraphBuilder("subgraph_1");
      auto data00 = builder_subgraph.AddNode("data00", DATA, 1, 1);
      auto data01 = builder_subgraph.AddNode("data01", DATA, 1, 1);
      auto conv_node = builder_subgraph.AddNode("conv_node", CONV2D, 2, 1);
      auto net_output_subgraph = builder_subgraph.AddNode("subgraph1_netoutput", NETOUTPUT, 1, 1);

      AttrUtils::SetInt(data00->GetOpDesc(), ATTR_NAME_INDEX, 0);
      AttrUtils::SetInt(data01->GetOpDesc(), ATTR_NAME_INDEX, 1);

      AttrUtils::SetInt(data00->GetOpDesc(), ATTR_NAME_PARENT_NODE_INDEX, 0);
      AttrUtils::SetInt(data01->GetOpDesc(), ATTR_NAME_PARENT_NODE_INDEX, 1);

      builder_subgraph.AddDataEdge(data00, 0, conv_node, 0);
      builder_subgraph.AddDataEdge(data01, 0, conv_node, 1);

      builder_subgraph.AddDataEdge(conv_node, 0, net_output_subgraph, 0);
      auto subgraph = builder_subgraph.GetGraph();

      subgraph->SetParentNode(partitioned_call);
      subgraph->SetParentGraph(root_graph);
      partitioned_call->GetOpDesc()->AddSubgraphName("subgraph_1");
      partitioned_call->GetOpDesc()->SetSubgraphInstanceName(0, "subgraph_1");
      root_graph->AddSubgraph(subgraph);
    }
    root_graph->TopologicalSorting();
    return root_graph;
  }
};

TEST_F(EndpointTest, SetGetAttr_P2pNode_Success) {
  Endpoint p2p_node("p2p_node_name", EndpointType::kEvent);
  auto p2p_node_utils = P2pNode(p2p_node)
                            .SetType("HcomSend")
                            .SetGroupName("hccl_world_group")
                            .SetTag(1002L)
                            .SetPeerRank(1001L)
                            .SetLogicPeerRank(10001L)
                            .SetDeviceIndices("0:0:1:NPU")
                            .SetNeedDeploy(true)
                            .SetIsOutput(true);

  EXPECT_EQ(p2p_node.GetEndpointType(), EndpointType::kEvent);
  EXPECT_EQ(p2p_node_utils.GetType(), "HcomSend");
  EXPECT_EQ(p2p_node_utils.GetGroupName(), "hccl_world_group");
  EXPECT_EQ(p2p_node_utils.GetTag(), 1002);
  EXPECT_EQ(p2p_node_utils.GetPeerRank(), 1001);
  EXPECT_EQ(p2p_node_utils.GetLogicPeerRank(), 10001);
  EXPECT_EQ(p2p_node_utils.GetDeviceIndices(), "0:0:1:NPU");
  EXPECT_EQ(p2p_node_utils.GetNeedDeploy(), true);
  EXPECT_EQ(p2p_node_utils.IsOutput(), true);
}

TEST_F(EndpointTest, SetGetAttr_QueueNode_Success) {
  Endpoint queue_def("queue_def_name", EndpointType::kQueue);
  auto queue_node_utils = QueueNodeUtils(queue_def).SetEnqueuePolicy("FIFO").SetNodeAction(kQueueActionControl);

  EXPECT_EQ(queue_node_utils.GetDepth(), 128L);
  EXPECT_EQ(queue_node_utils.GetEnqueuePolicy(), "FIFO");
  EXPECT_EQ(queue_node_utils.GetIsControl(), true);

  queue_node_utils.SetDepth(3L);
  EXPECT_EQ(queue_node_utils.GetDepth(), 3L);
}

TEST_F(EndpointTest, GetNameByWrappedPartitionedCallOfP2pNode_Success) {
  ComputeGraphPtr root_graph = BuildGraph();
  auto data0 = root_graph->FindNode("data0");
  auto subgraph = root_graph->GetSubgraph("subgraph_1");
  auto data00 = subgraph->FindNode("data00");

  Endpoint p2p_node("p2p_node_name", EndpointType::kEvent);
  auto p2p_node_utils = P2pNode(p2p_node)
                            .SetType("HcomSend")
                            .SetGroupName("hccl_world_group")
                            .SetTag(1002L)
                            .SetPeerRank(1001L)
                            .SetLogicPeerRank(10001L)
                            .SetDeviceIndices("0:0:1:NPU")
                            .SetIsOutput(true);
  string new_name;
  EXPECT_EQ(p2p_node_utils.GetNameByWrappedPartitionedCall(data0, new_name), PARAM_INVALID);
  EXPECT_EQ(p2p_node_utils.GetNameByWrappedPartitionedCall(data00, new_name), SUCCESS);
}

TEST_F(EndpointTest, SerializeAndDeserialize_Success_AttrInP2pNode) {
  Endpoint p2p_node("p2p_node_name", EndpointType::kEvent);
  auto p2p_node_utils = P2pNode(p2p_node)
                            .SetType("HcomSend")
                            .SetGroupName("hccl_world_group")
                            .SetTag(1002L)
                            .SetPeerRank(1001L)
                            .SetLogicPeerRank(10001L)
                            .SetDeviceIndices("0:0:1:NPU")
                            .SetIsOutput(true);

  ge::flow_model::proto::ModelRelationDef_Endpoint *proto_endpoint =
      new ge::flow_model::proto::ModelRelationDef_Endpoint();
  EXPECT_EQ(p2p_node.Serialize(proto_endpoint), SUCCESS);

  Endpoint p2p_node_copy("0", EndpointType::kQueue);
  auto p2p_node_utils_copy = P2pNode(p2p_node_copy);
  EXPECT_EQ(p2p_node_copy.Deserialize(*proto_endpoint), SUCCESS);

  EXPECT_EQ(p2p_node.GetEndpointType(), p2p_node_copy.GetEndpointType());
  EXPECT_EQ(p2p_node.GetName(), p2p_node_copy.GetName());
  EXPECT_EQ(p2p_node_utils.IsOutput(), p2p_node_utils_copy.IsOutput());
  EXPECT_EQ(p2p_node_utils.GetType(), p2p_node_utils_copy.GetType());
  EXPECT_EQ(p2p_node_utils.GetGroupName(), p2p_node_utils_copy.GetGroupName());
  EXPECT_EQ(p2p_node_utils.GetTag(), p2p_node_utils_copy.GetTag());
  EXPECT_EQ(p2p_node_utils.GetPeerRank(), p2p_node_utils_copy.GetPeerRank());
  EXPECT_EQ(p2p_node_utils.GetLogicPeerRank(), p2p_node_utils_copy.GetLogicPeerRank());
  EXPECT_EQ(p2p_node_utils.GetDeviceIndices(), p2p_node_utils_copy.GetDeviceIndices());
  delete proto_endpoint;
}

TEST_F(EndpointTest, SerializeToStringAndParseFromString_Success) {
  Endpoint p2p_node("p2p_node_name", EndpointType::kEvent);
  auto p2p_node_utils = P2pNode(p2p_node)
      .SetType("HcomSend")
      .SetGroupName("hccl_world_group")
      .SetTag(1002L)
      .SetPeerRank(1001L)
      .SetLogicPeerRank(10001L)
      .SetDeviceIndices("0:0:1:NPU")
      .SetIsOutput(true);

  auto serialized_string = p2p_node.SerializeToString();
  Endpoint p2p_node_copy("0", EndpointType::kQueue);
  ASSERT_TRUE(p2p_node_copy.ParseFromString(serialized_string));
  auto p2p_node_utils_copy = P2pNode(p2p_node_copy);
  EXPECT_EQ(p2p_node.GetEndpointType(), p2p_node_copy.GetEndpointType());
  EXPECT_EQ(p2p_node.GetName(), p2p_node_copy.GetName());
  EXPECT_EQ(p2p_node_utils.IsOutput(), p2p_node_utils_copy.IsOutput());
  EXPECT_EQ(p2p_node_utils.GetType(), p2p_node_utils_copy.GetType());
  EXPECT_EQ(p2p_node_utils.GetGroupName(), p2p_node_utils_copy.GetGroupName());
  EXPECT_EQ(p2p_node_utils.GetTag(), p2p_node_utils_copy.GetTag());
  EXPECT_EQ(p2p_node_utils.GetPeerRank(), p2p_node_utils_copy.GetPeerRank());
  EXPECT_EQ(p2p_node_utils.GetLogicPeerRank(), p2p_node_utils_copy.GetLogicPeerRank());
  EXPECT_EQ(p2p_node_utils.GetDeviceIndices(), p2p_node_utils_copy.GetDeviceIndices());
}

TEST_F(EndpointTest, SerializeToHexStringAndParseFromHexString_Success) {
  Endpoint p2p_node("n", EndpointType::kEvent);
  auto p2p_node_utils = P2pNode(p2p_node)
      .SetTag(1002L)
      .SetType("HcomSend")
      .SetGroupName("hccl_world_group")
      .SetPeerRank(1001L)
      .SetLogicPeerRank(10001L)
      .SetDeviceIndices("0:0:1:NPU")
      .SetIsOutput(true);

  auto serialized_string = p2p_node.SerializeToString();
  Endpoint p2p_node_copy("0", EndpointType::kQueue);
  ASSERT_TRUE(p2p_node_copy.ParseFromString(serialized_string));
  auto p2p_node_utils_copy = P2pNode(p2p_node_copy);
  EXPECT_EQ(p2p_node.GetEndpointType(), p2p_node_copy.GetEndpointType());
  EXPECT_EQ(p2p_node.GetName(), p2p_node_copy.GetName());
  EXPECT_EQ(p2p_node_utils.IsOutput(), p2p_node_utils_copy.IsOutput());
  EXPECT_EQ(p2p_node_utils.GetType(), p2p_node_utils_copy.GetType());
  EXPECT_EQ(p2p_node_utils.GetGroupName(), p2p_node_utils_copy.GetGroupName());
  EXPECT_EQ(p2p_node_utils.GetTag(), p2p_node_utils_copy.GetTag());
  EXPECT_EQ(p2p_node_utils.GetPeerRank(), p2p_node_utils_copy.GetPeerRank());
  EXPECT_EQ(p2p_node_utils.GetLogicPeerRank(), p2p_node_utils_copy.GetLogicPeerRank());
  EXPECT_EQ(p2p_node_utils.GetDeviceIndices(), p2p_node_utils_copy.GetDeviceIndices());
}
}  // namespace ge
