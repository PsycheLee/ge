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
#include "dflow/compiler/partition/flow_graph_partition/flow_graph_partitioner.h"
#include "graph/load/model_manager/model_manager.h"
#include "local_engine/engine/host_cpu_engine.h"
#include "ge_running_env/fake_ops_kernel_builder.h"
#include "hybrid/common/npu_memory_allocator.h"
#include "graph/normal_graph/compute_graph_impl.h"
#include "ge_graph_dsl/graph_dsl.h"
#include "graph/debug/ge_attr_define.h"
#include "common/omg_util.h"
#include "graph/utils/op_desc_utils.h"
#include "graph/manager/graph_manager.h"
#include "dflow/inc/data_flow/partition/graph_deployment_optimizer.h"
#include "graph/utils/graph_utils_ex.h"

namespace ge {
namespace {
GeTensorDescPtr CreateTensorDesc(std::initializer_list<int64_t> shape, Format format = FORMAT_NCHW,
                                 DataType data_type = DT_FLOAT) {
  GeShape ge_shape{vector<int64_t>(shape)};
  GeTensorDescPtr tensor_desc = std::make_shared<GeTensorDesc>();
  tensor_desc->SetShape(ge_shape);
  tensor_desc->SetFormat(format);
  tensor_desc->SetDataType(data_type);
  return tensor_desc;
}

class NodeBuilder {
 public:
  NodeBuilder(const std::string &name, const std::string &type) { op_desc_ = std::make_shared<OpDesc>(name, type); }

  NodeBuilder &AddInputDesc(std::initializer_list<int64_t> shape = {1, 1, 224, 224}, Format format = FORMAT_NCHW,
                            DataType data_type = DT_FLOAT) {
    op_desc_->AddInputDesc(CreateTensorDesc(shape, format, data_type)->Clone());
    return *this;
  }

  NodeBuilder &AddOutputDesc(std::initializer_list<int64_t> shape = {1, 1, 224, 224}, Format format = FORMAT_NCHW,
                             DataType data_type = DT_FLOAT) {
    op_desc_->AddOutputDesc(CreateTensorDesc(shape, format, data_type)->Clone());
    return *this;
  }

  NodeBuilder &AddOutputDesc(GeTensorDescPtr tensor_desc) {
    op_desc_->AddOutputDesc(tensor_desc->Clone());
    return *this;
  }

  NodePtr Build(const ComputeGraphPtr &graph) {
    NodePtr node = graph->AddNode(op_desc_);
    return node;
  }

 private:
  OpDescPtr op_desc_;
};
}  // namespace

class UtestFlowGraphPartition : public testing::Test {
 protected:
  void SetUp() {
  }

  void TearDown() {
  }
};

TEST_F(UtestFlowGraphPartition, flow_graph_partition_test1) {
  // need open log for cover debug lines
  DEF_GRAPH(graph1) {
    auto data_0 = OP_CFG(DATA)
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_INDEX, 0)
        .Attr(ge::ATTR_NAME_FLOW_ATTR, true)
        .Attr(ge::ATTR_NAME_FLOW_ATTR_DEPTH, 16)
        .Attr(ge::ATTR_NAME_FLOW_ATTR_ENQUEUE_POLICY, "FIFO")
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op1 = OP_CFG("FakeType2Op")
        .InCnt(1)
        .OutCnt(1)
        .Attr(ge::ATTR_NAME_FLOW_ATTR, true)
        .Attr(ge::ATTR_NAME_FLOW_ATTR_DEPTH, 16)
        .Attr(ge::ATTR_NAME_FLOW_ATTR_ENQUEUE_POLICY, "FIFO")
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op2 = OP_CFG("FakeType2Op")
        .InCnt(1)
        .OutCnt(1)
        .Attr(ge::ATTR_NAME_FLOW_ATTR, true)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op3 = OP_CFG("FakeType2Op")
        .InCnt(1)
        .OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto net_output = OP_CFG(NETOUTPUT)
        .InCnt(1)
        .OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, {-1});

    CHAIN(NODE("_arg_0", data_0)->NODE("fused_op1", fake_type2_op1)->NODE("fused_op2", fake_type2_op2)
              ->NODE("fused_op3", fake_type2_op3)->NODE("Node_Output", net_output));
  };

  auto root_graph = ToComputeGraph(graph1);

  (void) AttrUtils::SetStr(*root_graph, ATTR_NAME_SESSION_GRAPH_ID, "0");
  FlowGraphPartitioner flow_graph_partitioner(root_graph);
  EXPECT_EQ(flow_graph_partitioner.Partition(), SUCCESS);
  EXPECT_EQ(root_graph->GetAllSubgraphs().size(), 3);
}

TEST_F(UtestFlowGraphPartition, flow_graph_partition_test2) {
  DEF_GRAPH(graph1) {
    auto data_0 = OP_CFG(DATA)
        .InCnt(1)
        .Attr(ATTR_NAME_INDEX, 0)
        .OutCnt(1).Attr(ge::ATTR_NAME_FLOW_ATTR, true)
        .OutputAttr(0, ge::ATTR_NAME_FLOW_ATTR, true)
        .OutputAttr(0, ge::ATTR_NAME_FLOW_ATTR_DEPTH, 16)
        .OutputAttr(0, ge::ATTR_NAME_FLOW_ATTR_ENQUEUE_POLICY, "FIFO")
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op1 = OP_CFG("FakeType2Op")
        .InCnt(1)
        .OutCnt(1)
        .OutputAttr(0, ge::ATTR_NAME_FLOW_ATTR, true)
        .OutputAttr(0, ge::ATTR_NAME_FLOW_ATTR_DEPTH, 12)
        .OutputAttr(0, ge::ATTR_NAME_FLOW_ATTR_ENQUEUE_POLICY, "FIFO")
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op2 = OP_CFG("FakeType2Op")
        .InCnt(1)
        .OutCnt(1)
        .InputAttr(0, ge::ATTR_NAME_FLOW_ATTR, true)
        .OutputAttr(0, ge::ATTR_NAME_FLOW_ATTR, true)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op3 = OP_CFG("FakeType2Op")
        .InCnt(1)
        .OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto net_output = OP_CFG(NETOUTPUT)
        .InCnt(1)
        .OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, {-1});

    CHAIN(NODE("_arg_0", data_0)->NODE("fused_op1", fake_type2_op1)->NODE("fused_op2", fake_type2_op2)
              ->NODE("fused_op3", fake_type2_op3)->NODE("Node_Output", net_output));
  };

  auto root_graph = ToComputeGraph(graph1);
  (void) AttrUtils::SetStr(*root_graph, ATTR_NAME_SESSION_GRAPH_ID, "0");
  FlowGraphPartitioner flow_graph_partitioner(root_graph);
  EXPECT_EQ(flow_graph_partitioner.Partition(), SUCCESS);
  EXPECT_EQ(root_graph->GetAllSubgraphs().size(), 3);
}

TEST_F(UtestFlowGraphPartition, flow_graph_partition_test3) {
  std::vector<int32_t> offsets = {0, 0};
  DEF_GRAPH(graph1) {
    auto data_0 = OP_CFG(DATA)
        .InCnt(1)
        .OutCnt(1).Attr(ge::ATTR_NAME_FLOW_ATTR, true)
        .Attr(ATTR_NAME_INDEX, 0)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto data_1 = OP_CFG(DATA)
        .InCnt(1)
        .OutCnt(1).Attr(ge::ATTR_NAME_FLOW_ATTR, true)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op1 = OP_CFG("FakeType2Op")
        .InCnt(2)
        .OutCnt(1)
        .Attr(ge::ATTR_NAME_INPUTS_ALIGN_ATTR, true)
        .Attr(ge::ATTR_NAME_INPUTS_ALIGN_INTERVAL, 0)
        .Attr(ge::ATTR_NAME_INPUTS_ALIGN_OFFSET, offsets)
        .OutputAttr(0, ge::ATTR_NAME_FLOW_ATTR, true)
        .OutputAttr(0, ge::ATTR_NAME_FLOW_ATTR_DEPTH, 12)
        .OutputAttr(0, ge::ATTR_NAME_FLOW_ATTR_ENQUEUE_POLICY, "FIFO")
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op2 = OP_CFG("FakeType2Op")
        .InCnt(2)
        .OutCnt(1)
        .Attr(ge::ATTR_NAME_INPUTS_ALIGN_ATTR, true)
        .Attr(ge::ATTR_NAME_INPUTS_ALIGN_INTERVAL, 0)
        .Attr(ge::ATTR_NAME_INPUTS_ALIGN_OFFSET, offsets)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op3 = OP_CFG("FakeType2Op")
        .InCnt(1)
        .OutCnt(1)
        .OutputAttr(0, ge::ATTR_NAME_FLOW_ATTR, true)
        .OutputAttr(0, ge::ATTR_NAME_FLOW_ATTR_DEPTH, 12)
        .OutputAttr(0, ge::ATTR_NAME_FLOW_ATTR_ENQUEUE_POLICY, "FIFO")
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto net_output = OP_CFG(NETOUTPUT)
        .InCnt(1)
        .OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, {-1});

    CHAIN(NODE("_arg_0", data_0)->NODE("fused_op1", fake_type2_op1)->NODE("fused_op2", fake_type2_op2)
              ->NODE("Node_Output", net_output));
    CHAIN(NODE("_arg_1", data_1)->NODE("fused_op1", fake_type2_op1));
    CHAIN(NODE("_arg_1", data_1)->EDGE(0, 0)->NODE("fused_op3", fake_type2_op3)->NODE("fused_op2", fake_type2_op2));
  };

  auto root_graph = ToComputeGraph(graph1);
  (void) AttrUtils::SetStr(*root_graph, ATTR_NAME_SESSION_GRAPH_ID, "0");
  FlowGraphPartitioner flow_graph_partitioner(root_graph);
  EXPECT_EQ(flow_graph_partitioner.Partition(), SUCCESS);
  EXPECT_EQ(root_graph->GetAllSubgraphs().size(), 3);
}

TEST_F(UtestFlowGraphPartition, flow_graph_partition_test4) {
  DEF_GRAPH(graph1) {
    auto var_0 = OP_CFG(VARIABLE)
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_INDEX, 0)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op1 = OP_CFG("FakeType2Op")
        .InCnt(2)
        .OutCnt(1)
        .OutputAttr(0, ge::ATTR_NAME_FLOW_ATTR, true)
        .OutputAttr(0, ge::ATTR_NAME_FLOW_ATTR_DEPTH, 12)
        .OutputAttr(0, ge::ATTR_NAME_FLOW_ATTR_ENQUEUE_POLICY, "FIFO")
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op2 = OP_CFG("FakeType2Op")
        .InCnt(2)
        .OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto net_output = OP_CFG(NETOUTPUT)
        .InCnt(1)
        .OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, {-1});

    CHAIN(NODE("_arg_0", var_0)->NODE("fused_op1", fake_type2_op1)->NODE("fused_op2", fake_type2_op2)
              ->NODE("Node_Output", net_output));
  };

  auto root_graph = ToComputeGraph(graph1);
  const auto var = root_graph->FindFirstNodeMatchType(VARIABLE);
  const map<string, uint32_t> name_index = {{"var", 0}};
  var->GetOpDesc()->UpdateInputName(name_index);
  var->GetOpDesc()->UpdateOutputName(name_index);
  (void) AttrUtils::SetStr(*root_graph, ATTR_NAME_SESSION_GRAPH_ID, "0");
  FlowGraphPartitioner flow_graph_partitioner(root_graph);
  EXPECT_NE(flow_graph_partitioner.Partition(), SUCCESS);
}

TEST_F(UtestFlowGraphPartition, flow_graph_partition_test5) {
  DEF_GRAPH(graph1) {
    auto data_0 = OP_CFG(DATA)
        .InCnt(1)
        .OutCnt(1).Attr(ge::ATTR_NAME_FLOW_ATTR, true)
        .Attr(ATTR_NAME_INDEX, 0)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op1 = OP_CFG("FakeType2Op")
        .InCnt(2)
        .OutCnt(1)
        .OutputAttr(0, ge::ATTR_NAME_FLOW_ATTR, true)
        .OutputAttr(0, ge::ATTR_NAME_FLOW_ATTR_DEPTH, -1)
        .OutputAttr(0, ge::ATTR_NAME_FLOW_ATTR_ENQUEUE_POLICY, "FIFO")
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op2 = OP_CFG("FakeType2Op")
        .InCnt(2)
        .OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto net_output = OP_CFG(NETOUTPUT)
        .InCnt(1)
        .OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, {-1});

    CHAIN(NODE("_arg_0", data_0)->NODE("fused_op1", fake_type2_op1)->NODE("fused_op2", fake_type2_op2)
              ->NODE("Node_Output", net_output));
  };

  auto root_graph = ToComputeGraph(graph1);
  (void) AttrUtils::SetStr(*root_graph, ATTR_NAME_SESSION_GRAPH_ID, "0");
  FlowGraphPartitioner flow_graph_partitioner(root_graph);
  EXPECT_NE(flow_graph_partitioner.Partition(), SUCCESS);
}

TEST_F(UtestFlowGraphPartition, flow_graph_partition_test6) {
  DEF_GRAPH(graph1) {
    auto data_0 = OP_CFG(DATA)
        .InCnt(1)
        .OutCnt(1).Attr(ge::ATTR_NAME_FLOW_ATTR, true)
        .Attr(ATTR_NAME_INDEX, 0)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op1 = OP_CFG("FakeType2Op")
        .InCnt(2)
        .OutCnt(1)
        .OutputAttr(0, ge::ATTR_NAME_FLOW_ATTR, true)
        .OutputAttr(0, ge::ATTR_NAME_FLOW_ATTR_DEPTH, 1)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op2 = OP_CFG("FakeType2Op")
        .InCnt(2)
        .OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto net_output = OP_CFG(NETOUTPUT)
        .InCnt(1)
        .OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, {-1});

    CHAIN(NODE("_arg_0", data_0)->NODE("fused_op1", fake_type2_op1)->NODE("fused_op2", fake_type2_op2)
              ->NODE("Node_Output", net_output));
  };

  auto root_graph = ToComputeGraph(graph1);
  NodePtr fused_op1_node = root_graph->FindNode("fused_op1");
  auto out_tensor = fused_op1_node->GetOpDesc()->MutableOutputDesc(0);
  (void) AttrUtils::SetStr(*out_tensor, ge::ATTR_NAME_FLOW_ATTR_ENQUEUE_POLICY, "FILO");
  (void) AttrUtils::SetStr(*root_graph, ATTR_NAME_SESSION_GRAPH_ID, "0");
  FlowGraphPartitioner flow_graph_partitioner(root_graph);
  EXPECT_NE(flow_graph_partitioner.Partition(), SUCCESS);
}

TEST_F(UtestFlowGraphPartition, flow_graph_do_partition) {
  DEF_GRAPH(graph1) {
    auto data_0 = OP_CFG(DATA)
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_INDEX, 0)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op1 = OP_CFG(PARTITIONEDCALL)
        .InCnt(1)
        .OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op2 = OP_CFG("FakeType2Op")
        .InCnt(1)
        .OutCnt(1)
        .Attr(ge::ATTR_NAME_FLOW_ATTR, true)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op3 = OP_CFG("FakeType2Op")
        .InCnt(1)
        .OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op4 = OP_CFG("FakeType2Op")
        .InCnt(1)
        .OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto net_output = OP_CFG(NETOUTPUT)
        .InCnt(1)
        .OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, {-1});

    CHAIN(NODE("_arg_0", data_0)->NODE("partitioned_call1", fake_type2_op1)
              ->NODE("fused_op2", fake_type2_op2)
              ->NODE("fused_op3", fake_type2_op3)
              ->NODE("fused_op4", fake_type2_op4)
              ->NODE("Node_Output", net_output));
  };

  DEF_GRAPH(subgraph) {
    auto op_ptr = OP_CFG(DATA)
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_PARENT_NODE_INDEX, 0)
        .Attr("_ge_attr_op_kernel_lib_name", "DNN_VM_GE_LOCAL_OP_STORE")
        .Build("sub_data1");

    auto transdata = OP_CFG("FakeType2Op")
        .InCnt(1)
        .OutCnt(1)
        .Attr("_ge_attr_op_kernel_lib_name", "aicpu_tf_kernel")
        .Attr("op_para_size", 1)
        .Build("transdata1");

    auto netoutput = OP_CFG(NETOUTPUT).InCnt(1).OutCnt(1).Build("netoutput");
    CHAIN(NODE(op_ptr)->NODE(transdata)->NODE(netoutput));
  };

  auto sub_graph = ToGeGraph(subgraph);
  auto compute_sub_graph = ge::GraphUtilsEx::GetComputeGraph(sub_graph);

  auto root_graph = ToComputeGraph(graph1);
  auto graph = GraphUtilsEx::CreateGraphFromComputeGraph(root_graph);
  (void) AttrUtils::SetStr(*root_graph, ATTR_NAME_SESSION_GRAPH_ID, "0");
  const auto partitioned_call_1 = root_graph->FindFirstNodeMatchType(PARTITIONEDCALL);
  partitioned_call_1->GetOpDesc()->AddSubgraphName("subgraph");
  partitioned_call_1->GetOpDesc()->SetSubgraphInstanceName(0, "subgraph");

  const auto netoutput = compute_sub_graph->FindFirstNodeMatchType(NETOUTPUT);
  AttrUtils::SetInt(netoutput->GetOpDesc()->MutableInputDesc(0), ATTR_NAME_PARENT_NODE_INDEX, 0);
  compute_sub_graph->SetParentGraph(root_graph);
  compute_sub_graph->SetParentNode(partitioned_call_1);
  root_graph->AddSubGraph(compute_sub_graph);
  FlowGraphPartitioner flow_graph_partitioner(root_graph);
  EXPECT_EQ(flow_graph_partitioner.DoPartition(), SUCCESS);
}

TEST_F(UtestFlowGraphPartition, flow_graph_partition_test7) {
  std::vector<int32_t> offsets = {-2, -2};
  DEF_GRAPH(graph1) {
    auto data_0 = OP_CFG(DATA)
        .InCnt(1)
        .OutCnt(1).Attr(ge::ATTR_NAME_FLOW_ATTR, true)
        .Attr(ATTR_NAME_INDEX, 0)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto data_1 = OP_CFG(DATA)
        .InCnt(1)
        .OutCnt(1).Attr(ge::ATTR_NAME_FLOW_ATTR, true)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op1 = OP_CFG("FakeType2Op")
        .InCnt(2)
        .OutCnt(1)
        .Attr(ge::ATTR_NAME_INPUTS_ALIGN_ATTR, true)
        .Attr(ge::ATTR_NAME_INPUTS_ALIGN_INTERVAL, 0)
        .Attr(ge::ATTR_NAME_INPUTS_ALIGN_OFFSET, offsets)
        .OutputAttr(0, ge::ATTR_NAME_FLOW_ATTR, true)
        .OutputAttr(0, ge::ATTR_NAME_FLOW_ATTR_DEPTH, 12)
        .OutputAttr(0, ge::ATTR_NAME_FLOW_ATTR_ENQUEUE_POLICY, "FIFO")
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op2 = OP_CFG("FakeType2Op")
        .InCnt(2)
        .OutCnt(1)
        .Attr(ge::ATTR_NAME_INPUTS_ALIGN_ATTR, true)
        .Attr(ge::ATTR_NAME_INPUTS_ALIGN_INTERVAL, 0)
        .Attr(ge::ATTR_NAME_INPUTS_ALIGN_OFFSET, offsets)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op3 = OP_CFG("FakeType2Op")
        .InCnt(1)
        .OutCnt(1)
        .OutputAttr(0, ge::ATTR_NAME_FLOW_ATTR, true)
        .OutputAttr(0, ge::ATTR_NAME_FLOW_ATTR_DEPTH, 12)
        .OutputAttr(0, ge::ATTR_NAME_FLOW_ATTR_ENQUEUE_POLICY, "FIFO")
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto net_output = OP_CFG(NETOUTPUT)
        .InCnt(1)
        .OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, {-1});

    CHAIN(NODE("_arg_0", data_0)->NODE("fused_op1", fake_type2_op1)->NODE("fused_op2", fake_type2_op2)
              ->NODE("Node_Output", net_output));
    CHAIN(NODE("_arg_1", data_1)->NODE("fused_op1", fake_type2_op1));
    CHAIN(NODE("_arg_1", data_1)->EDGE(0, 0)->NODE("fused_op3", fake_type2_op3)->NODE("fused_op2", fake_type2_op2));
  };

  ComputeGraphPtr root_graph = ToComputeGraph(graph1);
  (void) AttrUtils::SetStr(*root_graph, ATTR_NAME_SESSION_GRAPH_ID, "0");
  auto fused_op1_node = root_graph->FindNode("fused_op1");
  EXPECT_EQ(AttrUtils::SetListInt(fused_op1_node->GetOpDesc(), ge::ATTR_NAME_INPUTS_ALIGN_OFFSET, offsets), true);
  FlowGraphPartitioner flow_graph_partitioner(root_graph);
  EXPECT_NE(flow_graph_partitioner.Partition(), SUCCESS);
}

TEST_F(UtestFlowGraphPartition, flow_graph_partition_test8) {
  std::vector<int32_t> offsets = {0, 0};
  DEF_GRAPH(graph1) {
    auto data_0 = OP_CFG(DATA)
        .InCnt(1)
        .OutCnt(1).Attr(ge::ATTR_NAME_FLOW_ATTR, true)
        .Attr(ATTR_NAME_INDEX, 0)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto data_1 = OP_CFG(DATA)
        .InCnt(1)
        .OutCnt(1).Attr(ge::ATTR_NAME_FLOW_ATTR, true)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op1 = OP_CFG("FakeType2Op")
        .InCnt(2)
        .OutCnt(1)
        .Attr(ge::ATTR_NAME_INPUTS_ALIGN_ATTR, true)
        .Attr(ge::ATTR_NAME_INPUTS_ALIGN_INTERVAL, -2)
        .Attr(ge::ATTR_NAME_INPUTS_ALIGN_OFFSET, offsets)
        .OutputAttr(0, ge::ATTR_NAME_FLOW_ATTR, true)
        .OutputAttr(0, ge::ATTR_NAME_FLOW_ATTR_DEPTH, 12)
        .OutputAttr(0, ge::ATTR_NAME_FLOW_ATTR_ENQUEUE_POLICY, "FIFO")
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op2 = OP_CFG("FakeType2Op")
        .InCnt(2)
        .OutCnt(1)
        .Attr(ge::ATTR_NAME_INPUTS_ALIGN_ATTR, true)
        .Attr(ge::ATTR_NAME_INPUTS_ALIGN_INTERVAL, 0)
        .Attr(ge::ATTR_NAME_INPUTS_ALIGN_OFFSET, offsets)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op3 = OP_CFG("FakeType2Op")
        .InCnt(1)
        .OutCnt(1)
        .OutputAttr(0, ge::ATTR_NAME_FLOW_ATTR, true)
        .OutputAttr(0, ge::ATTR_NAME_FLOW_ATTR_DEPTH, 12)
        .OutputAttr(0, ge::ATTR_NAME_FLOW_ATTR_ENQUEUE_POLICY, "FIFO")
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto net_output = OP_CFG(NETOUTPUT)
        .InCnt(1)
        .OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, {-1});

    CHAIN(NODE("_arg_0", data_0)->NODE("fused_op1", fake_type2_op1)->NODE("fused_op2", fake_type2_op2)
              ->NODE("Node_Output", net_output));
    CHAIN(NODE("_arg_1", data_1)->NODE("fused_op1", fake_type2_op1));
    CHAIN(NODE("_arg_1", data_1)->EDGE(0, 0)->NODE("fused_op3", fake_type2_op3)->NODE("fused_op2", fake_type2_op2));
  };

  auto root_graph = ToComputeGraph(graph1);
  (void) AttrUtils::SetStr(*root_graph, ATTR_NAME_SESSION_GRAPH_ID, "0");
  FlowGraphPartitioner flow_graph_partitioner(root_graph);
  EXPECT_NE(flow_graph_partitioner.Partition(), SUCCESS);
}

TEST_F(UtestFlowGraphPartition, flow_graph_partition_test9) {
  DEF_GRAPH(graph1) {
    auto data_0 = OP_CFG(DATA)
        .InCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op1 = OP_CFG("FakeType2Op")
        .InCnt(1)
        .OutCnt(1)
        .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "NPU")
        .InputAttr(0, ge::ATTR_NAME_FLOW_ATTR, false)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op2 = OP_CFG("FakeType2Op")
        .InCnt(1)
        .OutCnt(1)
        .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "NPU")
        .InputAttr(0, ge::ATTR_NAME_FLOW_ATTR, false)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op3 = OP_CFG("FakeType2Op")
        .InCnt(1)
        .OutCnt(1)
        .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "NPU")
        .InputAttr(0, ge::ATTR_NAME_FLOW_ATTR, true)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto net_output = OP_CFG(NETOUTPUT)
        .InCnt(1)
        .OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, {-1});

    CHAIN(NODE("_arg_0", data_0)->NODE("fused_op1", fake_type2_op1)->NODE("fused_op2", fake_type2_op2)
              ->NODE("fused_op3", fake_type2_op3)->NODE("Node_Output", net_output));
  };

  auto root_graph = ToComputeGraph(graph1);
  (void) AttrUtils::SetStr(*root_graph, ATTR_NAME_SESSION_GRAPH_ID, "0");
  FlowGraphPartitioner flow_graph_partitioner(root_graph);
  EXPECT_EQ(flow_graph_partitioner.Partition(), SUCCESS);
  EXPECT_EQ(root_graph->GetAllSubgraphs().size(), 2);
}

TEST_F(UtestFlowGraphPartition, flow_graph_partition_test10_mismatch_edge_attr) {
  DEF_GRAPH(graph1) {
    auto data_0 = OP_CFG(DATA)
        .InCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op1 = OP_CFG("FakeType2Op")
        .InCnt(1)
        .OutCnt(1)
        .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "NPU")
        .InputAttr(0, ge::ATTR_NAME_FLOW_ATTR, false)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    // fake_type2_op2 out flow attr is diff from fake_type2_op3 in flow attr
    auto fake_type2_op2 = OP_CFG("FakeType2Op")
        .InCnt(1)
        .OutCnt(1)
        .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "NPU")
        .InputAttr(0, ge::ATTR_NAME_FLOW_ATTR, false)
        .OutputAttr(0, ge::ATTR_NAME_FLOW_ATTR, false)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op3 = OP_CFG("FakeType2Op")
        .InCnt(1)
        .OutCnt(1)
        .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "NPU")
        .InputAttr(0, ge::ATTR_NAME_FLOW_ATTR, true)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto net_output = OP_CFG(NETOUTPUT)
        .InCnt(1)
        .OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, {-1});

    CHAIN(NODE("_arg_0", data_0)->NODE("fused_op1", fake_type2_op1)->NODE("fused_op2", fake_type2_op2)
        ->NODE("fused_op3", fake_type2_op3)->NODE("Node_Output", net_output));
  };

  auto root_graph = ToComputeGraph(graph1);
  (void) AttrUtils::SetStr(*root_graph, ATTR_NAME_SESSION_GRAPH_ID, "0");
  FlowGraphPartitioner flow_graph_partitioner(root_graph);
  EXPECT_NE(flow_graph_partitioner.Partition(), SUCCESS);
}

TEST_F(UtestFlowGraphPartition, flow_graph_partition_test10_mismatch_edge_attr2) {
  std::vector<int32_t> offsets{0, 0};
  DEF_GRAPH(graph1) {
    auto data_0 = OP_CFG(DATA)
        .InCnt(1)
        .OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto data_1 = OP_CFG(DATA)
        .InCnt(1)
        .OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op1 = OP_CFG("FakeType2Op")
        .InCnt(1)
        .OutCnt(1)
        .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "HOST_CPU")
        .Attr(ge::ATTR_NAME_FLOW_ATTR_ENQUEUE_POLICY, "FIFO")
        .Attr(ge::ATTR_NAME_FLOW_ATTR, true)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op2 = OP_CFG("FakeType2Op")
        .InCnt(1)
        .OutCnt(1)
        .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "NPU")
        .Attr(ge::ATTR_NAME_FLOW_ATTR_ENQUEUE_POLICY, "FIFO")
        .Attr(ge::ATTR_NAME_FLOW_ATTR, true)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op3 = OP_CFG("FakeType2Op")
        .InCnt(2)
        .OutCnt(1)
        .Attr(ATTR_NAME_INPUTS_ALIGN_ATTR, true)
        .Attr(ATTR_NAME_INPUTS_ALIGN_INTERVAL, 1)
        .Attr(ATTR_NAME_INPUTS_ALIGN_OFFSET, offsets)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto net_output = OP_CFG(NETOUTPUT)
        .InCnt(1)
        .OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, {-1});

    CHAIN(NODE("_arg_0", data_0)
              ->NODE("neg", fake_type2_op1)
              ->NODE("add1", fake_type2_op3)
              ->NODE("netoutput", net_output));
    CHAIN(NODE("_arg_1", data_1)->NODE("square", fake_type2_op2)->NODE("add1", fake_type2_op3));
  };

  auto root_graph = ToComputeGraph(graph1);
  (void) AttrUtils::SetStr(*root_graph, ATTR_NAME_SESSION_GRAPH_ID, "0");
  FlowGraphPartitioner flow_graph_partitioner(root_graph);
  EXPECT_EQ(flow_graph_partitioner.Partition(), SUCCESS);
  EXPECT_EQ(root_graph->GetAllSubgraphs().size(), 3);
}

TEST_F(UtestFlowGraphPartition, flow_graph_partition_test11) {
  DEF_GRAPH(graph1) {
    auto data_0 = OP_CFG(DATA)
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_INDEX, 0)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto data_1 = OP_CFG(DATA)
        .InCnt(1)
        .OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto data_2 = OP_CFG(DATA)
        .InCnt(1)
        .OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op1 = OP_CFG("FakeType2Op")
        .InCnt(1)
        .OutCnt(1)
        .Attr(ge::ATTR_NAME_FLOW_ATTR, true)
        .Attr(ge::ATTR_NAME_FLOW_ATTR_DEPTH, 12)
        .Attr(ge::ATTR_NAME_FLOW_ATTR_ENQUEUE_POLICY, "FIFO")
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op2 = OP_CFG("FakeType2Op")
        .InCnt(2)
        .OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op3 = OP_CFG("FakeType2Op")
        .InCnt(2)
        .OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto net_output = OP_CFG(NETOUTPUT)
        .InCnt(1)
        .OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, {-1});

    CHAIN(NODE("_arg_0", data_0)->NODE("fused_op1", fake_type2_op1)->NODE("fused_op3", fake_type2_op3)
              ->NODE("Node_Output", net_output));
    CHAIN(NODE("_arg_1", data_1)->NODE("fused_op2", fake_type2_op2)->NODE("fused_op3", fake_type2_op3));
    CHAIN(NODE("_arg_2", data_2)->NODE("fused_op2", fake_type2_op2));
  };

  auto root_graph = ToComputeGraph(graph1);
  (void) AttrUtils::SetStr(*root_graph, ATTR_NAME_SESSION_GRAPH_ID, "0");
  FlowGraphPartitioner flow_graph_partitioner(root_graph);
  EXPECT_EQ(flow_graph_partitioner.Partition(), SUCCESS);
  EXPECT_EQ(root_graph->GetAllSubgraphs().size(), 2);
}

// 待aoe依赖去除后 删除头文件 该用例也可以删除
TEST_F(UtestFlowGraphPartition, graph_partition_interface) {
  GraphDeploymentOptimizer optimizer;
  ComputeGraphPtr root_graph = std::make_shared<ComputeGraph>("test");
  EXPECT_EQ(optimizer.OptimizeForAutoDeploy(root_graph, root_graph), SUCCESS);
  EXPECT_EQ(optimizer.OptimizeByRecomputation(root_graph), SUCCESS);
  std::vector<std::pair<NodePtr, tp::NodeSliceStrategy>> nodes_sliced_infos;
  EXPECT_EQ(optimizer.OptimizeByGraphSlicing(nodes_sliced_infos, root_graph), SUCCESS);
}
} // namespace ge
