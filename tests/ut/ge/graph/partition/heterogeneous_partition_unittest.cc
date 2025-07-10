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
#include "dflow/compiler/partition/heterogeneous_partition/heterogeneous_partitioner.h"
#include "dflow/compiler/partition/parallel_partition/tensor_parallel/tensor_parallel_utils.h"
#include "graph/load/model_manager/model_manager.h"
#include "local_engine/engine/host_cpu_engine.h"
#include "dflow/base/manager/process_node_engine_manager.h"
#include "dflow/compiler/npu/npu_process_node_engine.h"
#include "dflow/compiler/cpu/cpu_process_node_engine.h"
#include "graph/normal_graph/compute_graph_impl.h"
#include "ge_graph_dsl/graph_dsl.h"
#include "graph/debug/ge_attr_define.h"
#include "common/types.h"
#include "graph/manager/graph_manager.h"
#include "graph/passes/graph_builder_utils.h"
#include "graph/utils/graph_utils_ex.h"
#include "register/optimization_option_registry.h"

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

class UtestHeterogeneousPartition : public testing::Test {
 protected:
  void SetUp() {
    auto npu_engine = std::make_shared<NPUProcessNodeEngine>();
    auto host_cpu_engine = std::make_shared<CPUProcessNodeEngine>();
    ProcessNodeEngineManager::GetInstance().init_flag_ = false;
    auto fn = []()->::ge::ProcessNodeEngine * { return new (std::nothrow) ge::NPUProcessNodeEngine(); };
    auto fn_cpu = []()->::ge::ProcessNodeEngine * { return new (std::nothrow) ge::CPUProcessNodeEngine(); };
    ProcessNodeEngineManager::GetInstance().RegisterEngine("NPU", npu_engine, fn);
    ProcessNodeEngineManager::GetInstance().RegisterEngine("HOST_CPU", host_cpu_engine, fn_cpu);
    GetThreadLocalContext().GetOo().Initialize({}, OptionRegistry::GetInstance().GetRegisteredOptTable());
  }
  NodePtr MyAddNode(ut::GraphBuilder &builder, const std::string &name, const std::string &type, int in_cnt, int out_cnt,
                    Format format = FORMAT_NCHW, DataType data_type = DT_FLOAT) {
    auto node = builder.AddNode(name, type, in_cnt, out_cnt);
    auto op_desc = node->GetOpDesc();
    op_desc->SetInputOffset(std::vector<int64_t>(in_cnt));
    op_desc->SetOutputOffset(std::vector<int64_t>(out_cnt));
    return node;
  };

  void TearDown() {
  }
};

TEST_F(UtestHeterogeneousPartition, heterogeneous_partition_test1) {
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
        .Attr(ge::ATTR_NAME_FLOW_ATTR_DEPTH, 12)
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
  HeterogeneousPartitioner heterogeneous_partitioner(root_graph);
  EXPECT_EQ(heterogeneous_partitioner.Partition(), GRAPH_SUCCESS);
  EXPECT_EQ(root_graph->GetAllSubgraphs().size(), 0);
}

TEST_F(UtestHeterogeneousPartition, heterogeneous_partition_test2) {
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
  HeterogeneousPartitioner heterogeneous_partitioner(root_graph);
  EXPECT_EQ(heterogeneous_partitioner.Partition(), GRAPH_SUCCESS);
  EXPECT_EQ(root_graph->GetAllSubgraphs().size(), 0);
}

TEST_F(UtestHeterogeneousPartition, heterogeneous_partition_test3) {
  DEF_GRAPH(graph1) {
    auto data_0 = OP_CFG(DATA)
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_INDEX, 0)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op1 = OP_CFG("FakeType2Op")
        .InCnt(1)
        .OutCnt(1)
        .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "HOST_CPU")
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op2 = OP_CFG("FakeType2Op")
        .InCnt(1)
        .OutCnt(1)
        .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "NPU")
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op3 = OP_CFG("FakeType2Op")
        .InCnt(1)
        .OutCnt(1)
        .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "HOST_CPU")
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
  HeterogeneousPartitioner heterogeneous_partitioner(root_graph);
  EXPECT_EQ(heterogeneous_partitioner.Partition(), GRAPH_SUCCESS);
  EXPECT_EQ(root_graph->GetAllSubgraphs().size(), 3);
}

TEST_F(UtestHeterogeneousPartition, heterogeneous_partition_test4) {
  DEF_GRAPH(graph1) {
    auto data_0 = OP_CFG(DATA)
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_INDEX, 0)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op1 = OP_CFG("FakeType2Op")
        .InCnt(1)
        .OutCnt(1)
        .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "HOST_CPU")
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op2 = OP_CFG("FakeType2Op")
        .InCnt(1)
        .OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op3 = OP_CFG("FakeType2Op")
        .InCnt(1)
        .OutCnt(1)
        .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "HOST_CPU")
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
  HeterogeneousPartitioner heterogeneous_partitioner(root_graph);
  EXPECT_EQ(heterogeneous_partitioner.Partition(), GRAPH_SUCCESS);
  EXPECT_EQ(root_graph->GetAllSubgraphs().size(), 3);
}
/*
 *               NetOutput
 *                  |
 *  + --------------------------- +
 *  |              |              |
 *  |     Subgraph-1-NetOutput    |
 *  |             |               |
 *  |        c   o   n   v        | -------> (partitionedcall | subgraph0)
 *  |      /             \        |
 *  |  data00         data01      |
 *  + --------------------------- +
 *            /    \
 *         data1 data2
 */
TEST_F(UtestHeterogeneousPartition, heterogeneous_partition_test5) {
  NodePtr partitioned_call0;
  ComputeGraphPtr root_graph;
  ComputeGraphPtr subgraph0;

  {  // build root_graph
    auto builder_root = ut::GraphBuilder("root_graph");
    auto data0 = MyAddNode(builder_root, "data0", DATA, 1, 1);
    auto data1 = MyAddNode(builder_root, "data1", DATA, 1, 1);

    partitioned_call0 = MyAddNode(builder_root, "partitioned_call0", PARTITIONEDCALL, 2, 1);
    auto net_output_root = MyAddNode(builder_root, "net_output_root", NETOUTPUT, 1, 1);

    AttrUtils::SetInt(data0->GetOpDesc(), ATTR_NAME_INDEX, 0);
    AttrUtils::SetInt(data1->GetOpDesc(), ATTR_NAME_INDEX, 1);

    builder_root.AddDataEdge(data0, 0, partitioned_call0, 0);
    builder_root.AddDataEdge(data1, 0, partitioned_call0, 1);
    builder_root.AddDataEdge(partitioned_call0, 0, net_output_root, 0);
    root_graph = builder_root.GetGraph();
  }

  {  // build subgraph0
    auto builder_subgraph0 = ut::GraphBuilder("subgraph0");
    auto data00 = MyAddNode(builder_subgraph0, "data00", DATA, 1, 1);
    auto data01 = MyAddNode(builder_subgraph0, "data01", DATA, 1, 1);
    auto conv_node0 = MyAddNode(builder_subgraph0, "conv0_node", CONV2D, 2, 1);
    auto conv_node1 = MyAddNode(builder_subgraph0, "conv1_node", CONV2D, 2, 1);
    auto net_output_subgraph0 = MyAddNode(builder_subgraph0, "Subgraph0-NetOutput", NETOUTPUT, 2, 1);

    AttrUtils::SetInt(data00->GetOpDesc(), ATTR_NAME_INDEX, 0);
    AttrUtils::SetInt(data01->GetOpDesc(), ATTR_NAME_INDEX, 1);

    AttrUtils::SetInt(data00->GetOpDesc(), ATTR_NAME_PARENT_NODE_INDEX, 0);
    AttrUtils::SetInt(data01->GetOpDesc(), ATTR_NAME_PARENT_NODE_INDEX, 1);


    builder_subgraph0.AddDataEdge(data00, 0, conv_node0, 0);
    builder_subgraph0.AddDataEdge(data01, 0, conv_node0, 1);

    builder_subgraph0.AddDataEdge(conv_node0, 0, net_output_subgraph0, 0);
    builder_subgraph0.AddDataEdge(conv_node1, 0, net_output_subgraph0, 1);
    subgraph0 = builder_subgraph0.GetGraph();

    subgraph0->SetParentNode(partitioned_call0);
    subgraph0->SetParentGraph(root_graph);
    partitioned_call0->GetOpDesc()->AddSubgraphName("subgraph0");
    partitioned_call0->GetOpDesc()->SetSubgraphInstanceName(0, "subgraph0");
    root_graph->AddSubgraph("subgraph0", subgraph0);
  }
  string pne_host_cpu_engine = "HOST_CPU";
  (void)AttrUtils::SetStr(partitioned_call0->GetOpDesc(), ATTR_NAME_PROCESS_NODE_ENGINE_ID, pne_host_cpu_engine);
  (void) AttrUtils::SetStr(*root_graph, ATTR_NAME_SESSION_GRAPH_ID, "0");
  HeterogeneousPartitioner heterogeneous_partitioner(root_graph);
  EXPECT_EQ(heterogeneous_partitioner.Partition(), GRAPH_SUCCESS);
  EXPECT_EQ(root_graph->GetAllSubgraphs().size(), 2);
  EXPECT_EQ(tp::TensorParallelUtils::SinkSubgraphsOwnerShipToPartitionGraph(root_graph), SUCCESS);
  EXPECT_EQ(root_graph->GetAllSubgraphs().size(), 1);
}

TEST_F(UtestHeterogeneousPartition, heterogeneous_partition_test6) {
  DEF_GRAPH(graph1) {
    auto data_0 = OP_CFG(DATA)
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_INDEX, 0)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op1 = OP_CFG("FakeType2Op")
        .InCnt(1)
        .OutCnt(2)
        .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "HOST_CPU")
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op2 = OP_CFG("FakeType2Op")
        .InCnt(1)
        .OutCnt(1)
        .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "NPU")
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op3 = OP_CFG("FakeType2Op")
        .InCnt(2)
        .OutCnt(1)
        .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "HOST_CPU")
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op4 = OP_CFG("FakeType2Op")
        .InCnt(1)
        .OutCnt(1)
        .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "HOST_CPU")
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto net_output = OP_CFG(NETOUTPUT)
        .InCnt(1)
        .OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, {-1});

    CHAIN(NODE("_arg_0", data_0)->NODE("fused_op1", fake_type2_op1)->NODE("fused_op2", fake_type2_op2)
              ->NODE("fused_op3", fake_type2_op3)->NODE("Node_Output", net_output));
    CHAIN(NODE("fused_op1", fake_type2_op1)->NODE("fused_op4", fake_type2_op4)->NODE("fused_op3", fake_type2_op3));
  };

  auto root_graph = ToComputeGraph(graph1);
  (void) AttrUtils::SetStr(*root_graph, ATTR_NAME_SESSION_GRAPH_ID, "0");
  HeterogeneousPartitioner heterogeneous_partitioner(root_graph);
  EXPECT_EQ(heterogeneous_partitioner.Partition(), GRAPH_SUCCESS);
  EXPECT_EQ(root_graph->GetAllSubgraphs().size(), 3);
}

TEST_F(UtestHeterogeneousPartition, heterogeneous_partition_test7) {
  DEF_GRAPH(graph1) {
    auto const_0 = OP_CFG(CONSTANT)
        .InCnt(0)
        .OutCnt(1)
        .Attr(ATTR_NAME_INDEX, 0)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op1 = OP_CFG("FakeType2Op")
        .InCnt(1)
        .OutCnt(2)
        .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "NPU")
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op2 = OP_CFG("FakeType2Op")
        .InCnt(1)
        .OutCnt(1)
        .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "NPU")
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto const_1 = OP_CFG(CONSTANT)
        .InCnt(0)
        .OutCnt(1)
        .Attr(ATTR_NAME_INDEX, 0)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op3 = OP_CFG("FakeType2Op")
        .InCnt(2)
        .OutCnt(1)
        .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "NPU")
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op4 = OP_CFG("FakeType2Op")
        .InCnt(1)
        .OutCnt(1)
        .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "HOST_CPU")
        .TensorDesc(FORMAT_ND, DT_INT32, {16});
    auto fake_type2_op5 = OP_CFG("FakeType2Op")
        .InCnt(1)
        .OutCnt(1)
        .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "NPU")
        .TensorDesc(FORMAT_ND, DT_INT32, {16});
    auto arg0 = OP_CFG(DATA)
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_INDEX, 0)
        .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "HOST_CPU")
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto net_output = OP_CFG(NETOUTPUT)
        .InCnt(2)
        .OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, {-1});

    CHAIN(NODE("c0", const_0)->NODE("fused_op1", fake_type2_op1)->NODE("fused_op2", fake_type2_op2)
              ->NODE("Node_Output", net_output));
    CHAIN(NODE("c1", const_1)->NODE("fused_op3", fake_type2_op3)
              ->NODE("Node_Output", net_output));
    CHAIN(NODE("arg0", arg0)->NODE("fused_op4", fake_type2_op4)->NODE("fused_op5", fake_type2_op5)
              ->NODE("Node_Output", net_output));
  };

  auto root_graph = ToComputeGraph(graph1);
  (void) AttrUtils::SetStr(*root_graph, ATTR_NAME_SESSION_GRAPH_ID, "0");
  HeterogeneousPartitioner heterogeneous_partitioner(root_graph);
  EXPECT_EQ(heterogeneous_partitioner.Partition(), GRAPH_SUCCESS);
  EXPECT_EQ(root_graph->GetAllSubgraphs().size(), 2);
}

//
//┌───────────┐  (1,0)   ┌───────────┐  (0,0)   ┌───────────┐  (0,2)   ┌─────────────┐
//│   arg0    │ ───────> │ fused_op4 │ ───────> │ fused_op5 │ ───────> │ Node_Output │ <┐
//└───────────┘          └───────────┘          └───────────┘          └─────────────┘  │
//│                                                                      ∧              │
//│ (0,0)                                                                │              │
//∨                                                                      │              │
//┌───────────┐  (0,1)                                                   │              │ (0,0)
//│ fused_op3 │ ─────────────────────────────────────────────────────────┘              │
//└───────────┘              Host                   Host                                │
//┌───────────┐  (0,0)   ┌───────────┐  (0,0)   ┌───────────┐                           │
//│    c0     │ ───────> │ fused_op1 │ ───────> │ fused_op2 │ ──────────────────────────┘
//└───────────┘          └───────────┘          └───────────┘
TEST_F(UtestHeterogeneousPartition, heterogeneous_partition_test8) {
  DEF_GRAPH(graph1) {
    auto const_0 = OP_CFG(CONSTANT)
        .InCnt(0)
        .OutCnt(1)
        .Attr(ATTR_NAME_INDEX, 0)
        .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "HOST_CPU")
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op1 = OP_CFG("FakeType2Op")
        .InCnt(1)
        .OutCnt(2)
        .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "HOST_CPU")
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op2 = OP_CFG("FakeType2Op")
        .InCnt(1)
        .OutCnt(1)
        .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "HOST_CPU")
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op3 = OP_CFG("FakeType2Op")
        .InCnt(2)
        .OutCnt(1)
        .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "NPU")
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op4 = OP_CFG("FakeType2Op")
        .InCnt(1)
        .OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});
    auto fake_type2_op5 = OP_CFG("FakeType2Op")
        .InCnt(1)
        .OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});
    auto arg0 = OP_CFG(DATA)
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_INDEX, 0)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto net_output = OP_CFG(NETOUTPUT)
        .InCnt(2)
        .OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, {-1});

    CHAIN(NODE("c0", const_0)->NODE("fused_op1", fake_type2_op1)->NODE("fused_op2", fake_type2_op2)
              ->NODE("Node_Output", net_output));
    CHAIN(NODE("arg0", arg0)->NODE("fused_op3", fake_type2_op3)->NODE("Node_Output", net_output));
    CHAIN(NODE("arg0", arg0)->NODE("fused_op4", fake_type2_op4)->NODE("fused_op5", fake_type2_op5)
              ->NODE("Node_Output", net_output));
  };

  auto root_graph = ToComputeGraph(graph1);
  (void) AttrUtils::SetStr(*root_graph, ATTR_NAME_SESSION_GRAPH_ID, "0");
  HeterogeneousPartitioner heterogeneous_partitioner(root_graph);
  EXPECT_EQ(heterogeneous_partitioner.Partition(), GRAPH_SUCCESS);
  EXPECT_EQ(root_graph->GetAllSubgraphs().size(), 2);
  int32_t count = 0;
  for (const auto &node : root_graph->GetAllSubgraphs().at(0)->GetDirectNodePtr()) {
    if (node->GetType() == DATA) {
      count++;
    }
  }
  EXPECT_EQ(count, 1);
}

TEST_F(UtestHeterogeneousPartition, heterogeneous_partition_test11) {
  DEF_GRAPH(subgraph1) {
    auto d0 = OP_CFG(DATA)
        .InCnt(0)
        .OutCnt(1)
        .Attr(ATTR_NAME_PARENT_NODE_INDEX, 0)
        .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "NPU")
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op = OP_CFG("FakeType2Op")
        .InCnt(1)
        .OutCnt(1)
        .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "NPU")
        .TensorDesc(FORMAT_ND, DT_INT32, {16});
    auto net_output = OP_CFG(NETOUTPUT)
        .InCnt(1)
        .OutCnt(1)
        .InputAttr(0, ATTR_NAME_PARENT_NODE_INDEX, 0)
        .TensorDesc(FORMAT_ND, DT_INT32, {-1});
    CHAIN(NODE("d0", d0)->NODE("fused_op1", fake_type2_op)->NODE("Node_Output", net_output));
  };
  DEF_GRAPH(subgraph2) {
    auto const_0 = OP_CFG(CONSTANT)
        .InCnt(0)
        .OutCnt(1)
        .Attr(ATTR_NAME_INDEX, 0)
        .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "NPU")
        .TensorDesc(FORMAT_ND, DT_INT32, {16});
    auto fake_type2_op1 = OP_CFG("FakeType2Op")
        .InCnt(1)
        .OutCnt(1)
        .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "NPU")
        .TensorDesc(FORMAT_ND, DT_INT32, {16});
    auto fake_type2_op2 = OP_CFG("FakeType2Op")
        .InCnt(1)
        .OutCnt(1)
        .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "NPU")
        .TensorDesc(FORMAT_ND, DT_INT32, {16});
    auto fake_type2_op3 = OP_CFG("FakeType2Op")
        .InCnt(1)
        .OutCnt(1)
        .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "NPU")
        .TensorDesc(FORMAT_ND, DT_INT32, {16});
    auto net_output = OP_CFG(NETOUTPUT)
        .InCnt(3)
        .OutCnt(3)
        .InputAttr(0, ATTR_NAME_PARENT_NODE_INDEX, 0)
        .InputAttr(1, ATTR_NAME_PARENT_NODE_INDEX, 1)
        .InputAttr(2, ATTR_NAME_PARENT_NODE_INDEX, 2)
        .TensorDesc(FORMAT_ND, DT_INT32, {-1});
    CHAIN(NODE("c0", const_0)->NODE("fused_op1", fake_type2_op1)->NODE("Node_Output", net_output));
    CHAIN(NODE("c0", const_0)->NODE("fused_op2", fake_type2_op2)->NODE("Node_Output", net_output));
    CHAIN(NODE("c0", const_0)->NODE("fused_op3", fake_type2_op3)->NODE("Node_Output", net_output));
  };
  DEF_GRAPH(root_graph) {
    auto data_0 = OP_CFG(DATA)
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_INDEX, 0)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op1 = OP_CFG(PARTITIONEDCALL)
        .InCnt(1)
        .OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op2 = OP_CFG(PARTITIONEDCALL)
        .InCnt(0)
        .OutCnt(3)
        .Attr(ge::ATTR_NAME_FLOW_ATTR, true)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});
    auto net_output = OP_CFG(NETOUTPUT)
        .InCnt(4)
        .OutCnt(4)
        .TensorDesc(FORMAT_ND, DT_INT32, {-1});
    CHAIN(NODE("pc2", fake_type2_op2)->EDGE(0, 2)->NODE("Node_Output", net_output));
    CHAIN(NODE("pc2", fake_type2_op2)->EDGE(1, 1)->NODE("Node_Output", net_output));
    CHAIN(NODE("pc2", fake_type2_op2)->EDGE(2, 0)->NODE("Node_Output", net_output));
    CHAIN(NODE("root_d0", data_0)->NODE("pc1", fake_type2_op1)->NODE("Node_Output", net_output));
  };
  auto sub_graph1 = ToGeGraph(subgraph1);
  auto compute_sub_graph1 = ge::GraphUtilsEx::GetComputeGraph(sub_graph1);
  auto sub_graph2 = ToGeGraph(subgraph2);
  auto compute_sub_graph2 = ge::GraphUtilsEx::GetComputeGraph(sub_graph2);

  auto compute_root_graph = ToComputeGraph(root_graph);
  const auto partitioned_call_1 = compute_root_graph->FindNode("pc1");
  partitioned_call_1->GetOpDesc()->AddSubgraphName("subgraph1");
  partitioned_call_1->GetOpDesc()->SetSubgraphInstanceName(0, "subgraph1");
  const auto partitioned_call_2 = compute_root_graph->FindNode("pc2");
  partitioned_call_2->GetOpDesc()->AddSubgraphName("subgraph2");
  partitioned_call_2->GetOpDesc()->SetSubgraphInstanceName(0, "subgraph2");
  compute_sub_graph1->SetParentGraph(compute_root_graph);
  compute_sub_graph2->SetParentGraph(compute_root_graph);
  compute_sub_graph1->SetParentNode(partitioned_call_1);
  compute_sub_graph2->SetParentNode(partitioned_call_2);
  compute_root_graph->AddSubgraph("subgraph1", compute_sub_graph1);
  compute_root_graph->AddSubgraph("subgraph2", compute_sub_graph2);
  HeterogeneousPartitioner heterogeneous_partitioner(compute_root_graph);
  EXPECT_EQ(compute_root_graph->TopologicalSorting(), GRAPH_SUCCESS);
  EXPECT_EQ(heterogeneous_partitioner.DoMergeNPUSubgraphs(), GRAPH_SUCCESS);
  const auto &got_root_net_output = compute_root_graph->FindFirstNodeMatchType(NETOUTPUT);
  ASSERT_NE(got_root_net_output, nullptr);
  ASSERT_EQ(got_root_net_output->GetAllInDataAnchorsSize(), 4);
  EXPECT_EQ(AnchorUtils::GetIdx(got_root_net_output->GetAllInDataAnchors().at(0)->GetPeerOutAnchor()), 2);
  EXPECT_EQ(AnchorUtils::GetIdx(got_root_net_output->GetAllInDataAnchors().at(1)->GetPeerOutAnchor()), 1);
  EXPECT_EQ(AnchorUtils::GetIdx(got_root_net_output->GetAllInDataAnchors().at(2)->GetPeerOutAnchor()), 0);
  EXPECT_EQ(AnchorUtils::GetIdx(got_root_net_output->GetAllInDataAnchors().at(3)->GetPeerOutAnchor()), 3);
}

TEST_F(UtestHeterogeneousPartition, heterogeneous_partition_test12) {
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
  HeterogeneousPartitioner heterogeneous_partitioner(root_graph);
  EXPECT_EQ(heterogeneous_partitioner.Partition(), GRAPH_SUCCESS);
  EXPECT_EQ(root_graph->GetAllSubgraphs().size(), 0);
}

//                                                HOST
//                     ┌───────────┐  (0,0)   ┌───────────┐  (0,3)   ┌──────────────────┐
//                     │  _arg_0   │ ───────> │ fused_op4 │ ───────> │                  │
//                     └───────────┘          └───────────┘          │                  │
//                       │                                  (0,2)    │                  │
//┌──────────────────────┼─────────────────────────────────────────> │   Node_Output    │
//│                      ∨                                           │                  │
//│                    ┌───────────┐                        (0,4)    │                  │
//│                    │ fused_op5 │ ──────────────────────────────> │                  │
//│                    └───────────┘                                 └──────────────────┘
//│                                                                      ∧         ∧
//│                                                                      │ (0,0)   │ (0,1)
//│                                                                      │         │
//┌───────────┐  (2,0)   ┌───────────┐  (0,0)   ┌───────────┐            │         │
//│ fused_op3 │ <─────── │    c0     │ ───────> │ fused_op1 │ ───────────┘         │
//└───────────┘          └───────────┘          └───────────┘                      │
//                         │                                                       │
//                         │ (1,0)                                                 │
//                         ∨                                                       │
//                       ┌───────────┐                                             │
//                       │ fused_op2 │ ────────────────────────────────────────────┘
//                       └───────────┘
TEST_F(UtestHeterogeneousPartition, heterogeneous_partition_test13) {
  DEF_GRAPH(graph1) {
    auto data_0 = OP_CFG(DATA)
        .InCnt(1)
        .Attr(ATTR_NAME_INDEX, 0)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});
    auto c0 = OP_CFG(CONSTANT)
        .InCnt(1)
        .Attr(ATTR_NAME_INDEX, 0)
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

    auto fake_type2_op4 = OP_CFG("FakeType2Op")
        .InCnt(1)
        .OutCnt(1)
        .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "HOST_CPU")
        .InputAttr(0, ge::ATTR_NAME_FLOW_ATTR, true)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op5 = OP_CFG("FakeType2Op")
        .InCnt(1)
        .OutCnt(1)
        .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "NPU")
        .InputAttr(0, ge::ATTR_NAME_FLOW_ATTR, true)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto net_output = OP_CFG(NETOUTPUT)
        .InCnt(3)
        .OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, {-1});

    CHAIN(NODE("c0", c0)->NODE("fused_op2", fake_type2_op2)->NODE("Node_Output", net_output));
    CHAIN(NODE("c0", c0)->NODE("fused_op3", fake_type2_op3)->NODE("Node_Output", net_output));
    CHAIN(NODE("c0", c0)->NODE("fused_op1", fake_type2_op1)->NODE("Node_Output", net_output));
    CHAIN(NODE("_arg_0", data_0)->NODE("fused_op4", fake_type2_op4)->NODE("Node_Output", net_output));
    CHAIN(NODE("_arg_0", data_0)->NODE("fused_op5", fake_type2_op5)->NODE("Node_Output", net_output));
  };

  auto root_graph = ToComputeGraph(graph1);
  (void) AttrUtils::SetStr(*root_graph, ATTR_NAME_SESSION_GRAPH_ID, "0");
  HeterogeneousPartitioner heterogeneous_partitioner(root_graph);
  EXPECT_EQ(heterogeneous_partitioner.Partition(), GRAPH_SUCCESS);
  EXPECT_EQ(root_graph->GetAllSubgraphs().size(), 2);
  for (const auto &subgraph : root_graph->GetAllSubgraphs()) {
    const auto &parent_node = subgraph->GetParentNode();
    ASSERT_NE(parent_node, nullptr);
    std::string pne_engine;
    (void)AttrUtils::GetStr(parent_node->GetOpDesc(), ATTR_NAME_PROCESS_NODE_ENGINE_ID, pne_engine);
    if (pne_engine == PNE_ID_NPU) {
      const auto &netoutput = subgraph->FindFirstNodeMatchType(NETOUTPUT);
      std::vector<std::string> peer_node_name{"fused_op2", "fused_op3", "fused_op1", "fused_op5"};
      int32_t i = 0;
      for (const auto &input : netoutput->GetAllInDataAnchors()) {
        const auto &peer_node = input->GetPeerOutAnchor()->GetOwnerNode();
        ASSERT_NE(peer_node, nullptr);
        EXPECT_EQ(peer_node->GetName(), peer_node_name[i]);
        i++;
      }
    }
  }
}


// check engine name invalid
TEST_F(UtestHeterogeneousPartition, heterogeneous_partition_test14) {
  DEF_GRAPH(graph1) {
    auto data_0 = OP_CFG(DATA)
        .InCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op1 = OP_CFG("FakeType2Op")
        .InCnt(1)
        .OutCnt(1)
        .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "")
        .InputAttr(0, ge::ATTR_NAME_FLOW_ATTR, false)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op2 = OP_CFG("FakeType2Op")
        .InCnt(1)
        .OutCnt(1)
        .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "")
        .InputAttr(0, ge::ATTR_NAME_FLOW_ATTR, false)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op3 = OP_CFG("FakeType2Op")
        .InCnt(1)
        .OutCnt(1)
        .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "")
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
  HeterogeneousPartitioner heterogeneous_partitioner(root_graph);
  EXPECT_EQ(heterogeneous_partitioner.Partition(), GRAPH_SUCCESS);
}

// data0(NPU) data1(NPU)  data2(NPU) data3(NPU)  data4(CPU)  data5(CPU)
//      \      /           \          /            \         /
//      conv_node0(NPU)    conv_node1(NPU)     conv_node2(CPU)
//                      \         |         /
//                         root_net_output
TEST_F(UtestHeterogeneousPartition, heterogeneous_partition_multi_npu_subgraph_need_to_be_merged) {
  auto builder_root = ut::GraphBuilder("root_graph");
  auto data0 = MyAddNode(builder_root, "data0", DATA, 1, 1);
  auto data1 = MyAddNode(builder_root, "data1", DATA, 1, 1);
  auto data2 = MyAddNode(builder_root, "data2", DATA, 1, 1);
  auto data3 = MyAddNode(builder_root, "data3", DATA, 1, 1);
  auto data4 = MyAddNode(builder_root, "data4", DATA, 1, 1);
  auto data5 = MyAddNode(builder_root, "data5", DATA, 1, 1);

  auto conv_node0 = MyAddNode(builder_root, "conv0_node", CONV2D, 2, 1);
  auto conv_node1 = MyAddNode(builder_root, "conv1_node", CONV2D, 2, 1);
  auto conv_node2 = MyAddNode(builder_root, "conv2_node", CONV2D, 2, 1);
  auto root_net_output = MyAddNode(builder_root, "root_net_output", NETOUTPUT, 3, 1);

  AttrUtils::SetInt(data0->GetOpDesc(), ATTR_NAME_INDEX, 0);
  AttrUtils::SetInt(data1->GetOpDesc(), ATTR_NAME_INDEX, 1);

  AttrUtils::SetInt(data2->GetOpDesc(), ATTR_NAME_INDEX, 2);
  AttrUtils::SetInt(data3->GetOpDesc(), ATTR_NAME_INDEX, 3);

  AttrUtils::SetInt(data4->GetOpDesc(), ATTR_NAME_INDEX, 4);
  AttrUtils::SetInt(data5->GetOpDesc(), ATTR_NAME_INDEX, 5);

  builder_root.AddDataEdge(data0, 0, conv_node0, 0);
  builder_root.AddDataEdge(data1, 0, conv_node0, 1);

  builder_root.AddDataEdge(data2, 0, conv_node1, 0);
  builder_root.AddDataEdge(data3, 0, conv_node1, 1);

  builder_root.AddDataEdge(data4, 0, conv_node2, 0);
  builder_root.AddDataEdge(data5, 0, conv_node2, 1);

  builder_root.AddDataEdge(conv_node0, 0, root_net_output, 0);
  builder_root.AddDataEdge(conv_node1, 0, root_net_output, 1);
  builder_root.AddDataEdge(conv_node2, 0, root_net_output, 2);

  builder_root.AddControlEdge(data4, data0);
  auto root_graph = builder_root.GetGraph();

  // set the engine
  (void)AttrUtils::SetStr(conv_node0->GetOpDesc(), ATTR_NAME_PROCESS_NODE_ENGINE_ID, PNE_ID_NPU);
  (void)AttrUtils::SetStr(conv_node1->GetOpDesc(), ATTR_NAME_PROCESS_NODE_ENGINE_ID, PNE_ID_NPU);
  (void)AttrUtils::SetStr(data4->GetOpDesc(), ATTR_NAME_PROCESS_NODE_ENGINE_ID, PNE_ID_CPU);
  (void)AttrUtils::SetStr(data5->GetOpDesc(), ATTR_NAME_PROCESS_NODE_ENGINE_ID, PNE_ID_CPU);
  (void)AttrUtils::SetStr(conv_node2->GetOpDesc(), ATTR_NAME_PROCESS_NODE_ENGINE_ID, PNE_ID_CPU);

  (void) AttrUtils::SetStr(*root_graph, ATTR_NAME_SESSION_GRAPH_ID, "0");
  HeterogeneousPartitioner heterogeneous_partitioner(root_graph);
  EXPECT_EQ(heterogeneous_partitioner.Partition(), GRAPH_SUCCESS);
  EXPECT_EQ(root_graph->GetAllSubgraphs().size(), 2);
}

// data0(NPU) data1(NPU)  data2(NPU) data3(NPU)  data4(CPU)  data5(CPU)
//      \      /           \          /            \         /
//      conv_node0(NPU)    conv_node1(NPU)     conv_node2(CPU)
//                   \         |                       |
//                    root_net_output0            root_net_output1
TEST_F(UtestHeterogeneousPartition, heterogeneous_partition_multi_npu_subgraph_with_multi_netoutput_to_be_merged) {
  auto builder_root = ut::GraphBuilder("root_graph");
  auto data0 = MyAddNode(builder_root, "data0", DATA, 1, 1);
  auto data1 = MyAddNode(builder_root, "data1", DATA, 1, 1);
  auto data2 = MyAddNode(builder_root, "data2", DATA, 1, 1);
  auto data3 = MyAddNode(builder_root, "data3", DATA, 1, 1);
  auto data4 = MyAddNode(builder_root, "data4", DATA, 1, 1);
  auto data5 = MyAddNode(builder_root, "data5", DATA, 1, 1);

  auto conv_node0 = MyAddNode(builder_root, "conv0_node", CONV2D, 2, 1);
  auto conv_node1 = MyAddNode(builder_root, "conv1_node", CONV2D, 2, 1);
  auto conv_node2 = MyAddNode(builder_root, "conv2_node", CONV2D, 2, 1);
  auto root_net_output0 = MyAddNode(builder_root, "root_net_output0", NETOUTPUT, 2, 1);
  auto root_net_output1 = MyAddNode(builder_root, "root_net_output1", NETOUTPUT, 1, 1);

  AttrUtils::SetInt(data0->GetOpDesc(), ATTR_NAME_INDEX, 0);
  AttrUtils::SetInt(data1->GetOpDesc(), ATTR_NAME_INDEX, 1);

  AttrUtils::SetInt(data2->GetOpDesc(), ATTR_NAME_INDEX, 2);
  AttrUtils::SetInt(data3->GetOpDesc(), ATTR_NAME_INDEX, 3);

  AttrUtils::SetInt(data4->GetOpDesc(), ATTR_NAME_INDEX, 4);
  AttrUtils::SetInt(data5->GetOpDesc(), ATTR_NAME_INDEX, 5);

  builder_root.AddDataEdge(data0, 0, conv_node0, 0);
  builder_root.AddDataEdge(data1, 0, conv_node0, 1);

  builder_root.AddDataEdge(data2, 0, conv_node1, 0);
  builder_root.AddDataEdge(data3, 0, conv_node1, 1);

  builder_root.AddDataEdge(data4, 0, conv_node2, 0);
  builder_root.AddDataEdge(data5, 0, conv_node2, 1);

  builder_root.AddDataEdge(conv_node0, 0, root_net_output0, 0);
  builder_root.AddDataEdge(conv_node1, 0, root_net_output0, 1);
  builder_root.AddDataEdge(conv_node2, 0, root_net_output1, 0);

  builder_root.AddControlEdge(data4, data0);
  auto root_graph = builder_root.GetGraph();

  // set the engine
  (void)AttrUtils::SetStr(conv_node0->GetOpDesc(), ATTR_NAME_PROCESS_NODE_ENGINE_ID, PNE_ID_NPU);
  (void)AttrUtils::SetStr(conv_node1->GetOpDesc(), ATTR_NAME_PROCESS_NODE_ENGINE_ID, PNE_ID_NPU);
  (void)AttrUtils::SetStr(data4->GetOpDesc(), ATTR_NAME_PROCESS_NODE_ENGINE_ID, PNE_ID_CPU);
  (void)AttrUtils::SetStr(data5->GetOpDesc(), ATTR_NAME_PROCESS_NODE_ENGINE_ID, PNE_ID_CPU);
  (void)AttrUtils::SetStr(conv_node2->GetOpDesc(), ATTR_NAME_PROCESS_NODE_ENGINE_ID, PNE_ID_CPU);

  (void) AttrUtils::SetStr(*root_graph, ATTR_NAME_SESSION_GRAPH_ID, "0");
  HeterogeneousPartitioner heterogeneous_partitioner(root_graph);
  EXPECT_EQ(heterogeneous_partitioner.Partition(), GRAPH_SUCCESS);
  EXPECT_EQ(root_graph->GetAllSubgraphs().size(), 2);
}

//  data0    data1
//      \      /
//  conv_node0
//       |
//  root_net_output
TEST_F(UtestHeterogeneousPartition, get_need_merge_partitionedcalls_input_is_not_partitionedcall) {
  auto builder_root = ut::GraphBuilder("root_graph");
  auto data0 = MyAddNode(builder_root, "data0", DATA, 1, 1);
  auto data1 = MyAddNode(builder_root, "data1", DATA, 1, 1);
  auto conv_node0 = MyAddNode(builder_root, "conv0_node", CONV2D, 2, 1);
  auto root_net_output = MyAddNode(builder_root, "root_net_output", NETOUTPUT, 1, 1);
  AttrUtils::SetInt(data0->GetOpDesc(), ATTR_NAME_INDEX, 0);
  AttrUtils::SetInt(data1->GetOpDesc(), ATTR_NAME_INDEX, 1);
  builder_root.AddDataEdge(data0, 0, conv_node0, 0);
  builder_root.AddDataEdge(data1, 0, conv_node0, 1);
  builder_root.AddDataEdge(conv_node0, 0, root_net_output, 0);
  auto root_graph = builder_root.GetGraph();

  // set the engine
  (void)AttrUtils::SetStr(conv_node0->GetOpDesc(), ATTR_NAME_PROCESS_NODE_ENGINE_ID, PNE_ID_NPU);
  std::set<NodePtr> need_merge_partitioned_calls;
  std::vector<ComputeGraphPtr> need_merge_subgraphs;
  bool is_merge = false;
  (void)AttrUtils::SetStr(*root_graph, ATTR_NAME_SESSION_GRAPH_ID, "0");
  HeterogeneousPartitioner heterogeneous_partitioner(root_graph);
  EXPECT_EQ(heterogeneous_partitioner.GetNeedMergePartitionedCalls(root_net_output, need_merge_partitioned_calls,
                                                                   need_merge_subgraphs, is_merge),
            GRAPH_SUCCESS);
}

//  data0    data1     data2    data3
//      \      /         \         /
//        add0            \       /
//           \  \          \     /
//            \    partitionedcall1
//             \           |
//                root_net_output
TEST_F(UtestHeterogeneousPartition, is_need_merge_false) {
  auto builder_root = ut::GraphBuilder("root_graph");
  auto data0 = MyAddNode(builder_root, "data0", DATA, 1, 1);
  auto data1 = MyAddNode(builder_root, "data1", DATA, 1, 1);
  auto data2 = MyAddNode(builder_root, "data2", DATA, 1, 1);
  auto data3 = MyAddNode(builder_root, "data3", DATA, 1, 1);

  auto add0 = MyAddNode(builder_root, "add0", ADD, 2, 1);
  auto partitionedcall1 = MyAddNode(builder_root, "partitionedcall1", PARTITIONEDCALL, 3, 1);
  auto root_net_output = MyAddNode(builder_root, "root_net_output", NETOUTPUT, 1, 1);

  AttrUtils::SetInt(data0->GetOpDesc(), ATTR_NAME_INDEX, 0);
  AttrUtils::SetInt(data1->GetOpDesc(), ATTR_NAME_INDEX, 1);
  AttrUtils::SetInt(data2->GetOpDesc(), ATTR_NAME_INDEX, 2);
  AttrUtils::SetInt(data3->GetOpDesc(), ATTR_NAME_INDEX, 3);

  builder_root.AddDataEdge(data0, 0, add0, 0);
  builder_root.AddDataEdge(data1, 0, add0, 1);

  builder_root.AddDataEdge(add0, 0, partitionedcall1, 0);
  builder_root.AddDataEdge(data2, 0, partitionedcall1, 1);
  builder_root.AddDataEdge(data3, 0, partitionedcall1, 2);

  builder_root.AddDataEdge(partitionedcall1, 0, root_net_output, 0);
  auto root_graph = builder_root.GetGraph();

  (void)AttrUtils::SetStr(*root_graph, ATTR_NAME_SESSION_GRAPH_ID, "0");
  HeterogeneousPartitioner heterogeneous_partitioner(root_graph);
  EXPECT_EQ(heterogeneous_partitioner.IsNeedMerge(partitionedcall1), false);
}

TEST_F(UtestHeterogeneousPartition, heterogeneous_partition_ctl_edge) {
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
        .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "HOST_CPU")
        .InputAttr(0, ge::ATTR_NAME_FLOW_ATTR, true)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto net_output = OP_CFG(NETOUTPUT)
        .InCnt(1)
        .OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, {-1});

    CHAIN(NODE("_arg_0", data_0)->NODE("fused_op1", fake_type2_op1)->NODE("fused_op2", fake_type2_op2));
    CHAIN(NODE("_arg_0", data_0)->NODE("fused_op3", fake_type2_op3)->NODE("Node_Output", net_output));
    CTRL_CHAIN(NODE("fused_op2", fake_type2_op2)->CTRL_EDGE()->NODE("fused_op3", fake_type2_op3));
  };

  auto root_graph = ToComputeGraph(graph1);
  (void) AttrUtils::SetStr(*root_graph, ATTR_NAME_SESSION_GRAPH_ID, "0");
  HeterogeneousPartitioner heterogeneous_partitioner(root_graph);
  EXPECT_EQ(heterogeneous_partitioner.Partition(), GRAPH_SUCCESS);
  EXPECT_EQ(root_graph->GetAllSubgraphs().size(), 2);
  std::vector<NodePtr> partitioned_call_nodes;
  for (auto &node : root_graph->GetDirectNode()) {
    if (node->GetType() == PARTITIONEDCALL) {
      partitioned_call_nodes.emplace_back(node);
    }
  }
  ASSERT_EQ(partitioned_call_nodes.size(), 2);
  ASSERT_NE(partitioned_call_nodes[0]->GetOutControlAnchor(), nullptr);
  ASSERT_EQ(partitioned_call_nodes[0]->GetOutControlAnchor()->GetPeerInControlAnchors().size(), 1);
}

TEST_F(UtestHeterogeneousPartition, heterogeneous_build_policy_get_name) {
  DEF_GRAPH(graph1) {
    auto data_0 = OP_CFG(DATA)
        .InCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});
    auto net_output = OP_CFG(NETOUTPUT)
        .InCnt(1)
        .OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, {-1});
    CHAIN(NODE("_arg_0", data_0)->NODE("Node_Output", net_output));
  };
  auto root_graph = ToComputeGraph(graph1);
  (void) AttrUtils::SetStr(*root_graph, ATTR_NAME_SESSION_GRAPH_ID, "0");
  auto data_node = root_graph->FindNode("_arg_0");
  ASSERT_NE(data_node, nullptr);
  auto data_cluster = MakeShared<NodesCluster>(data_node, 2);
  ASSERT_NE(data_cluster, nullptr);
  HeterogeneousBuildPolicy policy;
  std::string expect_name = "HeterEngine_NPU_2";
  EXPECT_EQ(policy.GetSubgraphName(data_cluster), expect_name);
}
} // namespace ge
