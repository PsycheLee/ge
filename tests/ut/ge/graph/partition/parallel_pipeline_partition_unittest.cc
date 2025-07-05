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
#include "dflow/compiler/partition/parallel_partition/parallel_pipeline_partitioner.h"
#include "dflow/compiler/partition/parallel_partition/parallel_strategy_parser.h"
#include "local_engine/engine/host_cpu_engine.h"
#include "ge_running_env/fake_ops_kernel_builder.h"
#include "hybrid/common/npu_memory_allocator.h"
#include "graph/normal_graph/compute_graph_impl.h"
#include "ge_graph_dsl/graph_dsl.h"
#include "graph/debug/ge_attr_define.h"
#include "graph/utils/op_desc_utils.h"
#include "graph/operator.h"
#include "exec_runtime/execution_runtime.h"
#include "graph/utils/graph_utils.h"

namespace ge {
namespace {
namespace {
// defined for pipe stages
const char_t *const kPipeStageNum = "pipe_stage_num";
const char_t *const kPipeStages = "pipe_stages";
const char_t *const kStageName = "stage_name";
const char_t *const kStageOrder = "stage_order";
const char_t *const kMappingLogicDevice = "mapping_device";
}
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

class UtestParallelPipelinePartition : public testing::Test {
 protected:
  void SetUp() {
    ExecutionRuntime::handle_ = (void*)0x12345678;
  }

  void TearDown() {
    ExecutionRuntime::handle_ = nullptr;
  }
};

/*
 * etc.
"graph_parallel_strategy": {
  "micro_num":1,
  "pipe_stage_num":10,
  "pipe_stages":[
  {
    "stage_name":"1",
    "stage_order":1,
    "mapping_device":"0:0:0",
  },
  {
    "stage_name":"2",
    "stage_order":1,
    "mapping_device":"0:0:1",
  }
  {
    "stage_name":"3",
    "stage_order":1,
    "mapping_device":"0:0:0",
  }
  {
    "stage_name":"4",
    "stage_order":1,
    "mapping_device":"0:0:1",
  }]
}
 */
std::string MockPipelineStrategy() {
  nlohmann::json output;
  output["micro_num"] = 1;
  output[kPipeStageNum] = 10;
  auto pipe_stage_array = nlohmann::json::array();
  for (int32_t pipe_stage_num = 0; pipe_stage_num < 4; pipe_stage_num++) {
    nlohmann::json pipe_stage;
    pipe_stage[kStageName] = std::to_string(pipe_stage_num + 1);
    pipe_stage[kStageOrder] = 1;
    pipe_stage[kMappingLogicDevice] = "0:0:" + to_string(pipe_stage_num % 2);
    pipe_stage_array.emplace_back(pipe_stage);
  }
  output[kPipeStages] = pipe_stage_array;
  return output.dump();
}

// data->op1->op2->op3->op4->netoutput
TEST_F(UtestParallelPipelinePartition, ParallelPipeline_partition_test1) {
  std::vector<std::string> stage1{"1"};
  std::vector<std::string> stage2{"2"};
  std::vector<std::string> stage3{"3"};
  std::vector<std::string> stage4{"4"};
  DEF_GRAPH(graph1) {
    auto data_0 = OP_CFG(DATA)
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_INDEX, 0)
        .Attr(ATTR_NAME_PIPELINE_STAGE, stage1)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op1 = OP_CFG("FakeType2Op")
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_PIPELINE_STAGE, stage1)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op2 = OP_CFG("FakeType2Op")
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_PIPELINE_STAGE, stage2)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op3 = OP_CFG("FakeType2Op")
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_PIPELINE_STAGE, stage3)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op4 = OP_CFG("FakeType2Op")
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_PIPELINE_STAGE, stage4)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto net_output = OP_CFG(NETOUTPUT)
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_PIPELINE_STAGE, stage4)
        .TensorDesc(FORMAT_ND, DT_INT32, {-1});

    CHAIN(NODE("_arg_0", data_0)->NODE("fused_op1", fake_type2_op1)
              ->NODE("fused_op2", fake_type2_op2)
              ->NODE("fused_op3", fake_type2_op3)
              ->NODE("fused_op4", fake_type2_op4)
              ->NODE("Node_Output", net_output));
  };

  auto root_graph = ToComputeGraph(graph1);
  const auto pipeline_strategy = MockPipelineStrategy();
  (void) AttrUtils::SetStr(*root_graph, ATTR_NAME_SESSION_GRAPH_ID, "0");
  ParallelPipelinePartitioner pipeline_partitioner(root_graph, pipeline_strategy, false);
  EXPECT_EQ(pipeline_partitioner.Partition(), GRAPH_SUCCESS);
  EXPECT_EQ(root_graph->GetAllSubgraphs().size(), 4);
  std::string logic_dev_id;
  EXPECT_EQ(AttrUtils::GetStr(root_graph->GetDirectNode().at(1)->GetOpDesc(), ATTR_NAME_LOGIC_DEV_ID, logic_dev_id),
            true);
  EXPECT_EQ(logic_dev_id, "0:0:0");
  EXPECT_EQ(AttrUtils::GetStr(root_graph->GetDirectNode().at(2)->GetOpDesc(), ATTR_NAME_LOGIC_DEV_ID, logic_dev_id),
            true);
  EXPECT_EQ(logic_dev_id, "0:0:1");
  EXPECT_EQ(AttrUtils::GetStr(root_graph->GetDirectNode().at(3)->GetOpDesc(), ATTR_NAME_LOGIC_DEV_ID, logic_dev_id),
            true);
  EXPECT_EQ(logic_dev_id, "0:0:0");
  EXPECT_EQ(AttrUtils::GetStr(root_graph->GetDirectNode().at(4)->GetOpDesc(), ATTR_NAME_LOGIC_DEV_ID, logic_dev_id),
            true);
  EXPECT_EQ(logic_dev_id, "0:0:1");
}

// data0(1)->op1(1)->op2(2)->netoutput(2)
// data1(1)->|->op3(1)-|
TEST_F(UtestParallelPipelinePartition, ParallelPipeline_partition_test2) {
  std::vector<std::string> stage1{"1"};
  std::vector<std::string> stage2{"2"};
  DEF_GRAPH(graph1) {
    auto data_0 = OP_CFG(DATA)
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_INDEX, 0)
        .Attr(ATTR_NAME_PIPELINE_STAGE, stage1)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto data_1 = OP_CFG(DATA)
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_PIPELINE_STAGE, stage1)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op1 = OP_CFG("FakeType2Op")
        .InCnt(2)
        .OutCnt(1)
        .Attr(ATTR_NAME_PIPELINE_STAGE, stage1)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op2 = OP_CFG("FakeType2Op")
        .InCnt(2)
        .OutCnt(1)
        .Attr(ATTR_NAME_PIPELINE_STAGE, stage2)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op3 = OP_CFG("FakeType2Op")
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_PIPELINE_STAGE, stage1)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto net_output = OP_CFG(NETOUTPUT)
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_PIPELINE_STAGE, stage2)
        .TensorDesc(FORMAT_ND, DT_INT32, {-1});

    CHAIN(NODE("_arg_0", data_0)->NODE("fused_op1", fake_type2_op1)->NODE("fused_op2", fake_type2_op2)
              ->NODE("Node_Output", net_output));
    CHAIN(NODE("_arg_1", data_1)->NODE("fused_op1", fake_type2_op1));
    CHAIN(NODE("_arg_1", data_1)->EDGE(0, 0)->NODE("fused_op3", fake_type2_op3)->NODE("fused_op2", fake_type2_op2));
  };
  auto root_graph = ToComputeGraph(graph1);
  (void) AttrUtils::SetStr(*root_graph, ATTR_NAME_SESSION_GRAPH_ID, "0");
  const auto pipeline_strategy = MockPipelineStrategy();
  ParallelPipelinePartitioner pipeline_partitioner(root_graph, pipeline_strategy, false);
  EXPECT_EQ(pipeline_partitioner.Partition(), SUCCESS);
  EXPECT_EQ(root_graph->GetAllSubgraphs().size(), 3);
  std::string logic_dev_id;
  EXPECT_EQ(AttrUtils::GetStr(root_graph->GetDirectNode().at(2)->GetOpDesc(), ATTR_NAME_LOGIC_DEV_ID, logic_dev_id),
            true);
  EXPECT_EQ(logic_dev_id, "0:0:0");
  EXPECT_EQ(AttrUtils::GetStr(root_graph->GetDirectNode().at(3)->GetOpDesc(), ATTR_NAME_LOGIC_DEV_ID, logic_dev_id),
            true);
  EXPECT_EQ(logic_dev_id, "0:0:0");
  EXPECT_EQ(AttrUtils::GetStr(root_graph->GetDirectNode().at(4)->GetOpDesc(), ATTR_NAME_LOGIC_DEV_ID, logic_dev_id),
            true);
  EXPECT_EQ(logic_dev_id, "0:0:1");
}

// const0(1,2)->op1(1)->op2(1)->netoutput
//      |------>op3(2)----|
// ---------------------------------
// const0(1)->op1(1)->op2(1)->netoutput P1
//          |_P2
// const0(2)->op3(2)->netoutput P2
// P1->P2->netoutput
TEST_F(UtestParallelPipelinePartition, ParallelPipeline_partition_test3) {
  std::vector<std::string> const_stage1{"1", "2"};
  std::vector<std::string> stage1{"1"};
  std::vector<std::string> stage2{"2"};
  DEF_GRAPH(graph1) {
    auto const0 = OP_CFG(CONSTANT)
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_INDEX, 0)
        .Attr(ATTR_NAME_PIPELINE_STAGE, const_stage1)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op1 = OP_CFG("FakeType2Op")
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_PIPELINE_STAGE, stage1)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op2 = OP_CFG("FakeType2Op")
        .InCnt(2)
        .OutCnt(1)
        .Attr(ATTR_NAME_PIPELINE_STAGE, stage1)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op3 = OP_CFG("FakeType2Op")
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_PIPELINE_STAGE, stage2)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto net_output = OP_CFG(NETOUTPUT)
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_PIPELINE_STAGE, stage1) // ignore
        .TensorDesc(FORMAT_ND, DT_INT32, {-1});

    CHAIN(NODE("_arg_0", const0)->NODE("fused_op1", fake_type2_op1)->NODE("fused_op2", fake_type2_op2)
              ->NODE("Node_Output", net_output));
    CHAIN(NODE("_arg_0", const0)->EDGE(0, 0)->NODE("fused_op3", fake_type2_op3)->NODE("fused_op2", fake_type2_op2));
  };
  auto root_graph = ToComputeGraph(graph1);
  (void) AttrUtils::SetStr(*root_graph, ATTR_NAME_SESSION_GRAPH_ID, "0");
  const auto pipeline_strategy = MockPipelineStrategy();
  ParallelPipelinePartitioner pipeline_partitioner(root_graph, pipeline_strategy, false);
  EXPECT_EQ(pipeline_partitioner.Partition(), SUCCESS);
  EXPECT_EQ(root_graph->GetAllSubgraphs().size(), 2);
  // Partitioncall->Partitioncall->netoutput
  EXPECT_EQ(root_graph->GetDirectNode().size(), 3);
  // const->op1->op2->netoutput
  // data---|
  EXPECT_EQ(root_graph->GetAllSubgraphs().at(0)->GetDirectNode().size(), 3);
  // const->op3->netoutput
  EXPECT_EQ(root_graph->GetAllSubgraphs().at(1)->GetDirectNode().size(), 5);
}

/*
 * Const0(1,2)      Const1(1,2)         Const0(1)  Const1(1)      Const0(2)    Const1(2)
      |                 |                 |           |              |              |
      |                 |                 |           |              |              |
      _____      _______                  ____________               ---------------
             |                 ---->           |             +             |
         Add1(1,2)                         Add1(1)                      Add1(2)
           /  \                               /                            \
          /    \                             /                              \
      Conv1(1) Conv2(2)                  Conv1(1)                         Conv2(2)
*/
TEST_F(UtestParallelPipelinePartition, ParallelPipeline_partition_test4) {
  std::vector<std::string> duplite_stage1{"1", "2"};
  std::vector<std::string> stage1{"1"};
  std::vector<std::string> stage2{"2"};
  DEF_GRAPH(graph1) {
    auto const0 = OP_CFG(CONSTANT)
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_INDEX, 0)
        .Attr(ATTR_NAME_PIPELINE_STAGE, duplite_stage1)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});
    auto const1 = OP_CFG(CONSTANT)
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_INDEX, 0)
        .Attr(ATTR_NAME_PIPELINE_STAGE, duplite_stage1)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op1 = OP_CFG("Add")
        .InCnt(2)
        .OutCnt(1)
        .Attr(ATTR_NAME_PIPELINE_STAGE, duplite_stage1)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op2 = OP_CFG("Conv1")
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_PIPELINE_STAGE, stage1)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op3 = OP_CFG("Conv2")
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_PIPELINE_STAGE, stage2)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    CHAIN(NODE("_arg_0", const0)->NODE("add_op1", fake_type2_op1)->NODE("conv_op2", fake_type2_op2));
    CHAIN(NODE("_arg_1", const1)->NODE("add_op1", fake_type2_op1));
    CHAIN(NODE("add_op1", fake_type2_op1)->EDGE(0, 0)->NODE("conv_op3", fake_type2_op3));
  };
  auto root_graph = ToComputeGraph(graph1);
  (void) AttrUtils::SetStr(*root_graph, ATTR_NAME_SESSION_GRAPH_ID, "0");
  const auto pipeline_strategy = MockPipelineStrategy();
  ParallelPipelinePartitioner pipeline_partitioner(root_graph, pipeline_strategy, false);
  EXPECT_EQ(pipeline_partitioner.Partition(), SUCCESS);
  EXPECT_EQ(root_graph->GetAllSubgraphs().size(), 2);
  // const0->add->conv1
  // const1---|
  EXPECT_EQ(root_graph->GetAllSubgraphs().at(0)->GetDirectNode().size(), 4);
  // const0(clone)->add(clone)->conv2
  // const1(clone)---|
  EXPECT_EQ(root_graph->GetAllSubgraphs().at(1)->GetDirectNode().size(), 4);
}

/*
 * Const0(1,2,3)      Const1(1,2,3)         Const0(1)  Const1(1)      Const0(2)    Const1(2)
      |                 |                     |           |              |              |
      |                 |                     |           |              |              |
      _____      _______                      ____________               ---------------
             |                 ---->               |             +             |             + graph(3)
         Add1(1,2,3)                            Add1(1)                      Add1(2)
           /  \     \                            /                              \
          /    \     \                          /                                \
   Conv1(1) Conv2(2) Conv3(3)               Conv1(1)                           Conv2(2)
*/
TEST_F(UtestParallelPipelinePartition, ParallelPipeline_partition_test5) {
  std::vector<std::string> duplite_stage1{"1", "2", "3"};
  std::vector<std::string> stage1{"1"};
  std::vector<std::string> stage2{"2"};
  std::vector<std::string> stage3{"3"};
  DEF_GRAPH(graph1) {
    auto const0 = OP_CFG(CONSTANT)
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_INDEX, 0)
        .Attr(ATTR_NAME_PIPELINE_STAGE, duplite_stage1)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});
    auto const1 = OP_CFG(CONSTANT)
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_INDEX, 0)
        .Attr(ATTR_NAME_PIPELINE_STAGE, duplite_stage1)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op1 = OP_CFG("Add")
        .InCnt(2)
        .OutCnt(1)
        .Attr(ATTR_NAME_PIPELINE_STAGE, duplite_stage1)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op2 = OP_CFG("Conv1")
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_PIPELINE_STAGE, stage1)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op3 = OP_CFG("Conv2")
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_PIPELINE_STAGE, stage2)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op4 = OP_CFG("Conv3")
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_PIPELINE_STAGE, stage3)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    CHAIN(NODE("_arg_0", const0)->NODE("add", fake_type2_op1)->NODE("conv1", fake_type2_op2));
    CHAIN(NODE("_arg_1", const1)->NODE("add", fake_type2_op1));
    CHAIN(NODE("add", fake_type2_op1)->EDGE(0, 0)->NODE("conv2", fake_type2_op3));
    CHAIN(NODE("add", fake_type2_op1)->EDGE(0, 0)->NODE("conv3", fake_type2_op4));
  };
  auto root_graph = ToComputeGraph(graph1);
  (void) AttrUtils::SetStr(*root_graph, ATTR_NAME_SESSION_GRAPH_ID, "0");
  const auto pipeline_strategy = MockPipelineStrategy();
  ParallelPipelinePartitioner pipeline_partitioner(root_graph, pipeline_strategy, false);
  EXPECT_EQ(pipeline_partitioner.Partition(), SUCCESS);
  EXPECT_EQ(root_graph->GetAllSubgraphs().size(), 3);
  // const0->add->conv1
  // const1---|
  EXPECT_EQ(root_graph->GetAllSubgraphs().at(0)->GetDirectNode().size(), 4);
  // const0(clone)->add(clone)->conv2
  // const1(clone)---|
  EXPECT_EQ(root_graph->GetAllSubgraphs().at(1)->GetDirectNode().size(), 4);
  // const0(clone)->add(clone)->conv3
  // const1(clone)---|
  EXPECT_EQ(root_graph->GetAllSubgraphs().at(2)->GetDirectNode().size(), 4);
}

//  |-----ref
// var1--->op1---->netoutput
TEST_F(UtestParallelPipelinePartition, ParallelPipeline_partition_test6) {
  std::vector<std::string> stage1_2{"1", "2"};
  std::vector<std::string> stage1{"1"};
  std::vector<std::string> stage2{"2"};
  DEF_GRAPH(graph1) {
    auto var1 = OP_CFG(VARIABLE)
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_PIPELINE_STAGE, stage1_2)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op1 = OP_CFG("FakeType2Op")
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_PIPELINE_STAGE, stage1)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op2 = OP_CFG("RefVar")
        .InCnt(2)
        .OutCnt(1)
        .Attr(ATTR_NAME_PIPELINE_STAGE, stage2)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto net_output = OP_CFG(NETOUTPUT)
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_PIPELINE_STAGE, stage1)
        .TensorDesc(FORMAT_ND, DT_INT32, {-1});

    CHAIN(NODE("_var", var1)->NODE("fused_op1", fake_type2_op1)->NODE("Node_Output", net_output));
    CHAIN(NODE("_var", var1)->EDGE(0, 0)->NODE("ref_var", fake_type2_op2));
  };
  auto root_graph = ToComputeGraph(graph1);
  const auto var = root_graph->FindFirstNodeMatchType(VARIABLE);
  const map<string, uint32_t> name_index = {{"var", 0}};
  var->GetOpDesc()->UpdateInputName(name_index);
  var->GetOpDesc()->UpdateOutputName(name_index);
  (void) AttrUtils::SetStr(*root_graph, ATTR_NAME_SESSION_GRAPH_ID, "0");
  const auto pipeline_strategy = MockPipelineStrategy();
  ParallelPipelinePartitioner pipeline_partitioner(root_graph, pipeline_strategy, false);
  EXPECT_EQ(pipeline_partitioner.Partition(), PARAM_INVALID);
}

// data(no attr)->op1->op2->op3->op4->netoutput(no attr)
TEST_F(UtestParallelPipelinePartition, ParallelPipeline_partition_test7) {
  std::vector<std::string> stage1{"1"};
  std::vector<std::string> stage2{"2"};
  std::vector<std::string> stage3{"3"};
  std::vector<std::string> stage4{"4"};
  DEF_GRAPH(graph1) {
    auto data_0 = OP_CFG(DATA)
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_INDEX, 0)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op1 = OP_CFG("FakeType2Op")
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_PIPELINE_STAGE, stage1)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op2 = OP_CFG("FakeType2Op")
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_PIPELINE_STAGE, stage2)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op3 = OP_CFG("FakeType2Op")
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_PIPELINE_STAGE, stage3)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op4 = OP_CFG("FakeType2Op")
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_PIPELINE_STAGE, stage4)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto net_output = OP_CFG(NETOUTPUT)
        .InCnt(1)
        .OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, {-1});

    CHAIN(NODE("_arg_0", data_0)->NODE("fused_op1", fake_type2_op1)
              ->NODE("fused_op2", fake_type2_op2)
              ->NODE("fused_op3", fake_type2_op3)
              ->NODE("fused_op4", fake_type2_op4)
              ->NODE("Node_Output", net_output));
  };

  auto root_graph = ToComputeGraph(graph1);
  const auto pipeline_strategy = MockPipelineStrategy();
  (void) AttrUtils::SetStr(*root_graph, ATTR_NAME_SESSION_GRAPH_ID, "0");
  ParallelPipelinePartitioner pipeline_partitioner(root_graph, pipeline_strategy, false);
  EXPECT_EQ(pipeline_partitioner.Partition(), SUCCESS);
  EXPECT_EQ(root_graph->GetAllSubgraphs().size(), 4);
  std::string logic_dev_id;
  EXPECT_EQ(AttrUtils::GetStr(root_graph->GetDirectNode().at(1)->GetOpDesc(), ATTR_NAME_LOGIC_DEV_ID, logic_dev_id),
            true);
  EXPECT_EQ(logic_dev_id, "0:0:0");
  EXPECT_EQ(AttrUtils::GetStr(root_graph->GetDirectNode().at(2)->GetOpDesc(), ATTR_NAME_LOGIC_DEV_ID, logic_dev_id),
            true);
  EXPECT_EQ(logic_dev_id, "0:0:1");
  EXPECT_EQ(AttrUtils::GetStr(root_graph->GetDirectNode().at(3)->GetOpDesc(), ATTR_NAME_LOGIC_DEV_ID, logic_dev_id),
            true);
  EXPECT_EQ(logic_dev_id, "0:0:0");
  EXPECT_EQ(AttrUtils::GetStr(root_graph->GetDirectNode().at(4)->GetOpDesc(), ATTR_NAME_LOGIC_DEV_ID, logic_dev_id),
            true);
  EXPECT_EQ(logic_dev_id, "0:0:1");
}

// var->op1(no attr)->op2->op3->op4->netoutput(no attr)
TEST_F(UtestParallelPipelinePartition, ParallelPipeline_partition_test8) {
  std::vector<std::string> stage1{"1"};
  std::vector<std::string> stage2{"2"};
  std::vector<std::string> stage3{"3"};
  std::vector<std::string> stage4{"4"};
  DEF_GRAPH(graph1) {
    auto data_0 = OP_CFG(DATA)
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_INDEX, 0)
        .Attr(ATTR_NAME_PIPELINE_STAGE, stage1)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op1 = OP_CFG("FakeType2Op")
        .InCnt(1)
        .OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op2 = OP_CFG("FakeType2Op")
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_PIPELINE_STAGE, stage2)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op3 = OP_CFG("FakeType2Op")
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_PIPELINE_STAGE, stage3)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op4 = OP_CFG("FakeType2Op")
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_PIPELINE_STAGE, stage4)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto net_output = OP_CFG(NETOUTPUT)
        .InCnt(1)
        .OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, {-1});

    CHAIN(NODE("_arg_0", data_0)->NODE("fused_op1", fake_type2_op1)
              ->NODE("fused_op2", fake_type2_op2)
              ->NODE("fused_op3", fake_type2_op3)
              ->NODE("fused_op4", fake_type2_op4)
              ->NODE("Node_Output", net_output));
  };

  auto root_graph = ToComputeGraph(graph1);
  const auto pipeline_strategy = MockPipelineStrategy();
  (void) AttrUtils::SetStr(*root_graph, ATTR_NAME_SESSION_GRAPH_ID, "0");
  ParallelPipelinePartitioner pipeline_partitioner(root_graph, pipeline_strategy, false);
  EXPECT_EQ(pipeline_partitioner.Partition(), SUCCESS);
  EXPECT_EQ(root_graph->GetAllSubgraphs().size(), 4);
  std::string logic_dev_id;
  EXPECT_EQ(AttrUtils::GetStr(root_graph->GetDirectNode().at(1)->GetOpDesc(), ATTR_NAME_LOGIC_DEV_ID, logic_dev_id),
            true);
  EXPECT_EQ(logic_dev_id, "0:0:0");
  EXPECT_EQ(AttrUtils::GetStr(root_graph->GetDirectNode().at(2)->GetOpDesc(), ATTR_NAME_LOGIC_DEV_ID, logic_dev_id),
            true);
  EXPECT_EQ(logic_dev_id, "0:0:1");
  EXPECT_EQ(AttrUtils::GetStr(root_graph->GetDirectNode().at(3)->GetOpDesc(), ATTR_NAME_LOGIC_DEV_ID, logic_dev_id),
            true);
  EXPECT_EQ(logic_dev_id, "0:0:0");
  EXPECT_EQ(AttrUtils::GetStr(root_graph->GetDirectNode().at(4)->GetOpDesc(), ATTR_NAME_LOGIC_DEV_ID, logic_dev_id),
            true);
  EXPECT_EQ(logic_dev_id, "0:0:1");
}

// dt_resource->op1->op2->op3->op4->netoutput
// check dt_resource alid
TEST_F(UtestParallelPipelinePartition, ParallelPipeline_partition_test9) {
  std::vector<std::string> stage1{"1"};
  std::vector<std::string> stage2{"2"};
  std::vector<std::string> stage3{"3"};
  std::vector<std::string> stage4{"4"};
  DEF_GRAPH(graph1) {
    auto data_0 = OP_CFG(DATA)
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_INDEX, 0)
        .Attr(ATTR_NAME_PIPELINE_STAGE, stage1)
        .TensorDesc(FORMAT_ND, DT_RESOURCE, {16});

    auto fake_type2_op1 = OP_CFG("FakeType2Op")
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_PIPELINE_STAGE, stage1)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op2 = OP_CFG("FakeType2Op")
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_PIPELINE_STAGE, stage2)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op3 = OP_CFG("FakeType2Op")
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_PIPELINE_STAGE, stage3)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op4 = OP_CFG("FakeType2Op")
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_PIPELINE_STAGE, stage4)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto net_output = OP_CFG(NETOUTPUT)
        .InCnt(1)
        .OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, {-1});

    CHAIN(NODE("_arg_0", data_0)->NODE("fused_op1", fake_type2_op1)
              ->NODE("fused_op2", fake_type2_op2)
              ->NODE("fused_op3", fake_type2_op3)
              ->NODE("fused_op4", fake_type2_op4)
              ->NODE("Node_Output", net_output));
  };

  auto root_graph = ToComputeGraph(graph1);
  const auto pipeline_strategy = MockPipelineStrategy();
  (void) AttrUtils::SetStr(*root_graph, ATTR_NAME_SESSION_GRAPH_ID, "0");
  ParallelPipelinePartitioner pipeline_partitioner(root_graph, pipeline_strategy, false);
  EXPECT_EQ(pipeline_partitioner.Partition(), SUCCESS);
  EXPECT_EQ(root_graph->GetAllSubgraphs().size(), 4);
  std::string logic_dev_id;
  EXPECT_EQ(AttrUtils::GetStr(root_graph->GetDirectNode().at(1)->GetOpDesc(), ATTR_NAME_LOGIC_DEV_ID, logic_dev_id),
            true);
  EXPECT_EQ(logic_dev_id, "0:0:0");
  EXPECT_EQ(AttrUtils::GetStr(root_graph->GetDirectNode().at(2)->GetOpDesc(), ATTR_NAME_LOGIC_DEV_ID, logic_dev_id),
            true);
  EXPECT_EQ(logic_dev_id, "0:0:1");
  EXPECT_EQ(AttrUtils::GetStr(root_graph->GetDirectNode().at(3)->GetOpDesc(), ATTR_NAME_LOGIC_DEV_ID, logic_dev_id),
            true);
  EXPECT_EQ(logic_dev_id, "0:0:0");
  EXPECT_EQ(AttrUtils::GetStr(root_graph->GetDirectNode().at(4)->GetOpDesc(), ATTR_NAME_LOGIC_DEV_ID, logic_dev_id),
            true);
  EXPECT_EQ(logic_dev_id, "0:0:1");
}

// dt_resource->op1->op2->op3->netoutput
//            |-op4-----------|
// check dt_resource invalid
TEST_F(UtestParallelPipelinePartition, ParallelPipeline_partition_test10) {
  std::vector<std::string> stage1_4{"1", "4"};
  std::vector<std::string> stage1{"1"};
  std::vector<std::string> stage2{"2"};
  std::vector<std::string> stage3{"3"};
  std::vector<std::string> stage4{"4"};
  DEF_GRAPH(graph1) {
    auto dt_resource = OP_CFG("FakeType2Op")
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_INDEX, 0)
        .Attr(ATTR_NAME_PIPELINE_STAGE, stage1_4)
        .TensorDesc(FORMAT_ND, DT_RESOURCE, {16});

    auto fake_type2_op1 = OP_CFG("FakeType2Op")
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_PIPELINE_STAGE, stage1)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op2 = OP_CFG("FakeType2Op")
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_PIPELINE_STAGE, stage2)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op3 = OP_CFG("FakeType2Op")
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_PIPELINE_STAGE, stage3)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op4 = OP_CFG("FakeType2Op")
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_PIPELINE_STAGE, stage4)
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto net_output = OP_CFG(NETOUTPUT)
        .InCnt(1)
        .OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, {-1});

    CHAIN(NODE("_arg_0", dt_resource)->NODE("fused_op1", fake_type2_op1)
              ->NODE("fused_op2", fake_type2_op2)
              ->NODE("fused_op3", fake_type2_op3)
              ->NODE("fused_op4", fake_type2_op4)
              ->NODE("Node_Output", net_output));
  };

  auto root_graph = ToComputeGraph(graph1);
  const auto pipeline_strategy = MockPipelineStrategy();
  (void) AttrUtils::SetStr(*root_graph, ATTR_NAME_SESSION_GRAPH_ID, "0");
  ParallelPipelinePartitioner pipeline_partitioner(root_graph, pipeline_strategy, false);
  EXPECT_EQ(pipeline_partitioner.Partition(), PARAM_INVALID);
}
} // namespace ge
