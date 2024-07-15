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
#include "graph/preprocess/root_graph_builder.h"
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
#include "init/gelib.h"
#include "framework/omg/ge_init.h"
namespace ge {
class UtestRootGraphBuilder : public testing::Test {
 protected:
  void SetUp() {
    std::map<std::string, std::string> options;
    GEInit::Initialize(options);
  }

  void TearDown() {
    GEInit::Finalize();
  }
};

namespace {
// 2 inputs 3 outputs
const ::EG_NS::Graph CreateSubGraph0(std::string graph_name) {
  // need open log for cover debug lines
  DEF_GRAPH(graph) {
    auto data_0 = OP_CFG(DATA)
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_INDEX, 0)
        .Attr(ge::ATTR_NAME_FLOW_ATTR, true)
        .Attr(ge::ATTR_NAME_FLOW_ATTR_DEPTH, 16)
        .Attr(ge::ATTR_NAME_FLOW_ATTR_ENQUEUE_POLICY, "FIFO")
        .TensorDesc(FORMAT_ND, DT_INT32, {16});
    auto data_1 = OP_CFG(DATA)
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_INDEX, 0)
        .Attr(ge::ATTR_NAME_FLOW_ATTR, true)
        .Attr(ge::ATTR_NAME_FLOW_ATTR_DEPTH, 16)
        .Attr(ge::ATTR_NAME_FLOW_ATTR_ENQUEUE_POLICY, "FIFO")
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op1 = OP_CFG("FakeType2Op")
        .InCnt(2)
        .OutCnt(3)
        .Attr(ge::ATTR_NAME_FLOW_ATTR, true)
        .Attr(ge::ATTR_NAME_FLOW_ATTR_DEPTH, 12)
        .Attr(ge::ATTR_NAME_FLOW_ATTR_ENQUEUE_POLICY, "FIFO")
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto net_output0 = OP_CFG(NETOUTPUT)
        .InCnt(1)
        .OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, {-1});
    auto net_output1 = OP_CFG(NETOUTPUT)
        .InCnt(1)
        .OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, {-1});
    auto net_output2 = OP_CFG(NETOUTPUT)
        .InCnt(1)
        .OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, {-1});
    CHAIN(NODE("_arg_0", data_0)->NODE("fused_op1", fake_type2_op1)->EDGE(0, 0)->NODE("Node_Output0", net_output0));
    CHAIN(NODE("_arg_1", data_1)->EDGE(0, 1)->NODE("fused_op1", fake_type2_op1));
    CHAIN(NODE("fused_op1", fake_type2_op1)->EDGE(1, 0)->NODE("Node_Output1", net_output1));
    CHAIN(NODE("fused_op1", fake_type2_op1)->EDGE(2, 0)->NODE("Node_Output2", net_output2));
  };
  graph.name_= graph_name;
  return graph;
}

// 2 input 1 output
const ::EG_NS::Graph CreateSubGraph1(std::string graph_name) {
  // need open log for cover debug lines
  DEF_GRAPH(graph) {
    auto data_0 = OP_CFG(DATA)
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_INDEX, 0)
        .Attr(ge::ATTR_NAME_FLOW_ATTR, true)
        .Attr(ge::ATTR_NAME_FLOW_ATTR_DEPTH, 16)
        .Attr(ge::ATTR_NAME_FLOW_ATTR_ENQUEUE_POLICY, "FIFO")
        .TensorDesc(FORMAT_ND, DT_INT32, {16});
    auto data_1 = OP_CFG(DATA)
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_INDEX, 0)
        .Attr(ge::ATTR_NAME_FLOW_ATTR, true)
        .Attr(ge::ATTR_NAME_FLOW_ATTR_DEPTH, 16)
        .Attr(ge::ATTR_NAME_FLOW_ATTR_ENQUEUE_POLICY, "FIFO")
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op1 = OP_CFG("FakeType2Op")
        .InCnt(2)
        .OutCnt(1)
        .Attr(ge::ATTR_NAME_FLOW_ATTR, true)
        .Attr(ge::ATTR_NAME_FLOW_ATTR_DEPTH, 12)
        .Attr(ge::ATTR_NAME_FLOW_ATTR_ENQUEUE_POLICY, "FIFO")
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto net_output = OP_CFG(NETOUTPUT)
        .InCnt(1)
        .OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, {-1});

    CHAIN(NODE("_arg_0", data_0)->NODE("fused_op1", fake_type2_op1)->NODE("Node_Output", net_output));
    CHAIN(NODE("_arg_1", data_1)->EDGE(0, 1)->NODE("fused_op1", fake_type2_op1));
  };
  graph.name_= graph_name;
  return graph;
}

// 2 inputs 2 outputs
const ::EG_NS::Graph CreateSubGraph2(std::string graph_name) {
  // need open log for cover debug lines
  DEF_GRAPH(graph) {
    auto data_0 = OP_CFG(DATA)
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_INDEX, 0)
        .Attr(ge::ATTR_NAME_FLOW_ATTR, true)
        .Attr(ge::ATTR_NAME_FLOW_ATTR_DEPTH, 16)
        .Attr(ge::ATTR_NAME_FLOW_ATTR_ENQUEUE_POLICY, "FIFO")
        .TensorDesc(FORMAT_ND, DT_INT32, {16});
    auto data_1 = OP_CFG(DATA)
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_INDEX, 0)
        .Attr(ge::ATTR_NAME_FLOW_ATTR, true)
        .Attr(ge::ATTR_NAME_FLOW_ATTR_DEPTH, 16)
        .Attr(ge::ATTR_NAME_FLOW_ATTR_ENQUEUE_POLICY, "FIFO")
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto fake_type2_op1 = OP_CFG("FakeType2Op")
        .InCnt(2)
        .OutCnt(2)
        .Attr(ge::ATTR_NAME_FLOW_ATTR, true)
        .Attr(ge::ATTR_NAME_FLOW_ATTR_DEPTH, 12)
        .Attr(ge::ATTR_NAME_FLOW_ATTR_ENQUEUE_POLICY, "FIFO")
        .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto net_output0 = OP_CFG(NETOUTPUT)
        .InCnt(1)
        .OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, {-1});
    auto net_output1 = OP_CFG(NETOUTPUT)
        .InCnt(1)
        .OutCnt(1)
        .TensorDesc(FORMAT_ND, DT_INT32, {-1});
    CHAIN(NODE("_arg_0", data_0)->NODE("fused_op1", fake_type2_op1)->EDGE(0, 0)->NODE("Node_Output0", net_output0));
    CHAIN(NODE("_arg_1", data_1)->EDGE(0, 1)->NODE("fused_op1", fake_type2_op1));
    CHAIN(NODE("fused_op1", fake_type2_op1)->EDGE(1, 0)->NODE("Node_Output1", net_output1));
  };
  graph.name_ = graph_name;
  return graph;
}

void PrepareModelRelation() {
  map<std::string, std::string> graph_options = ge::GetThreadLocalContext().GetAllGraphOptions();
  GE_MAKE_GUARD(recover_graph_cfg, [&graph_options](){
    GetThreadLocalContext().SetGraphOption(graph_options);
  });
  const std::string model_relation_path = "./fake_relation.json";
  auto graph_options_new = graph_options;
  graph_options_new[MODEL_RELATION_CONFIG] = model_relation_path;
  ge::GetThreadLocalContext().SetGraphOption(graph_options_new);
  const std::string model_relation_real_path = RealPath(model_relation_path.c_str());
  std::shared_ptr<OfflineModelRelation> offline_model_relation = std::make_shared<OfflineModelRelation>();
  OfflineModelConfigParser::Instance().relation_path_to_relation_[model_relation_real_path] = offline_model_relation;
  offline_model_relation->with_model_relation_ = true;
  auto &submodel_info0 = offline_model_relation->submodel_name_to_info_["Submodel0"];
  submodel_info0.submodel_instance_id= 0;
  submodel_info0.submodel_name = "Submodel0";
  submodel_info0.submodel_path = "./Submodel0";
  submodel_info0.deploy_logic_device_ids = {0,0,0};
  OfflineModelRelation::EdgeInfo edge_info0;
  edge_info0.related_model_instance_id = -1;
  edge_info0.related_indices = 1;
  submodel_info0.flow_input_mapping[0] = edge_info0;
  OfflineModelRelation::EdgeInfo edge_info1;
  edge_info1.related_model_instance_id = -1;
  edge_info1.related_indices = 2;
  submodel_info0.flow_input_mapping[1] = edge_info1;
  OfflineModelRelation::EdgeInfo edge_info2;
  edge_info2.related_model_instance_id = 1;
  edge_info2.related_indices = 1;
  submodel_info0.flow_output_mapping[0] = {edge_info2};
  OfflineModelRelation::EdgeInfo edge_info3;
  edge_info3.related_model_instance_id = 2;
  edge_info3.related_indices = 0;
  submodel_info0.flow_output_mapping[1] = {edge_info3};
  OfflineModelRelation::EdgeInfo edge_info4;
  edge_info4.related_model_instance_id = 2;
  edge_info4.related_indices = 1;
  submodel_info0.flow_output_mapping[2] = {edge_info4};
  offline_model_relation->submode_id_to_name_[0] = "Submodel0";
  auto &submodel_info1 = offline_model_relation->submodel_name_to_info_["Submodel1"];
  submodel_info1.submodel_instance_id= 1;
  submodel_info1.submodel_name = "Submodel1";
  submodel_info1.submodel_path = "./Submodel1";
  submodel_info1.deploy_logic_device_ids = {0,0,1};
  OfflineModelRelation::EdgeInfo edge_info5;
  edge_info5.related_model_instance_id = -1;
  edge_info5.related_indices = 0;
  submodel_info1.flow_input_mapping[0] = edge_info5;
  OfflineModelRelation::EdgeInfo edge_info6;
  edge_info6.related_model_instance_id = 0;
  edge_info6.related_indices = 0;
  submodel_info1.flow_input_mapping[1] = edge_info6;
  OfflineModelRelation::EdgeInfo edge_info7;
  edge_info7.related_model_instance_id = -1;
  edge_info7.related_indices = 0;
  submodel_info1.flow_output_mapping[0] = {edge_info7};
  offline_model_relation->submode_id_to_name_[1] = "Submodel1";
  auto &submodel_info2 = offline_model_relation->submodel_name_to_info_["Submodel2"];
  submodel_info2.submodel_instance_id= 2;
  submodel_info2.submodel_name = "Submodel2";
  submodel_info2.submodel_path = "./Submodel2";
  submodel_info2.deploy_logic_device_ids = {0,1,1};
  OfflineModelRelation::EdgeInfo edge_info8;
  edge_info8.related_model_instance_id = 0;
  edge_info8.related_indices = 1;
  submodel_info2.flow_input_mapping[0] = edge_info8;
  OfflineModelRelation::EdgeInfo edge_info9;
  edge_info9.related_model_instance_id = 0;
  edge_info9.related_indices = 2;
  submodel_info2.flow_input_mapping[1] = edge_info9;
  OfflineModelRelation::EdgeInfo edge_info10;
  edge_info10.related_model_instance_id = -1;
  edge_info10.related_indices = 2;
  submodel_info2.flow_output_mapping[0] = {edge_info10};
  OfflineModelRelation::EdgeInfo edge_info11;
  edge_info11.related_model_instance_id = -1;
  edge_info11.related_indices = 1;
  submodel_info2.flow_output_mapping[1] = {edge_info11};
  offline_model_relation->submode_id_to_name_[2] = "Submodel2";
}

void ClearRelationReousrce() {
  OfflineModelConfigParser::Instance().Reset();
}
}

TEST_F(UtestRootGraphBuilder, RootGraphBuilderDataParallelSucc) {
  std::vector<ComputeGraphPtr> graphs;
  graphs.emplace_back(ToComputeGraph(CreateSubGraph0("Submodel0")));
  graphs.emplace_back(ToComputeGraph(CreateSubGraph0("Submodel1")));
  graphs.emplace_back(ToComputeGraph(CreateSubGraph0("Submodel2")));
  map<std::string, std::string> graph_options = ge::GetThreadLocalContext().GetAllGraphOptions();
  GE_MAKE_GUARD(recover_graph_cfg, [&graph_options](){
    GetThreadLocalContext().SetGraphOption(graph_options);
  });
  const std::string model_relation_path = "./fake_relation.json";
  auto graph_options_new = graph_options;
  graph_options_new[MODEL_RELATION_CONFIG] = RealPath(model_relation_path.c_str());
  ge::GetThreadLocalContext().SetGraphOption(graph_options_new);
  const std::string model_relation_real_path = RealPath(model_relation_path.c_str());
  std::shared_ptr<OfflineModelRelation> offline_model_relation = std::make_shared<OfflineModelRelation>();
  OfflineModelConfigParser::Instance().relation_path_to_relation_[model_relation_real_path] = offline_model_relation;
  offline_model_relation->with_model_relation_ = false;
  auto &sumodel_info0 = offline_model_relation->submodel_name_to_info_["Submodel0"];
  sumodel_info0.deploy_logic_device_ids = {0,0,0};
  auto &sumodel_info1 = offline_model_relation->submodel_name_to_info_["Submodel1"];
  sumodel_info1.deploy_logic_device_ids = {0,0,1};
  auto &sumodel_info2 = offline_model_relation->submodel_name_to_info_["Submodel2"];
  sumodel_info2.deploy_logic_device_ids = {0,0,2};
  RootGraphBuilder graph_builder(graphs);
  EXPECT_EQ(graph_builder.BuildRootGraph({}), GRAPH_SUCCESS);
}

TEST_F(UtestRootGraphBuilder, RootGraphBuilderSucc) {
  std::vector<ComputeGraphPtr> graphs;
  graphs.emplace_back(ToComputeGraph(CreateSubGraph0("Submodel0")));
  graphs.emplace_back(ToComputeGraph(CreateSubGraph1("Submodel1")));
  graphs.emplace_back(ToComputeGraph(CreateSubGraph2("Submodel2")));

  PrepareModelRelation();
  RootGraphBuilder graph_builder(graphs);
  EXPECT_EQ(graph_builder.BuildRootGraph({}), SUCCESS);
  ClearRelationReousrce();
}

TEST_F(UtestRootGraphBuilder, RootGraphBuilderFailEmptySrcName) {
  std::vector<ComputeGraphPtr> graphs;
  graphs.emplace_back(ToComputeGraph(CreateSubGraph0("Submodel0")));
  graphs.emplace_back(ToComputeGraph(CreateSubGraph1("Submodel1")));
  graphs.emplace_back(ToComputeGraph(CreateSubGraph2("Submodel2")));
  RootGraphBuilder graph_builder(graphs);
  EXPECT_NE(graph_builder.BuildRootGraph({}), SUCCESS);
}

} // namespace ge
