/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include <gtest/gtest.h>
#include <gmock/gmock.h>
#include <fstream>
#include "external/ge/ge_api.h"
#include "external/flow_graph/data_flow.h"
#include "graph/utils/graph_utils.h"
#include "graph/utils/graph_utils_ex.h"
#include "ge_graph_dsl/graph_dsl.h"
#include "depends/mmpa/src/mmpa_stub.h"
#include "ge_running_env/ge_running_env_faker.h"
#include "proto/dflow.pb.h"
#include "graph/flow_graph/data_flow_attr_define.h"
#include "nlohmann/json.hpp"
#include "base/pne/manager/process_node_engine_manager.h"
#include "pne/udf/udf_process_node_engine.h"
#include "pne/model/flow_model_cache.h"
#include "pne/data_flow_graph/function_compile.h"
#include "depends/runtime/src/runtime_stub.h"
#include "graph/ge_global_options.h"
#include "framework/common/ge_types.h"
#include "graph/preprocess/hccl_offline_option_builder.h"
#include "framework/pne/data_flow_graph/data_flow_operators.h"
#include "init_ge.h"
#include "macro_utils/dt_public_scope.h"
#include "exec_runtime/execution_runtime.h"
#include "macro_utils/dt_public_unscope.h"
#include "common/env_path.h"

using namespace testing;
using namespace std;
using namespace ge; 
namespace ge {
namespace {
Graph BuildSubGraph(const std::string &name) {
  DEF_GRAPH(tmp_graph_def) {
    auto data0 = OP_CFG("Data").InCnt(1).OutCnt(1).Attr(ATTR_NAME_INDEX, 0).TensorDesc(FORMAT_ND, DT_INT32, {1, 2, 3});
    auto data1 = OP_CFG("Data").InCnt(1).OutCnt(1).Attr(ATTR_NAME_INDEX, 1).TensorDesc(FORMAT_ND, DT_INT32, {1, 2, 3});
    auto add = OP_CFG("Add").InCnt(2).OutCnt(1).TensorDesc(FORMAT_ND, DT_INT32, {1, 2, 3}).Build("add");
    CHAIN(NODE("data0", data0)->EDGE(0, 0)->NODE(add));
    CHAIN(NODE("data1", data1)->EDGE(0, 1)->NODE(add));
    ADD_OUTPUT(add, 0);
  };
  auto compute_graph = ToComputeGraph(tmp_graph_def);
  compute_graph->SetName(name);
  return GraphUtilsEx::CreateGraphFromComputeGraph(compute_graph);
}

Graph BuildDataFlowGraphInvokeKeyRepeat(const std::string &name) {
  auto data0 = dflow::FlowData("Data0", 0);
  auto data1 = dflow::FlowData("Data1", 1);
  auto node0 = dflow::FlowNode("node0", 2, 2).SetInput(0,data0).SetInput(1, data1);
  auto node1 = dflow::FlowNode("node1", 2, 2).SetInput(0,data0).SetInput(1, data1);

  auto invoked_graph_pp0 = dflow::GraphPp("invoked_graph_pp0", []() {
                             return BuildSubGraph("invoked_graph_pp0");
                           }).SetCompileConfig("./pp1_config.json");
  // function pp
  auto pp0 = dflow::FunctionPp("func_pp0")
                 .SetCompileConfig("./pp0_config.json")
                 .AddInvokedClosure("invoke_graph", invoked_graph_pp0);
  node0.AddPp(pp0);

  auto invoked_graph_pp1 = dflow::GraphPp("invoked_graph_pp1", []() {
                             return BuildSubGraph("invoked_graph_pp1");
                           }).SetCompileConfig("./pp1_config.json");
  auto pp1 = dflow::FunctionPp("func_pp1")
                 .SetCompileConfig("./pp2_config.json")
                 .AddInvokedClosure("invoke_graph", invoked_graph_pp1);
  node1.AddPp(pp1);
  std::vector<dflow::FlowOperator> inputsOperator{data0, data1};
  std::vector<dflow::FlowOperator> outputsOperator{node0, node1};

  dflow::FlowGraph flow_graph(name.c_str());
  flow_graph.SetInputs(inputsOperator).SetOutputs(outputsOperator);
  return flow_graph.ToGeGraph();
}

Graph BuildDataFlowGraphWithHostUdfCallNn(const std::string &name) {
  auto data0 = dflow::FlowData("Data0", 0);
  auto data1 = dflow::FlowData("Data1", 1);
  auto node0 = dflow::FlowNode("node0", 2, 2).SetInput(0,data0).SetInput(1, data1);
  auto node1 = dflow::FlowNode("node1", 2, 2).SetInput(0,data0).SetInput(1, data1);
  auto node2 = dflow::FlowNode("node2", 2, 2).SetInput(0,node0, 0).SetInput(1, node1, 0);

  auto invoked_graph_pp0 = dflow::GraphPp("invoked_graph_pp0", []() {
                             return BuildSubGraph("invoked_graph_pp0");
                           }).SetCompileConfig("./pp1_config.json");
  // function pp
  auto host_udf_pp = dflow::FunctionPp("host_udf_pp")
                         .SetCompileConfig("./host_udf_config.json")
                         .AddInvokedClosure("invoke_graph", invoked_graph_pp0);
  node0.AddPp(host_udf_pp);
  node0.SetBalanceScatter();

  auto pp0 = dflow::FunctionPp("func_pp0").SetCompileConfig("./pp0_config.json");
  node1.AddPp(pp0);
  node1.SetBalanceGather();

  auto host_udf_pp2 = dflow::FunctionPp("host_udf_pp2").SetCompileConfig("./host_udf_config.json");
  node2.AddPp(host_udf_pp2);

  std::vector<dflow::FlowOperator> inputsOperator{data0, data1};
  std::vector<dflow::FlowOperator> outputsOperator{node2};

  dflow::FlowGraph flow_graph(name.c_str());
  flow_graph.SetInputs(inputsOperator).SetOutputs(outputsOperator);
  flow_graph.SetInputsAlignAttrs(100, 30 * 1000);
  return flow_graph.ToGeGraph();
}

Graph BuildDataFlowGraphWithHostUdf(const std::string &name) {
  auto data0 = dflow::FlowData("Data0", 0);
  auto data1 = dflow::FlowData("Data1", 1);
  auto node0 = dflow::FlowNode("node0", 2, 2).SetInput(0,data0).SetInput(1, data1);
  auto node1 = dflow::FlowNode("node1", 2, 2).SetInput(0,data0).SetInput(1, data1);

  // function pp
  auto host_udf_pp = dflow::FunctionPp("host_udf_pp").SetCompileConfig("./host_udf_config.json");
  node0.AddPp(host_udf_pp);

  auto pp0 = dflow::FunctionPp("func_pp0").SetCompileConfig("./pp0_config.json");
  node1.AddPp(pp0);
  std::vector<dflow::FlowOperator> inputsOperator{data0, data1};
  std::vector<dflow::FlowOperator> outputsOperator{node0, node1};

  dflow::FlowGraph flow_graph(name.c_str());
  flow_graph.SetInputs(inputsOperator).SetOutputs(outputsOperator);
  return flow_graph.ToGeGraph();
}

Graph BuildDataFlowGraphWithBuiltinUdf(const std::string &name) {
  auto data0 = dflow::FlowData("Data0", 0);
  auto data1 = dflow::FlowData("Data1", 1);
  auto node0 = dflow::FlowNode("node0", 2, 2).SetInput(0,data0).SetInput(1, data1);

  // function pp
  auto builtin_udf_pp = dflow::FunctionPp("builtin_udf_pp").SetCompileConfig("./builtin_udf_config.json");
  node0.AddPp(builtin_udf_pp);

  std::vector<dflow::FlowOperator> inputsOperator{data0, data1};
  std::vector<dflow::FlowOperator> outputsOperator{node0};

  dflow::FlowGraph flow_graph(name.c_str());
  flow_graph.SetInputs(inputsOperator).SetOutputs(outputsOperator);
  return flow_graph.ToGeGraph();
}

static ComputeGraphPtr BuildAbnormalDataFlowGraph(std::string invalid_config_file) {
  DEF_GRAPH(flow_graph) {
    auto data0 = OP_CFG("Data").InCnt(1).OutCnt(1).Attr(ATTR_NAME_INDEX, 0).TensorDesc(FORMAT_ND, DT_INT32, {1, 2, 3});
    auto data1 = OP_CFG("Data").InCnt(1).OutCnt(1).Attr(ATTR_NAME_INDEX, 1).TensorDesc(FORMAT_ND, DT_INT32, {1, 2, 3});
    auto node0 = OP_CFG("FlowNode").InCnt(2).OutCnt(2).TensorDesc(FORMAT_ND, DT_INT32, {1, 2, 3});
    CHAIN(NODE("data0", data0)->EDGE(0, 0)->NODE("node0", node0));
    CHAIN(NODE("data1", data1)->EDGE(0, 1)->NODE("node0", node0));
  };
  auto root_graph = ToComputeGraph(flow_graph);
  (void)(AttrUtils::SetBool(root_graph, dflow::ATTR_NAME_IS_DATA_FLOW_GRAPH, true), true);
  (void)AttrUtils::SetStr(root_graph, ATTR_NAME_SESSION_GRAPH_ID, "xxxx");
  auto pp0 = dataflow::ProcessPoint();
  pp0.set_name("pp0");
  pp0.set_type(dataflow::ProcessPoint_ProcessPointType_FUNCTION);
  pp0.set_compile_cfg_file(invalid_config_file);
  std::string pp0_str;
  pp0.SerializeToString(&pp0_str);
  std::vector<std::string> pp0_attr{pp0_str};
  auto node0 = root_graph->FindNode("node0");
  AttrUtils::SetListStr(node0->GetOpDesc(), dflow::ATTR_NAME_DATA_FLOW_PROCESS_POINTS, pp0_attr);
  uint32_t graph_id = 1U;
  root_graph->SetGraphID(graph_id);
  return root_graph;
}

/*
  该函数构造dataflow graph 包含graph point和function point
  测试用例构图时如果不是测UDF的特有功能请优先使用 BuildDataFlowGraphWithoutUDFNodes
  UDF涉及CMAKE，集群负载高时会严重影响测试用例用例执行速度
*/
static ComputeGraphPtr BuildDataFlowGraph() {
  DEF_GRAPH(flow_graph) {
    auto data0 = OP_CFG("Data").InCnt(1).OutCnt(1).Attr(ATTR_NAME_INDEX, 0).TensorDesc(FORMAT_ND, DT_INT32, {1, 2, 3});
    auto data1 = OP_CFG("Data").InCnt(1).OutCnt(1).Attr(ATTR_NAME_INDEX, 1).TensorDesc(FORMAT_ND, DT_INT32, {1, 2, 3});
    auto node0 = OP_CFG("FlowNode").InCnt(2).OutCnt(2).TensorDesc(FORMAT_ND, DT_INT32, {1, 2, 3});
    auto node1 = OP_CFG("FlowNode").InCnt(2).OutCnt(1).TensorDesc(FORMAT_ND, DT_INT32, {1, 2, 3});
    auto node2 = OP_CFG("FlowNode").InCnt(2).OutCnt(1).TensorDesc(FORMAT_ND, DT_INT32, {1, 2, 3});
    auto net_output = OP_CFG("NetOutput").InCnt(1).OutCnt(1).TensorDesc(FORMAT_ND, DT_INT32, {1, 2, 3});
    CHAIN(NODE("data0", data0)->EDGE(0, 0)->NODE("node0", node0)->EDGE(0, 0)->NODE("node1", node1));
    CHAIN(NODE("data1", data1)->EDGE(0, 1)->NODE("node0", node0)->EDGE(1, 1)->NODE("node1", node1));
    CHAIN(NODE("node1", node1)->EDGE(0, 0)->NODE("node2", node2));
    CHAIN(NODE("node1", node1)->EDGE(0, 1)->NODE("node2", node2));
    CHAIN(NODE("node2", node2)->EDGE(0, 0)->NODE("net_output", net_output));
  };
  auto root_graph = ToComputeGraph(flow_graph);
  (void)(AttrUtils::SetBool(root_graph, dflow::ATTR_NAME_IS_DATA_FLOW_GRAPH, true), true);
  (void)AttrUtils::SetStr(root_graph, ATTR_NAME_SESSION_GRAPH_ID, "xxxx");
  auto pp0 = dataflow::ProcessPoint();
  pp0.set_name("pp0");
  pp0.set_type(dataflow::ProcessPoint_ProcessPointType_FUNCTION);
  std::string pp0_config_file = "./pp0_config.json";
  pp0.set_compile_cfg_file(pp0_config_file);
  std::string pp0_str;
  pp0.SerializeToString(&pp0_str);
  std::vector<std::string> pp0_attr{pp0_str};
  auto node0 = root_graph->FindNode("node0");
  auto op_desc = node0->GetOpDesc();
  AttrUtils::SetListStr(op_desc, dflow::ATTR_NAME_DATA_FLOW_PROCESS_POINTS, pp0_attr);
  AttrUtils::SetInt(op_desc, ATTR_NAME_ESCHED_EVENT_PRIORITY, 0);
  AttrUtils::SetInt(op_desc, ATTR_NAME_ESCHED_EVENT_PRIORITY, 0);
  auto pp1 = dataflow::ProcessPoint();
  pp1.set_name("pp1");
  pp1.set_type(dataflow::ProcessPoint_ProcessPointType_GRAPH);
  std::string pp1_config_file = "./pp1_config.json";
  pp1.set_compile_cfg_file(pp1_config_file);
  pp1.add_graphs("pp1");
  auto pp1_input0 = pp1.add_in_edges();
  pp1_input0->set_node_name("node1");
  pp1_input0->set_index(0);
  auto pp1_input1 = pp1.add_in_edges();
  pp1_input1->set_node_name("node1");
  pp1_input1->set_index(1);
  auto pp1_output0 = pp1.add_out_edges();
  pp1_output0->set_node_name("node1");
  pp1_output0->set_index(0);
  std::string pp1_str;
  pp1.SerializeToString(&pp1_str);
  std::vector<std::string> pp1_attr{pp1_str};
  auto node1 = root_graph->FindNode("node1");
  auto op_desc1 = node1->GetOpDesc();
  AttrUtils::SetListStr(op_desc1, dflow::ATTR_NAME_DATA_FLOW_PROCESS_POINTS, pp1_attr);
  AttrUtils::SetInt(op_desc1, ATTR_NAME_ESCHED_EVENT_PRIORITY, 0);
  AttrUtils::SetInt(op_desc1, ATTR_NAME_ESCHED_EVENT_PRIORITY, 0);
  DEF_GRAPH(sub_graph_def) {
    auto data0 = OP_CFG("Data").InCnt(1).OutCnt(1).Attr(ATTR_NAME_INDEX, 0).TensorDesc(FORMAT_ND, DT_INT32, {1, 2, 3});
    auto data1 = OP_CFG("Data").InCnt(1).OutCnt(1).Attr(ATTR_NAME_INDEX, 1).TensorDesc(FORMAT_ND, DT_INT32, {1, 2, 3});
    auto add = OP_CFG("Add").InCnt(2).OutCnt(1).TensorDesc(FORMAT_ND, DT_INT32, {1, 2, 3}).Build("add");
    CHAIN(NODE("data0", data0)->EDGE(0, 0)->NODE(add));
    CHAIN(NODE("data1", data1)->EDGE(0, 1)->NODE(add));
    ADD_OUTPUT(add, 0);
  };
  auto sub_graph = GraphUtilsEx::GetComputeGraph(ToGeGraph(sub_graph_def));
  (void)AttrUtils::SetStr(sub_graph, ATTR_NAME_SESSION_GRAPH_ID, "xxxx");
  AttrUtils::SetBool(node1->GetOpDesc(), ATTR_NAME_FLOW_ATTR, true);
  AttrUtils::SetInt(node1->GetOpDesc(), ATTR_NAME_FLOW_ATTR_DEPTH, 128);
  AttrUtils::SetStr(node1->GetOpDesc(), ATTR_NAME_FLOW_ATTR_ENQUEUE_POLICY, "FIFO");
  sub_graph->SetParentNode(node1);
  sub_graph->SetParentGraph(root_graph);
  sub_graph->SetName("pp1");
  root_graph->AddSubgraph("pp1", sub_graph);

  dataflow::ProcessPoint pp2;
  pp2.set_name("func_invoke_graph_pp");
  pp2.set_type(dataflow::ProcessPoint_ProcessPointType_FUNCTION);
  std::string pp2_config_file = "./pp2_config.json";
  pp2.set_compile_cfg_file(pp2_config_file);

  pp1.set_name("invoked_graph_pp");
  pp1.set_graphs(0, "invoked_graph_pp");
  auto invoke_pps = pp2.mutable_invoke_pps();
  (*invoke_pps)["invoked_graph_pp"] = pp1;
  std::string pp2_str;
  pp2.SerializeToString(&pp2_str);
  std::vector<std::string> pp2_attr{pp2_str};
  auto node2 = root_graph->FindNode("node2");
  auto op_desc2 = node2->GetOpDesc();
  AttrUtils::SetListStr(op_desc2, dflow::ATTR_NAME_DATA_FLOW_PROCESS_POINTS, pp2_attr);
  AttrUtils::SetInt(op_desc2, ATTR_NAME_ESCHED_EVENT_PRIORITY, 0);
  AttrUtils::SetInt(op_desc2, ATTR_NAME_ESCHED_EVENT_PRIORITY, 0);
  DEF_GRAPH(invoked_graph_def) {
    auto data0 = OP_CFG("Data").InCnt(1).OutCnt(1).Attr(ATTR_NAME_INDEX, 0).TensorDesc(FORMAT_ND, DT_INT32, {1, 2, 3});
    auto node0 = OP_CFG("FlowNode").InCnt(2).OutCnt(2).TensorDesc(FORMAT_ND, DT_INT32, {1, 2, 3});
    CHAIN(NODE("data0", data0)->EDGE(0, 0)->NODE("node0", node0));
  };
  auto invoked_graph = GraphUtilsEx::GetComputeGraph(ToGeGraph(invoked_graph_def));
  (void)AttrUtils::SetStr(invoked_graph, ATTR_NAME_SESSION_GRAPH_ID, "xxxx");
  invoked_graph->SetName("invoked_graph_pp_invoked");
  auto invoked_node = invoked_graph->FindNode("node0");
  DEF_GRAPH(sub_graph_def1) {
    auto data0 = OP_CFG("Data").InCnt(1).OutCnt(1).Attr(ATTR_NAME_INDEX, 0).TensorDesc(FORMAT_ND, DT_INT32, {1, 2, 3});
    auto data1 = OP_CFG("Data").InCnt(1).OutCnt(1).Attr(ATTR_NAME_INDEX, 1).TensorDesc(FORMAT_ND, DT_INT32, {1, 2, 3});
    auto add = OP_CFG("Add").InCnt(2).OutCnt(1).TensorDesc(FORMAT_ND, DT_INT32, {1, 2, 3}).Build("add");
    CHAIN(NODE("data0", data0)->EDGE(0, 0)->NODE(add));
    CHAIN(NODE("data1", data1)->EDGE(0, 1)->NODE(add));
    ADD_OUTPUT(add, 0);
  };
  auto sub_graph1 = GraphUtilsEx::GetComputeGraph(ToGeGraph(sub_graph_def1));
  (void)AttrUtils::SetStr(sub_graph1, ATTR_NAME_SESSION_GRAPH_ID, "xxxx");
  sub_graph1->SetParentNode(invoked_node);
  sub_graph1->SetParentGraph(invoked_graph);
  sub_graph1->SetName("invoked_graph_pp");
  invoked_graph->AddSubgraph("invoked_graph_pp", sub_graph1);
  invoked_graph->SetParentNode(node2);
  invoked_graph->SetParentGraph(root_graph);
  root_graph->AddSubgraph("invoked_graph_pp_invoked", invoked_graph);
  root_graph->AddSubgraph("invoked_graph_pp", sub_graph1);
  (void)node2->GetOpDesc()->AddSubgraphName("invoked_graph_pp_invoked");
  (void)node2->GetOpDesc()->SetSubgraphInstanceName(0, "invoked_graph_pp_invoked");
  invoked_graph->RemoveSubgraph("invoked_graph_pp");

  uint32_t graph_id = 1U;
  root_graph->SetGraphID(graph_id);
  return root_graph;
}

static void BuildSubGrpahForGraphPoint(const std::string &name, const std::string &parent_node_name,
                                                  ComputeGraphPtr root_graph, dataflow::ProcessPoint &pp) {
  pp.set_name(name);
  pp.set_type(dataflow::ProcessPoint_ProcessPointType_GRAPH);
  pp.add_graphs(name);
  std::string pp_config_file = "./pp1_config.json";
  pp.set_compile_cfg_file(pp_config_file);
  std::string pp_str;
  pp.SerializeToString(&pp_str);
  std::vector<std::string> pp_attr{pp_str};
  auto parent_node = root_graph->FindNode(parent_node_name);
  auto op_desc = parent_node->GetOpDesc();
  AttrUtils::SetListStr(op_desc, dflow::ATTR_NAME_DATA_FLOW_PROCESS_POINTS, pp_attr);
  AttrUtils::SetInt(op_desc, ATTR_NAME_ESCHED_EVENT_PRIORITY, 0);

  DEF_GRAPH(sub_graph_def) {
    auto data0 = OP_CFG("Data").InCnt(1).OutCnt(1).Attr(ATTR_NAME_INDEX, 0).TensorDesc(FORMAT_ND, DT_INT32, {1, 2, 3});
    auto data1 = OP_CFG("Data").InCnt(1).OutCnt(1).Attr(ATTR_NAME_INDEX, 1).TensorDesc(FORMAT_ND, DT_INT32, {1, 2, 3});
    auto add = OP_CFG("Add").InCnt(2).OutCnt(1).TensorDesc(FORMAT_ND, DT_INT32, {1, 2, 3}).Build("add");
    CHAIN(NODE("data0", data0)->EDGE(0, 0)->NODE(add));
    CHAIN(NODE("data1", data1)->EDGE(0, 1)->NODE(add));
    ADD_OUTPUT(add, 0);
  };
  auto sub_graph = GraphUtilsEx::GetComputeGraph(ToGeGraph(sub_graph_def));
  (void)AttrUtils::SetStr(sub_graph, ATTR_NAME_SESSION_GRAPH_ID, "xxxx");
  sub_graph->SetParentNode(parent_node);
  sub_graph->SetParentGraph(root_graph);
  sub_graph->SetName(name);
  root_graph->AddSubgraph(name, sub_graph);
}

static ComputeGraphPtr BuildDataFlowGraphWithOneUDF() {
  DEF_GRAPH(flow_graph) {
    auto data0 = OP_CFG("Data").InCnt(1).OutCnt(1).Attr(ATTR_NAME_INDEX, 0).TensorDesc(FORMAT_ND, DT_INT32, {1, 2, 3});
    auto data1 = OP_CFG("Data").InCnt(1).OutCnt(1).Attr(ATTR_NAME_INDEX, 1).TensorDesc(FORMAT_ND, DT_INT32, {1, 2, 3});
    auto node0 = OP_CFG("FlowNode").InCnt(2).OutCnt(2).TensorDesc(FORMAT_ND, DT_INT32, {1, 2, 3});
    auto node1 = OP_CFG("FlowNode").InCnt(2).OutCnt(1).TensorDesc(FORMAT_ND, DT_INT32, {1, 2, 3});
    auto node2 = OP_CFG("FlowNode").InCnt(2).OutCnt(1).TensorDesc(FORMAT_ND, DT_INT32, {1, 2, 3});
    auto net_output = OP_CFG("NetOutput").InCnt(1).OutCnt(1).TensorDesc(FORMAT_ND, DT_INT32, {1, 2, 3});
    CHAIN(NODE("data0", data0)->EDGE(0, 0)->NODE("node0", node0)->EDGE(0, 0)->NODE("node1", node1));
    CHAIN(NODE("data1", data1)->EDGE(0, 1)->NODE("node0", node0)->EDGE(1, 1)->NODE("node1", node1));
    CHAIN(NODE("node1", node1)->EDGE(0, 0)->NODE("node2", node2));
    CHAIN(NODE("node1", node1)->EDGE(0, 1)->NODE("node2", node2));
    CHAIN(NODE("node2", node2)->EDGE(0, 0)->NODE("net_output", net_output));
  };
  auto root_graph = ToComputeGraph(flow_graph);
  (void)(AttrUtils::SetBool(root_graph, dflow::ATTR_NAME_IS_DATA_FLOW_GRAPH, true), true);
  (void)AttrUtils::SetStr(root_graph, ATTR_NAME_SESSION_GRAPH_ID, "xxxx");
  auto pp0 = dataflow::ProcessPoint();
  pp0.set_name("pp0");
  pp0.set_type(dataflow::ProcessPoint_ProcessPointType_FUNCTION);
  std::string pp0_config_file = "./pp0_config.json";
  pp0.set_compile_cfg_file(pp0_config_file);
  std::string pp0_str;
  pp0.SerializeToString(&pp0_str);
  std::vector<std::string> pp0_attr{pp0_str};
  auto node0 = root_graph->FindNode("node0");
  auto op_desc = node0->GetOpDesc();
  AttrUtils::SetListStr(op_desc, dflow::ATTR_NAME_DATA_FLOW_PROCESS_POINTS, pp0_attr);
  AttrUtils::SetInt(op_desc, ATTR_NAME_ESCHED_EVENT_PRIORITY, 0);
 
  auto pp1 = dataflow::ProcessPoint();
  BuildSubGrpahForGraphPoint("pp1", "node1", root_graph, pp1);
  auto pp1_input0 = pp1.add_in_edges();
  pp1_input0->set_node_name("node1");
  pp1_input0->set_index(0);
  auto pp1_input1 = pp1.add_in_edges();
  pp1_input1->set_node_name("node1");
  pp1_input1->set_index(1);
  auto pp1_output0 = pp1.add_out_edges();
  pp1_output0->set_node_name("node1");
  pp1_output0->set_index(0);
  auto node1 = root_graph->FindNode("node1");
  AttrUtils::SetInt(node1->GetOpDesc(), ATTR_NAME_FLOW_ATTR_DEPTH, 128);
  AttrUtils::SetStr(node1->GetOpDesc(), ATTR_NAME_FLOW_ATTR_ENQUEUE_POLICY, "FIFO");

  dataflow::ProcessPoint pp2;
  BuildSubGrpahForGraphPoint("pp2", "node2", root_graph, pp2);

  uint32_t graph_id = 1U;
  root_graph->SetGraphID(graph_id);
  return root_graph;
}

static ComputeGraphPtr BuildDataFlowGraphWithoutUDFNodes() {
  DEF_GRAPH(flow_graph) {
    auto data0 = OP_CFG("Data").InCnt(1).OutCnt(1).Attr(ATTR_NAME_INDEX, 0).TensorDesc(FORMAT_ND, DT_INT32, {1, 2, 3});
    auto data1 = OP_CFG("Data").InCnt(1).OutCnt(1).Attr(ATTR_NAME_INDEX, 1).TensorDesc(FORMAT_ND, DT_INT32, {1, 2, 3});
    auto node0 = OP_CFG("FlowNode").InCnt(2).OutCnt(1).TensorDesc(FORMAT_ND, DT_INT32, {1, 2, 3});
    auto node1 = OP_CFG("FlowNode").InCnt(2).OutCnt(1).TensorDesc(FORMAT_ND, DT_INT32, {1, 2, 3});
    auto node2 = OP_CFG("FlowNode").InCnt(2).OutCnt(1).TensorDesc(FORMAT_ND, DT_INT32, {1, 2, 3});
    auto net_output = OP_CFG("NetOutput").InCnt(1).OutCnt(1).TensorDesc(FORMAT_ND, DT_INT32, {1, 2, 3});
    CHAIN(NODE("data0", data0)->EDGE(0, 0)->NODE("node0", node0)->EDGE(0, 0)->NODE("node1", node1));
    CHAIN(NODE("data1", data1)->EDGE(0, 1)->NODE("node0", node0)->EDGE(0, 1)->NODE("node1", node1));
    CHAIN(NODE("node1", node1)->EDGE(0, 0)->NODE("node2", node2));
    CHAIN(NODE("node1", node1)->EDGE(0, 1)->NODE("node2", node2));
    CHAIN(NODE("node2", node2)->EDGE(0, 0)->NODE("net_output", net_output));
  };
  auto root_graph = ToComputeGraph(flow_graph);
  (void)(AttrUtils::SetBool(root_graph, dflow::ATTR_NAME_IS_DATA_FLOW_GRAPH, true), true);
  (void)AttrUtils::SetStr(root_graph, ATTR_NAME_SESSION_GRAPH_ID, "xxxx");

  auto pp0 = dataflow::ProcessPoint();
  BuildSubGrpahForGraphPoint("pp0", "node0", root_graph, pp0);

  auto pp1 = dataflow::ProcessPoint();
  BuildSubGrpahForGraphPoint("pp1", "node1", root_graph, pp1);
  auto pp1_input0 = pp1.add_in_edges();
  pp1_input0->set_node_name("node1");
  pp1_input0->set_index(0);
  auto pp1_input1 = pp1.add_in_edges();
  pp1_input1->set_node_name("node1");
  pp1_input1->set_index(1);
  auto pp1_output0 = pp1.add_out_edges();
  pp1_output0->set_node_name("node1");
  pp1_output0->set_index(0);
  auto node1 = root_graph->FindNode("node1");
  AttrUtils::SetInt(node1->GetOpDesc(), ATTR_NAME_FLOW_ATTR_DEPTH, 128);
  AttrUtils::SetStr(node1->GetOpDesc(), ATTR_NAME_FLOW_ATTR_ENQUEUE_POLICY, "FIFO");

  dataflow::ProcessPoint pp2;
  BuildSubGrpahForGraphPoint("pp2", "node2", root_graph, pp2);

  uint32_t graph_id = 1U;
  root_graph->SetGraphID(graph_id);
  return root_graph;
}


/*
data0    data1
   \       /
     node0     data2
     /    \    /  |
netoutput  node1  |
             \    |
               node2
*/
Graph BuildDataFlowGraphWithRedundantNode(const std::string &name) {
  auto data0 = dflow::FlowData("Data0", 0);
  auto data1 = dflow::FlowData("Data1", 1);
  auto data2 = dflow::FlowData("Data2", 2);
  std::vector<AscendString> tag_names{"tag_flow_send_1"};
  auto flow_send_1 = dflow::FlowSend("flow_send_1", tag_names).SetInput("x", data0);
  auto node0 = dflow::FlowNode("node0", 2, 2).SetInput(0,data0).SetInput(1, data1);
  auto node1 = dflow::FlowNode("node1", 2, 1).SetInput(0,node0).SetInput(1, data2);
  auto node2 = dflow::FlowNode("node2", 2, 1).SetInput(0,node1).SetInput(1, data2);

  // function pp
  auto host_udf_pp = dflow::FunctionPp("host_udf_pp").SetCompileConfig("./host_udf_config.json");
  node0.AddPp(host_udf_pp);

  auto pp0 = dflow::FunctionPp("func_pp0").SetCompileConfig("./pp0_config.json");
  node1.AddPp(pp0);
  auto pp1 = dflow::FunctionPp("func_pp0").SetCompileConfig("./pp0_config.json");
  node2.AddPp(pp1);
  std::vector<dflow::FlowOperator> inputsOperator{data0, data1, data2};
  std::vector<dflow::FlowOperator> outputsOperator{node0};

  dflow::FlowGraph flow_graph(name.c_str());
  flow_graph.SetInputs(inputsOperator).SetOutputs(outputsOperator);
  return flow_graph.ToGeGraph();
}

bool ReadIndexFile(const std::string &index_file, std::vector<ge::CacheFileIndex> &cache_file_list) {
  nlohmann::json json_obj;
  std::ifstream file_stream(index_file);
  if (!file_stream.is_open()) {
    std::cout << "Failed to open cache index file:" << index_file << std::endl;
    return false;
  }

  try {
    file_stream >> json_obj;
  } catch (const nlohmann::json::exception &e) {
    std::cout << "Failed to read cache index file:" << index_file << ", err msg:" << e.what() << std::endl;
    file_stream.close();
    return false;
  }

  try {
    cache_file_list = json_obj["cache_file_list"].get<std::vector<ge::CacheFileIndex>>();
  } catch (const nlohmann::json::exception &e) {
    std::cout << "Failed to read cache index file:" << index_file << ", err msg:" << e.what() << std::endl;
    file_stream.close();
    return false;
  }
  file_stream.close();
  return true;
}

bool CheckCacheResult(const std::string &cache_dir, const std::string &graph_key, size_t expect_cache_size) {
  const auto cache_idx_file = cache_dir + "/" + graph_key + ".idx";
  auto check_ret = mmAccess(cache_idx_file.c_str());
  if (check_ret != 0) {
    std::cout << "Cache index file:" << cache_idx_file << " is not exist" << std::endl;
    return false;
  }

  std::vector<ge::CacheFileIndex> cache_file_list;
  if (!ReadIndexFile(cache_idx_file, cache_file_list)) {
    std::cout << "Faile to read cache index file:" << cache_idx_file << std::endl;
    return false;
  }
  for (auto &idx : cache_file_list) {
    idx.cache_file_name = cache_dir + "/" + idx.cache_file_name;
  }
  if (cache_file_list.size() != expect_cache_size) {
    std::cout << "Cache file size[" << cache_file_list.size() << "] error, expect = " << expect_cache_size << std::endl;
    return false;
  }

  for (const auto &cache_index : cache_file_list) {
    if (cache_index.graph_key != graph_key) {
      std::cout << "Cache graph_key[" << cache_index.graph_key << "] error, expect = " << graph_key << std::endl;
      return false;
    }

    if (cache_index.cache_file_name.empty()) {
      std::cout << "Cache om file:" << cache_index.cache_file_name << " is empty" << std::endl;
      return false;
    }

    check_ret = mmAccess(cache_index.cache_file_name.c_str());
    if (check_ret != 0) {
      std::cout << "Cache om file:" << cache_index.cache_file_name << " is not exist" << std::endl;
      return false;
    }
    if (!cache_index.var_desc_file_name.empty()) {
      check_ret = mmAccess(cache_index.var_desc_file_name.c_str());
      if (check_ret != 0) {
        std::cout << "Cache desc file:" << cache_index.var_desc_file_name << " is not exist" << std::endl;
        return false;
      }
    }
  }
  return true;
}

void *mock_handle = nullptr;

class ExchangeServiceMock : public ExchangeService {
 public:
  Status CreateQueue(int32_t device_id, const string &name, const MemQueueAttr &mem_queue_attr,
                     uint32_t &queue_id) override {
    return 0;
  }
  Status Enqueue(int32_t device_id, uint32_t queue_id, size_t size, rtMbufPtr_t m_buf,
                 const ControlInfo &control_info) override {
    return 0;
  }
  Status Enqueue(int32_t device_id, uint32_t queue_id, size_t size, const FillFunc &fill_func,
                 const ControlInfo &control_info) override {
    return 0;
  }
  Status Enqueue(const int32_t device_id, const uint32_t queue_id, const std::vector<BuffInfo> &buffs,
                 const ControlInfo &control_info) override {
    return SUCCESS;
  }
  Status DestroyQueue(int32_t device_id, uint32_t queue_id) override {
    return 0;
  }
  Status Enqueue(int32_t device_id, uint32_t queue_id, const void *data, size_t size,
                 const ControlInfo &control_info) override {
    return 0;
  }
  Status Peek(int32_t device_id, uint32_t queue_id, size_t &size) override {
    return 0;
  }

  Status DequeueTensor(const int32_t device_id, const uint32_t queue_id, GeTensor &tensor,
                       ControlInfo &control_info) override {
    return 0;
  }

  Status DequeueMbuf(int32_t device_id, uint32_t queue_id, rtMbufPtr_t *m_buf, int32_t timeout) override {
    return 0;
  }

  void ResetQueueInfo(const int32_t device_id, const uint32_t queue_id) override {
    return;
  }

  Status DequeueMbufTensor(const int32_t device_id, const uint32_t queue_id, std::shared_ptr<AlignedPtr> &aligned_ptr,
                           const size_t size, ControlInfo &control_info) {
    return SUCCESS;
  }

  MOCK_METHOD5(Dequeue, Status(int32_t, uint32_t, void *, size_t, ExchangeService::ControlInfo &));
};

class ModelDeployerMock : public ModelDeployer {
 public:
  Status DeployModel(const FlowModelPtr &flow_model, const vector<uint32_t> &input_queue_ids,
                     const vector<uint32_t> &output_queue_ids, DeployResult &deploy_result) override {
    deploy_result.input_queue_attrs = {{1, 0, 0}, {2, 0, 0}, {3, 0, 0}};
    deploy_result.output_queue_attrs = {{4, 0, 0}};
    return SUCCESS;
  }

  Status Undeploy(uint32_t model_id) override {
    return SUCCESS;
  }
};

class ExecutionRuntimeMock : public ExecutionRuntime {
 public:
  Status Initialize(const map<std::string, std::string> &options) override {
    return 0;
  }
  Status Finalize() override {
    return 0;
  }
  ModelDeployer &GetModelDeployer() override {
    return model_deployer_;
  }
  ExchangeService &GetExchangeService() override {
    return exchange_service_;
  }
  const std::string &GetCompileHostResourceType() const override{
    if (set_host_) {
      return host_stub_;
    }
    return host_stub2_;
  }
  const std::map<std::string, std::string> &GetCompileDeviceInfo() const override{
    if (set_dev_) {
      return logic_dev_id_to_res_type_;
    }
    return logic_dev_id_to_res_type2_;
  }

 public:
  ExchangeServiceMock exchange_service_;
  ModelDeployerMock model_deployer_;
  bool set_host_ = false;
  bool set_dev_ = false;
  std::string host_stub_ = "stub_host_type";
  std::map<std::string, std::string> logic_dev_id_to_res_type_ = {{"0:0:0", "stub_dev_type"},
                                                                  {"0:0:1", "stub_dev_type"}};
  std::string host_stub2_ = "";
  std::map<std::string, std::string> logic_dev_id_to_res_type2_ = {};
};

Status InitializeHeterogeneousRuntime(const std::map<std::string, std::string> &options) {
  ExecutionRuntime::SetExecutionRuntime(std::make_shared<ExecutionRuntimeMock>());
  return SUCCESS;
}


class MockMmpa : public MmpaStubApiGe {
 public:
  void *DlOpen(const char *file_name, int32_t mode) override {
    return mock_handle;
  }
  void *DlSym(void *handle, const char *func_name) override {
    if (std::string(func_name) == "InitializeHeterogeneousRuntime") {
      return (void *) &InitializeHeterogeneousRuntime;
    }
    return dlsym(handle, func_name);
  }

  int32_t DlClose(void *handle) override {
    return 0;
  }
};

Status GetDirInfo(const std::string &dir_path, const std::string &hide_file, std::string &dir_info) {
  std::string cmd = "cd " + dir_path + ";ls -Rl --full-time --ignore=pp[1-9].om";
  if (!hide_file.empty()) {
    cmd = cmd + " --hide=" + hide_file;
  }
  cmd += std::string(" ./ 2>&1");
  std::cout << "cmd:" << cmd << std::endl;
  FILE *pipe = popen(cmd.c_str(), "r");
  GE_CHECK_NOTNULL(pipe);
  dir_info = "";
  constexpr int32_t buffer_len = 128;
  char buffer[buffer_len];
  while (!feof(pipe)) {
    if (fgets(buffer, buffer_len, pipe) != nullptr) {
      dir_info += buffer;
    }
  }
  const auto ret = pclose(pipe);
  std::cout << "cmd result:" << dir_info << std::endl;
  GE_CHK_BOOL_RET_STATUS(ret == 0, FAILED, "Failed to get release info, ret[%d], errmsg[%s]", ret, dir_info.c_str());
  return SUCCESS;
}

}  // namespace
class DataFlowGraphTest : public testing::Test {
 public:
  static void PrepareForCacheConfig(bool cache_manual_check, bool cache_debug_mode) {
    std::string cache_config_file = "./build_cache_dir/cache.conf";
    {
      nlohmann::json cfg_json = {
                                  {"cache_manual_check", cache_manual_check},
                                  {"cache_debug_mode", cache_debug_mode}};
      std::ofstream json_file(cache_config_file);
      json_file << cfg_json << std::endl;
    }
  }

  static void RemoveCacheConfig() {
    remove("./build_cache_dir/cache.conf");
  }

  static void SetUpTestSuite() {
    std::string cmd = R"(
mkdir -p ./temp/build/_udf1/X86/release
cd ./temp/build/_udf1/X86/release
touch pp0_release.om
touch pp0_release.so
echo "Hello" > pp0_release.om
echo "test1_release" > pp0_release.so
tar -cvf pp0_release.tar.gz pp0_release.om pp0_release.so
rm -rf pp0_release.om pp0_release.so
cd -
mkdir -p ./temp/build/_udf1/Ascend/release
cp ./temp/build/_udf1/X86/release/pp0_release.tar.gz ./temp/build/_udf1/Ascend/release/
mkdir -p ./temp/build/_udf2/Ascend/release
cd ./temp/build/_udf2/Ascend/release
touch func_invoke_graph_pp_release.om
touch func_invoke_graph_pp_release.so
echo "Hello" > func_invoke_graph_pp_release.om
echo "test1_release" > func_invoke_graph_pp_release.so
tar -cvf func_invoke_graph_pp_release.tar.gz func_invoke_graph_pp_release.om func_invoke_graph_pp_release.so
rm -rf func_invoke_graph_pp_release.om func_invoke_graph_pp_release.so
cd -
)";
    (void)system(cmd.c_str());
  }

  static void TearDownTestSuite() {
    (void)system("rm -rf ./temp");
  }

  void SetUp() {
    ExecutionRuntime::instance_ = ge::MakeShared<ExecutionRuntimeMock>();
    MmpaStub::GetInstance().SetImpl(std::make_shared<MockMmpa>());
    CreateCompilerJson("./cpu_compile.json");
    PrepareForOnlyHostUdf();
    PrepareForBuiltInUdf();
    std::string cmd = "mkdir -p temp; cd temp; touch libtest.so";
    (void) system(cmd.c_str());
    std::ofstream cmakefile("./temp/CMakeLists.txt");
    {
      cmakefile << "cmake_minimum_required(VERSION 3.5)\n";
      // Prevent cmake from testing the toolchain
      cmakefile << "set(CMAKE_C_COMPILER_FORCED TRUE)\n";
      cmakefile << "set(CMAKE_CXX_COMPILER_FORCED TRUE)\n";
      cmakefile << "project(test)\n";
      cmakefile << "set(BASE_DIR ${CMAKE_CURRENT_SOURCE_DIR})\n";
      cmakefile << "execute_process(\n";
      cmakefile << "\tCOMMAND cp ${BASE_DIR}/libtest.so -n ${RELEASE_DIR}\n";
      cmakefile << ")\n";
      cmakefile << "unset(CMAKE_C_COMPILER_FORCED)\n";
      cmakefile << "unset(CMAKE_CXX_COMPILER_FORCED)\n";
    }

    std::string pp0_config_file = "./pp0_config.json";
    std::string target_bin_path = "./libxxx.so";
    {
      nlohmann::json pp0_cfg_json = {{"workspace", "./temp"},
                                     {"target_bin", "libudf1.so"},
                                     {"input_num", 2},
                                     {"output_num", 2},
                                     {"cmakelist_path", "CMakeLists.txt"},
                                     {"compiler", "./cpu_compile.json"},
                                     {
                                         "running_resources_info",
                                         {{
                                              {"type", "cpu"},
                                              {"num", 2},
                                          },
                                          {
                                              {"type", "memory"},
                                              {"num", 100},
                                          }},
                                     },
                                     {"func_list",
                                      {{{"func_name", "func1"}, {"inputs_index", {0}}, {"outputs_index", {0}}},
                                       {{"func_name", "func2"}, {"inputs_index", {1}}, {"outputs_index", {0}}}}}};
      std::ofstream json_file(pp0_config_file);
      json_file << pp0_cfg_json << std::endl;
      std::ofstream target_bin(target_bin_path);
      target_bin << target_bin_path;
    }
    std::string pp1_config_file = "./pp1_config.json";
    {
      nlohmann::json pp1_cfg_json = {{"inputs_tensor_desc",
                                      {{{"shape", {1, 2, 3}}, {"data_type", "DT_INT32"}, {"format", "ND"}},
                                       {{"shape", {1, 2, 3}}, {"data_type", "DT_INT32"}}}}};
      std::ofstream json_file(pp1_config_file);
      json_file << pp1_cfg_json << std::endl;
    }
    std::string pp2_config_file = "./pp2_config.json";
    {
      nlohmann::json pp2_cfg_json = {{"workspace", "./temp"},
                                     {"target_bin", "libudf2.so"},
                                     {"input_num", 2},
                                     {"output_num", 1},
                                     {"cmakelist_path", "CMakeLists.txt"},
                                     {"compiler", "./cpu_compile.json"},
                                     {"func_list",
                                      {{{"func_name", "func1"}, {"inputs_index", {0}}, {"outputs_index", {0}}},
                                       {{"func_name", "func2"}, {"inputs_index", {1}}, {"outputs_index", {0}}}}}};
      std::ofstream json_file(pp2_config_file);
      json_file << pp2_cfg_json << std::endl;
    }
    std::string invalid_pp0_config1_file = "./invalid_pp0_config1.json";
    {
      nlohmann::json invalid_pp0_cfg1_json = {
          {"workspace", "./temp"},
          {"target_bin", "libxxx.so"},
          {"input_num", 2},
          {"output_num", 1},
          {"cmakelist_path", "CMakeLists.txt"},
          {"compiler", "./cpu_compile.json"},
          {"func_list",
           {{{"func_name", "func1"}, {"inputs_index", {0}}, {"outputs_index", {0}}},
            {{"func_name", "func2"}, {"inputs_index", {2}}, {"outputs_index", {0}}}}}};
      std::ofstream json_file(invalid_pp0_config1_file);
      json_file << invalid_pp0_cfg1_json << std::endl;
    }
    std::string invalid_pp0_config2_file = "./invalid_pp0_config2.json";
    {
      nlohmann::json invalid_pp0_cfg2_json = {
          {"workspace", "./temp"},
          {"target_bin", "libxxx.so"},
          {"input_num", 2},
          {"output_num", 1},
          {"cmakelist_path", "CMakeLists.txt"},
          {"compiler", "./cpu_compile.json"},
          {"func_list",
           {{{"func_name", "func1"}, {"inputs_index", {0}}, {"outputs_index", {0}}},
            {{"func_name", "func2"}, {"inputs_index", {0}}, {"outputs_index", {0}}}}}};
      std::ofstream json_file(invalid_pp0_config2_file);
      json_file << invalid_pp0_cfg2_json << std::endl;
    }
    std::string invalid_pp0_config3_file = "./invalid_pp0_config3.json";
    {
      nlohmann::json invalid_pp0_cfg3_json = {
          {"workspace", "./temp"},
          {"target_bin", "libxxx.so"},
          {"input_num", 2},
          {"output_num", 1},
          {"cmakelist_path", "CMakeLists.txt"},
          {"compiler", "./cpu_compile.json"},
          {"func_list",
           {{{"func_name", "func1"}, {"inputs_index", {0}}, {"outputs_index", {0}}},
            {{"func_name", "func2"}, {"inputs_index", {1}}, {"outputs_index", {2}}}}}};
      std::ofstream json_file(invalid_pp0_config3_file);
      json_file << invalid_pp0_cfg3_json << std::endl;
    }
    std::string invalid_pp0_config4_file = "./invalid_pp0_config4.json";
    {
      nlohmann::json invalid_pp0_cfg4_json = {
          {"workspace", "./temp"},
          {"target_bin", "libxxx.so"},
          {"input_num", 4},
          {"output_num", 1},
          {"cmakelist_path", "CMakeLists.txt"},
          {"compiler", "./cpu_compile.json"},
          {"func_list",
           {{{"func_name", "func1"}, {"inputs_index", {0}}, {"outputs_index", {0}}},
            {{"func_name", "func2"}, {"inputs_index", {1}}, {"outputs_index", {0}}}}}};
      std::ofstream json_file(invalid_pp0_config4_file);
      json_file << invalid_pp0_cfg4_json << std::endl;
    }
    std::string invalid_pp0_config5_file = "./invalid_pp0_config5.json";
    {
      nlohmann::json invalid_pp0_cfg5_json = {
          {"workspace", "./temp"},
          {"target_bin", "libxxx.so"},
          {"input_num", 2},
          {"output_num", 1},
          {"cmakelist_path", "CMakeLists.txt"},
          {"compiler", "./cpu_compile.json"},
          {"func_list",
           {{{"func_name", "func1"}, {"inputs_index", {0}}, {"outputs_index", {0}}},
            {{"func_name", "func1"}, {"inputs_index", {1}}, {"outputs_index", {0}}}}}};
      std::ofstream json_file(invalid_pp0_config5_file);
      json_file << invalid_pp0_cfg5_json << std::endl;
    }
    (void)system("mkdir ./build_cache_dir");
    {
      auto &global_options_mutex = GetGlobalOptionsMutex();
      const std::lock_guard<std::mutex> lock(global_options_mutex);
      auto &global_options = GetMutableGlobalOptions();
      global_options[OPTION_NUMA_CONFIG] =
          R"({"cluster":[{"cluster_nodes":[{"is_local":true, "item_list":[{"item_id":0}], "node_id":0, "node_type":"ATLAS300"}]}],"item_def":[{"aic_type":"[DAVINCI_V100:10]","item_type":"","memory":"[DDR:80GB]","resource_type":"Ascend"}],"node_def":[{"item_type":"","links_mode":"TCP:128Gb","node_type":"ATLAS300","resource_type":"X86","support_links":"[ROCE]"}]})";
    }
    HcclOfflineOptionBuilder::Instance().Finalize();
    unsetenv("RESOURCE_CONFIG_PATH");
    auto path = PathUtils::Join({EnvPath().GetAirBasePath(), "tests/st/config_file/right_json/host"});
    setenv("HELPER_RES_FILE_PATH", path.c_str(), MMPA_MAX_PATH);
    ReInitGe();
  }

  void TearDown() {
    ExecutionRuntime::instance_ = nullptr;
    ExecutionRuntime::FinalizeExecutionRuntime();
    MmpaStub::GetInstance().Reset();
    mock_handle = nullptr;
    remove("./pp0_config.json");
    remove("./libxxx.so");
    remove("./pp1_config.json");
    remove("./pp2_config.json");
    remove("./invalid_pp0_config1.json");
    remove("./invalid_pp0_config2.json");
    remove("./invalid_pp0_config3.json");
    remove("./invalid_pp0_config4.json");
    remove("./invalid_pp0_config5.json");
    remove("./cpu_compile.json");
    remove("./builtin_udf_config.json");
    std::string cmd = "rm -fr `ls ./temp/* | grep -v build`";
    (void) system(cmd.c_str());
    (void)system("rm -fr ./temp_host_udf");
    (void)system("rm -fr ./build_cache_dir");
    GEFinalize();
    unsetenv("HELPER_RES_FILE_PATH");
  }

  static void PrepareForOnlyHostUdf() {
    std::string cmd = "mkdir -p temp_host_udf; cd temp_host_udf; touch libtest.so";
    (void)system(cmd.c_str());
    std::ofstream cmakefile("./temp_host_udf/CMakeLists.txt");
    cmakefile << "cmake_minimum_required(VERSION 3.5)\n";
    // Prevent cmake from testing the toolchain
    cmakefile << "set(CMAKE_C_COMPILER_FORCED TRUE)\n";
    cmakefile << "set(CMAKE_CXX_COMPILER_FORCED TRUE)\n";
    cmakefile << "project(test)\n";
    cmakefile << "if (\"x${RESOURCE_TYPE}\" STREQUAL \"xAscend\") \n";
    cmakefile << "message(FATAL_ERROR \"Unsupport compile Ascend target!\") \n";
    cmakefile << "endif() \n";
    cmakefile << "set(BASE_DIR ${CMAKE_CURRENT_SOURCE_DIR})\n";
    cmakefile << "execute_process(\n";
    cmakefile << "\tCOMMAND cp ${BASE_DIR}/libtest.so ${RELEASE_DIR}\n";
    cmakefile << ")\n";
    cmakefile << "unset(CMAKE_C_COMPILER_FORCED)\n";
    cmakefile << "unset(CMAKE_CXX_COMPILER_FORCED)\n";

    std::string host_udf_config_file = "./host_udf_config.json";
    {
      nlohmann::json host_udf_cfg_json = {{"workspace", "./temp_host_udf"},
                                          {"target_bin", "libxxx.so"},
                                          {"input_num", 2},
                                          {"output_num", 2},
                                          {"heavy_load", false},
                                          {"cmakelist_path", "CMakeLists.txt"},
                                          {"compiler", "./cpu_compile.json"},
                                          {
                                              "running_resources_info",
                                              {{
                                                   {"type", "cpu"},
                                                   {"num", 2},
                                               },
                                               {
                                                   {"type", "memory"},
                                                   {"num", 100},
                                               }},
                                          },
                                          {"func_list", {{{"func_name", "func1"}}}}};
      std::ofstream json_file(host_udf_config_file);
      json_file << host_udf_cfg_json << std::endl;
    }
  }

  static void CreateCompilerJson(const std::string &cpu_compile_config_file) {
    nlohmann::json cpu_compiler_json = {
        {"compiler",
         {
             {
                 {"resource_type", "X86"},
                 {"toolchain", "/usr/bin/g++"},
             },
             {
                 {"resource_type", "Aarch64"},
                 {"toolchain", "/usr/bin/g++"},
             },
             {
                 {"resource_type", "Ascend"},
                 {"toolchain", "/usr/local/Ascend/hcc"},
             },
         }},
    };
    std::ofstream json_file(cpu_compile_config_file);
    json_file << cpu_compiler_json << std::endl;
  }

  static void PrepareForBuiltInUdf() {
    std::string builtin_udf_config_file = "./builtin_udf_config.json";
    {
      nlohmann::json builtin_udf_cfg_json = {
                                          {"input_num", 2},
                                          {"output_num", 2},
                                          {"built_in_flow_func", true},
                                          {"heavy_load", false},
                                          {"func_list", {{{"func_name", "_BuiltIn_func1"}}}}};
      std::ofstream json_file(builtin_udf_config_file);
      json_file << builtin_udf_cfg_json << std::endl;
    }
  }
};

TEST_F(DataFlowGraphTest, Build_SUCCESS) {
  mock_handle = (void *)0xffffffff;
  std::map<std::string, std::string> options_runtime;
  ASSERT_EQ(ExecutionRuntime::InitHeterogeneousRuntime(options_runtime), SUCCESS);
  ge::ProcessNodeEngineRegisterar udf_engine_register __attribute__((unused)) (
      PNE_ID_UDF, []() -> ::ge::ProcessNodeEngine * { return new (std::nothrow) ge::UdfProcessNodeEngine(); });
  auto g1 = BuildDataFlowGraph();
  auto graph = GraphUtilsEx::CreateGraphFromComputeGraph(g1);
  map<AscendString, AscendString> options;
  Session session(options);
  session.AddGraph(1, graph, options);
  std::vector<InputTensorInfo> inputs;
  auto ret = session.BuildGraph(1, inputs);
  ASSERT_EQ(ret, SUCCESS);
}

TEST_F(DataFlowGraphTest, Build_SUCCESS_AfterPrune) {
  mock_handle = (void *)0xffffffff;
  std::map<std::string, std::string> options_runtime;
  ASSERT_EQ(ExecutionRuntime::InitHeterogeneousRuntime(options_runtime), SUCCESS);
  ge::ProcessNodeEngineRegisterar udf_engine_register __attribute__((unused)) (
      PNE_ID_UDF, []() -> ::ge::ProcessNodeEngine * { return new (std::nothrow) ge::UdfProcessNodeEngine(); });
  auto graph = BuildDataFlowGraphWithRedundantNode("PruneDataFlow");
  map<AscendString, AscendString> options;
  Session session(options);
  session.AddGraph(1, graph, options);
  std::vector<InputTensorInfo> inputs;
  auto ret = session.BuildGraph(1, inputs);
  ASSERT_EQ(ret, SUCCESS);
}

TEST_F(DataFlowGraphTest, Build_Failed_out_of_range_input_index) {
  mock_handle = (void *)0xffffffff;
  std::map<std::string, std::string> options_runtime;
  ASSERT_EQ(ExecutionRuntime::InitHeterogeneousRuntime(options_runtime), SUCCESS);
  ge::ProcessNodeEngineRegisterar udf_engine_register __attribute__((unused)) (
      PNE_ID_UDF, []() -> ::ge::ProcessNodeEngine * { return new (std::nothrow) ge::UdfProcessNodeEngine(); });
  auto g1 = BuildAbnormalDataFlowGraph("./invalid_pp0_config1.json");
  auto graph = GraphUtilsEx::CreateGraphFromComputeGraph(g1);
  map<AscendString, AscendString> options;
  Session session(options);
  session.AddGraph(1, graph, options);
  std::vector<InputTensorInfo> inputs;
  auto ret = session.BuildGraph(1, inputs);
  ASSERT_NE(ret, SUCCESS);
}

TEST_F(DataFlowGraphTest, Build_Failed_repeat_input_index) {
  mock_handle = (void *)0xffffffff;
  std::map<std::string, std::string> options_runtime;
  ASSERT_EQ(ExecutionRuntime::InitHeterogeneousRuntime(options_runtime), SUCCESS);
  ge::ProcessNodeEngineRegisterar udf_engine_register __attribute__((unused)) (
      PNE_ID_UDF, []() -> ::ge::ProcessNodeEngine * { return new (std::nothrow) ge::UdfProcessNodeEngine(); });
  auto g1 = BuildAbnormalDataFlowGraph("./invalid_pp0_config2.json");
  auto graph = GraphUtilsEx::CreateGraphFromComputeGraph(g1);
  map<AscendString, AscendString> options;
  Session session(options);
  session.AddGraph(1, graph, options);
  std::vector<InputTensorInfo> inputs;
  auto ret = session.BuildGraph(1, inputs);
  ASSERT_NE(ret, SUCCESS);
}

TEST_F(DataFlowGraphTest, Build_Failed_out_of_range_output_index) {
  mock_handle = (void *)0xffffffff;
  std::map<std::string, std::string> options_runtime;
  ASSERT_EQ(ExecutionRuntime::InitHeterogeneousRuntime(options_runtime), SUCCESS);
  ge::ProcessNodeEngineRegisterar udf_engine_register __attribute__((unused)) (
      PNE_ID_UDF, []() -> ::ge::ProcessNodeEngine * { return new (std::nothrow) ge::UdfProcessNodeEngine(); });
  auto g1 = BuildAbnormalDataFlowGraph("./invalid_pp0_config3.json");
  auto graph = GraphUtilsEx::CreateGraphFromComputeGraph(g1);
  map<AscendString, AscendString> options;
  Session session(options);
  session.AddGraph(1, graph, options);
  std::vector<InputTensorInfo> inputs;
  auto ret = session.BuildGraph(1, inputs);
  ASSERT_NE(ret, SUCCESS);
}

TEST_F(DataFlowGraphTest, Build_Failed_invalid_input_num) {
  mock_handle = (void *)0xffffffff;
  std::map<std::string, std::string> options_runtime;
  ASSERT_EQ(ExecutionRuntime::InitHeterogeneousRuntime(options_runtime), SUCCESS);
  ge::ProcessNodeEngineRegisterar udf_engine_register __attribute__((unused)) (
      PNE_ID_UDF, []() -> ::ge::ProcessNodeEngine * { return new (std::nothrow) ge::UdfProcessNodeEngine(); });
  auto g1 = BuildAbnormalDataFlowGraph("./invalid_pp0_config4.json");
  auto graph = GraphUtilsEx::CreateGraphFromComputeGraph(g1);
  map<AscendString, AscendString> options;
  Session session(options);
  session.AddGraph(1, graph, options);
  std::vector<InputTensorInfo> inputs;
  auto ret = session.BuildGraph(1, inputs);
  ASSERT_NE(ret, SUCCESS);
}

TEST_F(DataFlowGraphTest, Build_Failed_duplicate_func_names) {
  mock_handle = (void *)0xffffffff;
  std::map<std::string, std::string> options_runtime;
  ASSERT_EQ(ExecutionRuntime::InitHeterogeneousRuntime(options_runtime), SUCCESS);
  ge::ProcessNodeEngineRegisterar udf_engine_register __attribute__((unused)) (
      PNE_ID_UDF, []() -> ::ge::ProcessNodeEngine * { return new (std::nothrow) ge::UdfProcessNodeEngine(); });
  auto g1 = BuildAbnormalDataFlowGraph("./invalid_pp0_config5.json");
  auto graph = GraphUtilsEx::CreateGraphFromComputeGraph(g1);
  map<AscendString, AscendString> options;
  Session session(options);
  session.AddGraph(1, graph, options);
  std::vector<InputTensorInfo> inputs;
  auto ret = session.BuildGraph(1, inputs);
  ASSERT_NE(ret, SUCCESS);
}

TEST_F(DataFlowGraphTest, Build_with_cache_in_heterogeneous) {
  mock_handle = (void *)0xffffffff;
  std::map<std::string, std::string> options_runtime;
  ASSERT_EQ(ExecutionRuntime::InitHeterogeneousRuntime(options_runtime), SUCCESS);
  ge::ProcessNodeEngineRegisterar udf_engine_register __attribute__((unused)) (
      PNE_ID_UDF, []() -> ::ge::ProcessNodeEngine * { return new (std::nothrow) ge::UdfProcessNodeEngine(); });
  auto g1 = BuildDataFlowGraph();
  auto graph = GraphUtilsEx::CreateGraphFromComputeGraph(g1);
  map<AscendString, AscendString> session_options = {{"ge.graph_compiler_cache_dir", "./build_cache_dir"}};
  map<AscendString, AscendString> graph_options = {{"ge.graph_key", "data_flow_graph_cache_key1"}};
  std::vector<InputTensorInfo> inputs;
  Session session(session_options);

  static_cast<ExecutionRuntimeMock *>(ExecutionRuntime::GetInstance())->set_host_ = true;
  session.AddGraph(1, graph, graph_options);
  static_cast<ExecutionRuntimeMock *>(ExecutionRuntime::GetInstance())->set_dev_ = true;
  auto ret = session.BuildGraph(1, inputs);
  ASSERT_EQ(ret, SUCCESS);
  auto check_ret = CheckCacheResult("./build_cache_dir", "data_flow_graph_cache_key1", 1);
  EXPECT_EQ(check_ret, true);

  auto g2 = BuildDataFlowGraph();
  auto graph2 = GraphUtilsEx::CreateGraphFromComputeGraph(g2);
  session.AddGraph(2, graph2, graph_options);
  ret = session.BuildGraph(2, inputs);
  ASSERT_EQ(ret, SUCCESS);
  static_cast<ExecutionRuntimeMock *>(ExecutionRuntime::GetInstance())->set_host_ = false;
  static_cast<ExecutionRuntimeMock *>(ExecutionRuntime::GetInstance())->set_dev_ = false;
}

TEST_F(DataFlowGraphTest, Build_with_cache_in_heterogeneous_with_fake_input_err) {
  mock_handle = (void *)0xffffffff;
  std::map<std::string, std::string> options_runtime;
  ASSERT_EQ(ExecutionRuntime::InitHeterogeneousRuntime(options_runtime), SUCCESS);
  ge::ProcessNodeEngineRegisterar udf_engine_register __attribute__((unused)) (
      PNE_ID_UDF, []() -> ::ge::ProcessNodeEngine * { return new (std::nothrow) ge::UdfProcessNodeEngine(); });
  auto g1 = BuildDataFlowGraph();
  auto graph = GraphUtilsEx::CreateGraphFromComputeGraph(g1);
  map<AscendString, AscendString> session_options = {{"ge.graph_compiler_cache_dir", "./build_cache_dir"}};
  map<AscendString, AscendString> graph_options = {{"ge.graph_key", "data_flow_graph_cache_key1"}};
  std::vector<InputTensorInfo> inputs;
  Session session(session_options);

  static_cast<ExecutionRuntimeMock *>(ExecutionRuntime::GetInstance())->set_host_ = true;
  session.AddGraph(1, graph, graph_options);
  static_cast<ExecutionRuntimeMock *>(ExecutionRuntime::GetInstance())->set_dev_ = true;
  auto ret = session.BuildGraph(1, inputs);
  ASSERT_EQ(ret, SUCCESS);
  auto check_ret = CheckCacheResult("./build_cache_dir", "data_flow_graph_cache_key1", 1);
  EXPECT_EQ(check_ret, true);
  ComputeGraphPtr g2 = nullptr;
  {
    DEF_GRAPH(flow_graph) {
      auto data0 = OP_CFG("Data").InCnt(1).OutCnt(1).Attr(ATTR_NAME_INDEX, 0).TensorDesc(FORMAT_ND, DT_INT32, {1, 2, 3});
      auto node0 = OP_CFG("FlowNode").InCnt(1).OutCnt(1).TensorDesc(FORMAT_ND, DT_INT32, {1, 2, 3});
      auto net_output = OP_CFG("NetOutput").InCnt(1).OutCnt(1).TensorDesc(FORMAT_ND, DT_INT32, {1, 2, 3});
      CHAIN(NODE("arg0", data0)->EDGE(0, 0)->NODE("node0", node0)->EDGE(0, 0)->NODE("net_output", net_output));
  };
  g2 = ToComputeGraph(flow_graph);
  (void)(AttrUtils::SetBool(g2, dflow::ATTR_NAME_IS_DATA_FLOW_GRAPH, true), true);
  (void)AttrUtils::SetStr(g2, ATTR_NAME_SESSION_GRAPH_ID, "xxxx");
  }
  auto graph2 = GraphUtilsEx::CreateGraphFromComputeGraph(g2);
  session.AddGraph(2, graph2, graph_options);
  ret = session.BuildGraph(2, inputs);
  ASSERT_EQ(ret, FAILED);
  static_cast<ExecutionRuntimeMock *>(ExecutionRuntime::GetInstance())->set_host_ = false;
  static_cast<ExecutionRuntimeMock *>(ExecutionRuntime::GetInstance())->set_dev_ = false;
}

TEST_F(DataFlowGraphTest, Build_with_builtin_udf) {
  mock_handle = (void *)0xffffffff;
  std::map<std::string, std::string> options_runtime;
  ASSERT_EQ(ExecutionRuntime::InitHeterogeneousRuntime(options_runtime), SUCCESS);
  ge::ProcessNodeEngineRegisterar udf_engine_register __attribute__((unused)) (
      PNE_ID_UDF, []() -> ::ge::ProcessNodeEngine * { return new (std::nothrow) ge::UdfProcessNodeEngine(); });
  auto graph = BuildDataFlowGraphWithBuiltinUdf("with_builtin_udf");
  map<AscendString, AscendString> session_options = {};
  map<AscendString, AscendString> graph_options = {};
  std::vector<InputTensorInfo> inputs;
  Session session(session_options);
  session.AddGraph(1, graph, graph_options);
  auto ret = session.BuildGraph(1, inputs);
  ASSERT_EQ(ret, SUCCESS);
}

TEST_F(DataFlowGraphTest, Build_with_deploy_info) {
  constexpr const char *file_name = "./st_data_flow_deploy_info.json";
  std::ofstream json_file(file_name);
  std::string content = R"(
      {
        "deploy_info": [
          {
            "flow_node_name":"node0",
            "logic_device_id":"0:0:-1:0"
          },
          {
            "flow_node_name":"node1",
            "logic_device_id":"0:0:1:0,0:0:1:1"
          },
          {
            "flow_node_name":"node2",
            "logic_device_id":"0:0:0:0"
          }
        ]
      })";
  json_file << content << std::endl;
  json_file.close();

  mock_handle = (void *)0xffffffff;
  std::map<std::string, std::string> options_runtime;
  ASSERT_EQ(ExecutionRuntime::InitHeterogeneousRuntime(options_runtime), SUCCESS);
  ge::ProcessNodeEngineRegisterar udf_engine_register __attribute__((unused)) (
      PNE_ID_UDF, []() -> ::ge::ProcessNodeEngine * { return new (std::nothrow) ge::UdfProcessNodeEngine(); });
  auto g1 = BuildDataFlowGraphWithOneUDF();
  auto graph = GraphUtilsEx::CreateGraphFromComputeGraph(g1);
  map<AscendString, AscendString> session_options = {};
  map<AscendString, AscendString> graph_options = {{"ge.experiment.data_flow_deploy_info_path", file_name}};
  std::vector<InputTensorInfo> inputs;
  Session session(session_options);
  session.AddGraph(1, graph, graph_options);
  auto ret = session.BuildGraph(1, inputs);
  ASSERT_EQ(ret, SUCCESS);
  remove(file_name);
}

TEST_F(DataFlowGraphTest, Build_with_cache_and_deploy_info) {
  constexpr const char *file_name = "./st_data_flow_deploy_info.json";
  std::ofstream json_file(file_name);
  std::string content = R"(
      {
        "deploy_info": [
          {
            "flow_node_name":"node0",
            "logic_device_id":"0:0:-1:0"
          },
          {
            "flow_node_name":"node1",
            "logic_device_id":"0:0:1:0,0:0:1:1"
          },
          {
            "flow_node_name":"node2",
            "logic_device_id":"0:0:0:0"
          }
        ]
      })";
  json_file << content << std::endl;
  json_file.close();

  mock_handle = (void *)0xffffffff;
  std::map<std::string, std::string> options_runtime;
  ASSERT_EQ(ExecutionRuntime::InitHeterogeneousRuntime(options_runtime), SUCCESS);
  ge::ProcessNodeEngineRegisterar udf_engine_register __attribute__((unused)) (
      PNE_ID_UDF, []() -> ::ge::ProcessNodeEngine * { return new (std::nothrow) ge::UdfProcessNodeEngine(); });
  auto g1 = BuildDataFlowGraphWithOneUDF();
  auto graph = GraphUtilsEx::CreateGraphFromComputeGraph(g1);
  map<AscendString, AscendString> session_options = {{"ge.graph_compiler_cache_dir", "./build_cache_dir"}};
  map<AscendString, AscendString> graph_options = {{"ge.graph_key", "data_flow_graph_cache_key1"},
                                                   {"ge.experiment.data_flow_deploy_info_path", file_name}};
  std::vector<InputTensorInfo> inputs;
  Session session(session_options);
  session.AddGraph(1, graph, graph_options);
  auto ret = session.BuildGraph(1, inputs);
  ASSERT_EQ(ret, SUCCESS);
  auto check_ret = CheckCacheResult("./build_cache_dir", "data_flow_graph_cache_key1", 1);
  EXPECT_EQ(check_ret, true);

  auto g2 = BuildDataFlowGraphWithOneUDF();
  auto graph2 = GraphUtilsEx::CreateGraphFromComputeGraph(g2);
  session.AddGraph(2, graph2, graph_options);
  ret = session.BuildGraph(2, inputs);
  ASSERT_EQ(ret, SUCCESS);
  remove(file_name);
}

TEST_F(DataFlowGraphTest, Build_with_manual_cache) {
  constexpr const char *file_name = "./st_data_flow_deploy_info.json";
  std::ofstream json_file(file_name);
  std::string content = R"(
      {
        "deploy_info": [
          {
            "flow_node_name":"node0",
            "logic_device_id":"0:0:-1:0"
          },
          {
            "flow_node_name":"node1",
            "logic_device_id":"0:0:1:0,0:0:1:1"
          },
          {
            "flow_node_name":"node2",
            "logic_device_id":"0:0:0:0"
          }
        ]
      })";
  json_file << content << std::endl;
  json_file.close();

  mock_handle = (void *)0xffffffff;
  std::map<std::string, std::string> options_runtime;
  ASSERT_EQ(ExecutionRuntime::InitHeterogeneousRuntime(options_runtime), SUCCESS);
  ge::ProcessNodeEngineRegisterar udf_engine_register __attribute__((unused)) (
      PNE_ID_UDF, []() -> ::ge::ProcessNodeEngine * { return new (std::nothrow) ge::UdfProcessNodeEngine(); });
  auto g1 = BuildDataFlowGraphWithOneUDF();
  auto graph = GraphUtilsEx::CreateGraphFromComputeGraph(g1);
  map<AscendString, AscendString> session_options = {{"ge.graph_compiler_cache_dir", "./build_cache_dir"}};
  map<AscendString, AscendString> graph_options = {{"ge.graph_key", "data_flow_graph_cache_key1"},
                                                   {"ge.experiment.data_flow_deploy_info_path", file_name}};

  PrepareForCacheConfig(true, true);
  std::vector<InputTensorInfo> inputs;
  Session session(session_options);
  session.AddGraph(1, graph, graph_options);
  auto ret = session.BuildGraph(1, inputs);
  ASSERT_EQ(ret, SUCCESS);
  auto check_ret = CheckCacheResult("./build_cache_dir", "data_flow_graph_cache_key1", 1);
  EXPECT_EQ(check_ret, false);

  auto g2 = BuildDataFlowGraphWithOneUDF();
  auto graph2 = GraphUtilsEx::CreateGraphFromComputeGraph(g2);
  session.AddGraph(2, graph2, graph_options);
  ret = session.BuildGraph(2, inputs);
  ASSERT_EQ(ret, SUCCESS);
  remove(file_name);
  RemoveCacheConfig();
}

TEST_F(DataFlowGraphTest, Build_with_deploy_info_format_error) {
  constexpr const char *file_name = "./st_data_flow_deploy_info.json";
  std::ofstream json_file(file_name);
  std::string content = R"(
      {
        "batch_deploy_info": [
          {
            "flow_node_list":["node0"],
            "logic_device_list":"0:1:0:-1"
          },
          {
            "flow_node_list":["node1"],
            "logic_device_list":"0:0:1:0,0:0:1:1"
          },
          {
            "flow_node_list":["node2"],
            "logic_device_list":"0:0:0:0"
          }
        ]
      })";
  json_file << content << std::endl;
  json_file.close();

  mock_handle = (void *)0xffffffff;
  std::map<std::string, std::string> options_runtime;
  ASSERT_EQ(ExecutionRuntime::InitHeterogeneousRuntime(options_runtime), SUCCESS);
  ge::ProcessNodeEngineRegisterar udf_engine_register __attribute__((unused)) (
      PNE_ID_UDF, []() -> ::ge::ProcessNodeEngine * { return new (std::nothrow) ge::UdfProcessNodeEngine(); });
  auto g1 = BuildDataFlowGraphWithOneUDF();
  auto graph = GraphUtilsEx::CreateGraphFromComputeGraph(g1);
  map<AscendString, AscendString> session_options = {};
  map<AscendString, AscendString> graph_options = {{"ge.experiment.data_flow_deploy_info_path", file_name}};
  std::vector<InputTensorInfo> inputs;
  Session session(session_options);
  session.AddGraph(1, graph, graph_options);
  auto ret = session.BuildGraph(1, inputs);
  ASSERT_NE(ret, SUCCESS);
  remove(file_name);
}

TEST_F(DataFlowGraphTest, Build_with_deploy_info_ascend_format_error) {
  constexpr const char *file_name = "./st_data_flow_deploy_info.json";
  std::ofstream json_file(file_name);
  std::string content = R"(
      {
        "batch_deploy_info": [
          {
            "flow_node_list":["node0"],
            "logic_device_list":"0:0:-1:0"
          },
          {
            "flow_node_list":["node1"],
            "logic_device_list":"0:0:1:0,0:aa:1:1"
          },
          {
            "flow_node_list":["node2"],
            "logic_device_list":"0:0:0:0"
          }
        ]
      })";
  json_file << content << std::endl;
  json_file.close();

  mock_handle = (void *)0xffffffff;
  std::map<std::string, std::string> options_runtime;
  ASSERT_EQ(ExecutionRuntime::InitHeterogeneousRuntime(options_runtime), SUCCESS);
  ge::ProcessNodeEngineRegisterar udf_engine_register __attribute__((unused)) (
      PNE_ID_UDF, []() -> ::ge::ProcessNodeEngine * { return new (std::nothrow) ge::UdfProcessNodeEngine(); });
  auto g1 = BuildDataFlowGraphWithOneUDF();
  auto graph = GraphUtilsEx::CreateGraphFromComputeGraph(g1);
  map<AscendString, AscendString> session_options = {};
  map<AscendString, AscendString> graph_options = {{"ge.experiment.data_flow_deploy_info_path", file_name}};
  std::vector<InputTensorInfo> inputs;
  Session session(session_options);
  session.AddGraph(1, graph, graph_options);
  auto ret = session.BuildGraph(1, inputs);
  ASSERT_NE(ret, SUCCESS);
  remove(file_name);
}

TEST_F(DataFlowGraphTest, Build_with_deploy_info_range_format_error) {
  constexpr const char *file_name = "./st_data_flow_deploy_info.json";
  std::ofstream json_file(file_name);
  std::string content = R"(
      {
        "batch_deploy_info": [
          {
            "flow_node_list":["node0"],
            "logic_device_list":"0:0:-1:0"
          },
          {
            "flow_node_list":["node1"],
            "logic_device_list":"0:0:1:0,0:0:1~2~3:1"
          },
          {
            "flow_node_list":["node2"],
            "logic_device_list":"0:0:0:0"
          }
        ]
      })";
  json_file << content << std::endl;
  json_file.close();

  mock_handle = (void *)0xffffffff;
  std::map<std::string, std::string> options_runtime;
  ASSERT_EQ(ExecutionRuntime::InitHeterogeneousRuntime(options_runtime), SUCCESS);
  ge::ProcessNodeEngineRegisterar udf_engine_register __attribute__((unused)) (
      PNE_ID_UDF, []() -> ::ge::ProcessNodeEngine * { return new (std::nothrow) ge::UdfProcessNodeEngine(); });
  auto g1 = BuildDataFlowGraphWithOneUDF();
  auto graph = GraphUtilsEx::CreateGraphFromComputeGraph(g1);
  map<AscendString, AscendString> session_options = {};
  map<AscendString, AscendString> graph_options = {{"ge.experiment.data_flow_deploy_info_path", file_name}};
  std::vector<InputTensorInfo> inputs;
  Session session(session_options);
  session.AddGraph(1, graph, graph_options);
  auto ret = session.BuildGraph(1, inputs);
  ASSERT_NE(ret, SUCCESS);
  remove(file_name);
}

TEST_F(DataFlowGraphTest, Build_with_batch_deploy_info) {
  constexpr const char *file_name = "./st_data_flow_deploy_info.json";
  std::ofstream json_file(file_name);
  std::string content = R"(
      {
        "batch_deploy_info": [
          {
            "flow_node_list":["node0"],
            "logic_device_list":"0:0:-1:0"
          },
          {
            "flow_node_list":["node1"],
            "logic_device_list":"0:0:1:0~1,0:0:1"
          },
          {
            "flow_node_list":["node2"],
            "logic_device_list":"0:0:0:0"
          }
        ]
      })";
  json_file << content << std::endl;
  json_file.close();

  mock_handle = (void *)0xffffffff;
  std::map<std::string, std::string> options_runtime;
  ASSERT_EQ(ExecutionRuntime::InitHeterogeneousRuntime(options_runtime), SUCCESS);
  ge::ProcessNodeEngineRegisterar udf_engine_register __attribute__((unused)) (
      PNE_ID_UDF, []() -> ::ge::ProcessNodeEngine * { return new (std::nothrow) ge::UdfProcessNodeEngine(); });
  auto g1 = BuildDataFlowGraphWithoutUDFNodes();
  auto graph = GraphUtilsEx::CreateGraphFromComputeGraph(g1);
  map<AscendString, AscendString> session_options = {};
  map<AscendString, AscendString> graph_options = {{"ge.experiment.data_flow_deploy_info_path", file_name}};
  std::vector<InputTensorInfo> inputs;
  Session session(session_options);
  session.AddGraph(1, graph, graph_options);
  auto ret = session.BuildGraph(1, inputs);
  ASSERT_EQ(ret, SUCCESS);
  remove(file_name);
}

TEST_F(DataFlowGraphTest, Build_with_inputshape_success) {
  remove("./pp1_config.json");
  std::string pp_config_file = "./pp1_config.json";
  {
      nlohmann::json pp1_cfg_json = {{"inputs_tensor_desc",
                                      {{{"shape", {1, 2, 3}}, {"data_type", "DT_INT32"}, {"format", "ND"}},
                                       {{"shape", {1, 2, 3}}, {"data_type", "DT_INT32"}}}},
                                       {"build_options", {{"ge.inputShape", "1~3,2,1~6;1~3,2~3,3"}}}};
    std::ofstream json_file(pp_config_file);
    json_file << pp1_cfg_json << std::endl;
  }
  auto g1 = BuildDataFlowGraphWithoutUDFNodes();
  mock_handle = (void *)0xffffffff;
  std::map<std::string, std::string> options_runtime;
  ASSERT_EQ(ExecutionRuntime::InitHeterogeneousRuntime(options_runtime), SUCCESS);
  ge::ProcessNodeEngineRegisterar udf_engine_register __attribute__((unused)) (
      PNE_ID_UDF, []() -> ::ge::ProcessNodeEngine * { return new (std::nothrow) ge::UdfProcessNodeEngine(); });
  auto graph = GraphUtilsEx::CreateGraphFromComputeGraph(g1);
  map<AscendString, AscendString> session_options = {};
  map<AscendString, AscendString> graph_options = {};
  std::vector<InputTensorInfo> inputs;
  Session session(session_options);
  session.AddGraph(1, graph, graph_options);
  auto ret = session.BuildGraph(1, inputs);
  ASSERT_EQ(ret, SUCCESS);
}

TEST_F(DataFlowGraphTest, Build_with_inputshape_and_name_success) {
  remove("./pp1_config.json");
  std::string pp_config_file = "./pp1_config.json";
  {
      nlohmann::json pp1_cfg_json = {{"inputs_tensor_desc",
                                      {{{"shape", {1, 2, 3}}, {"data_type", "DT_INT32"}, {"format", "ND"}},
                                       {{"shape", {1, 2, 3}}, {"data_type", "DT_INT32"}}}},
                                       {"build_options", {{"ge.inputShape", "data0:1~3,2,4~10;data1:2~3,2~3,3"}}}};
    std::ofstream json_file(pp_config_file);
    json_file << pp1_cfg_json << std::endl;
  }
  mock_handle = (void *)0xffffffff;
  std::map<std::string, std::string> options_runtime;
  ASSERT_EQ(ExecutionRuntime::InitHeterogeneousRuntime(options_runtime), SUCCESS);
  ge::ProcessNodeEngineRegisterar udf_engine_register __attribute__((unused)) (
      PNE_ID_UDF, []() -> ::ge::ProcessNodeEngine * { return new (std::nothrow) ge::UdfProcessNodeEngine(); });
  auto g1 = BuildDataFlowGraphWithoutUDFNodes();
  auto graph = GraphUtilsEx::CreateGraphFromComputeGraph(g1);
  map<AscendString, AscendString> session_options = {};
  map<AscendString, AscendString> graph_options = {{"ge.inputShape", "data0:1~3,2,1~10;data1:1~3,2~3,3"}};
  std::vector<InputTensorInfo> inputs;
  Session session(session_options);
  session.AddGraph(1, graph, graph_options);
  auto ret = session.BuildGraph(1, inputs);
  ASSERT_EQ(ret, FAILED);
}

TEST_F(DataFlowGraphTest, Build_with_inputshape_and_name_failed_lack_input) {
  remove("./pp1_config.json");
  std::string pp_config_file = "./pp1_config.json";
  {
      nlohmann::json pp1_cfg_json = {{"inputs_tensor_desc",
                                      {{{"shape", {1, 2, 3}}, {"data_type", "DT_INT32"}, {"format", "ND"}},
                                       {{"shape", {1, 2, 3}}, {"data_type", "DT_INT32"}}}},
                                       {"build_options", {{"ge.inputShape", "data3:1~3,2,4~10;data1:2~3,2~3,3"}}}};
    std::ofstream json_file(pp_config_file);
    json_file << pp1_cfg_json << std::endl;
  }
  mock_handle = (void *)0xffffffff;
  std::map<std::string, std::string> options_runtime;
  ASSERT_EQ(ExecutionRuntime::InitHeterogeneousRuntime(options_runtime), SUCCESS);
  ge::ProcessNodeEngineRegisterar udf_engine_register __attribute__((unused)) (
      PNE_ID_UDF, []() -> ::ge::ProcessNodeEngine * { return new (std::nothrow) ge::UdfProcessNodeEngine(); });
  auto g1 = BuildDataFlowGraphWithoutUDFNodes();
  auto graph = GraphUtilsEx::CreateGraphFromComputeGraph(g1);
  map<AscendString, AscendString> session_options = {};
  map<AscendString, AscendString> graph_options = {{"ge.inputShape", "data3:1~3,2,4~10;data1:2~3,2~3,3"}};
  std::vector<InputTensorInfo> inputs;
  Session session(session_options);
  session.AddGraph(1, graph, graph_options);
  auto ret = session.BuildGraph(1, inputs);
  ASSERT_EQ(ret, FAILED);
}

TEST_F(DataFlowGraphTest, Build_with_inputshape_and_name_failed_error_config) {
  remove("./pp1_config.json");
  std::string pp_config_file = "./pp1_config.json";
  {
      nlohmann::json pp1_cfg_json = {{"inputs_tensor_desc",
                                      {{{"shape", {1, 2, 3}}, {"data_type", "DT_INT32"}, {"format", "ND"}},
                                       {{"shape", {1, 2, 3}}, {"data_type", "DT_INT32"}}}},
                                       {"build_options", {{"ge.inputShape", "data0:1~,2,4~10;data1:2~3,2~3,3"}}}};
    std::ofstream json_file(pp_config_file);
    json_file << pp1_cfg_json << std::endl;
  }
  mock_handle = (void *)0xffffffff;
  std::map<std::string, std::string> options_runtime;
  ASSERT_EQ(ExecutionRuntime::InitHeterogeneousRuntime(options_runtime), SUCCESS);
  ge::ProcessNodeEngineRegisterar udf_engine_register __attribute__((unused)) (
      PNE_ID_UDF, []() -> ::ge::ProcessNodeEngine * { return new (std::nothrow) ge::UdfProcessNodeEngine(); });
  auto g1 = BuildDataFlowGraphWithoutUDFNodes();
  auto graph = GraphUtilsEx::CreateGraphFromComputeGraph(g1);
  map<AscendString, AscendString> session_options = {};
  map<AscendString, AscendString> graph_options = {{"ge.inputShape", "data0:1~,2,4~10;data1:2~3,2~3,3"}};
  std::vector<InputTensorInfo> inputs;
  Session session(session_options);
  session.AddGraph(1, graph, graph_options);
  auto ret = session.BuildGraph(1, inputs);
  ASSERT_EQ(ret, FAILED);
}

TEST_F(DataFlowGraphTest, Build_with_shape_range_success) {
  remove("./pp1_config.json");
  std::string pp_config_file = "./pp1_config.json";
  {
      nlohmann::json pp1_cfg_json = {{"inputs_tensor_desc",
                                      {{{"shape", {1, 2, 3}}, {"data_type", "DT_INT32"}, {"format", "ND"}},
                                       {{"shape", {1, 2, 3}}, {"data_type", "DT_INT32"}}}},
                                       {"build_options", {{"ge.exec.dynamicGraphExecuteMode", "dynamic_execute"},
                                                   {"ge.exec.dataInputsShapeRange", "[1,2,2~3],[1,2,2~3]"}}}};
    std::ofstream json_file(pp_config_file);
    json_file << pp1_cfg_json << std::endl;
  }
  mock_handle = (void *)0xffffffff;
  std::map<std::string, std::string> options_runtime;
  ASSERT_EQ(ExecutionRuntime::InitHeterogeneousRuntime(options_runtime), SUCCESS);
  ge::ProcessNodeEngineRegisterar udf_engine_register __attribute__((unused)) (
      PNE_ID_UDF, []() -> ::ge::ProcessNodeEngine * { return new (std::nothrow) ge::UdfProcessNodeEngine(); });
  auto g1 = BuildDataFlowGraphWithoutUDFNodes();
  auto graph = GraphUtilsEx::CreateGraphFromComputeGraph(g1);
  map<AscendString, AscendString> session_options = {};
  map<AscendString, AscendString> graph_options = {};
  std::vector<InputTensorInfo> inputs;
  Session session(session_options);
  session.AddGraph(1, graph, graph_options);
  auto ret = session.BuildGraph(1, inputs);
  ASSERT_EQ(ret, SUCCESS);
}

TEST_F(DataFlowGraphTest, Build_host_udf_call_nn_with_deploy_info) {
  constexpr const char *file_name = "./st_data_flow_deploy_info.json";
  std::ofstream json_file(file_name);
  std::string content = R"(
      {
        "batch_deploy_info": [
          {
            "flow_node_list":["node0", "node2"],
            "logic_device_list":"0:0:-1:0"
          },
          {
            "flow_node_list":["node1"],
            "logic_device_list":"0:0:0:1"
          }
        ]
      })";
  json_file << content << std::endl;
  json_file.close();

  mock_handle = (void *)0xffffffff;
  std::map<std::string, std::string> options_runtime;
  ASSERT_EQ(ExecutionRuntime::InitHeterogeneousRuntime(options_runtime), SUCCESS);
  ge::ProcessNodeEngineRegisterar udf_engine_register __attribute__((unused)) (
      PNE_ID_UDF, []() -> ::ge::ProcessNodeEngine * { return new (std::nothrow) ge::UdfProcessNodeEngine(); });
  auto graph = BuildDataFlowGraphWithHostUdfCallNn("host_call_nn");
  // todo use interface to set catch exception
  const bool exception_catch = true;
  auto compute_graph = GraphUtilsEx::GetComputeGraph(graph);
  AttrUtils::SetBool(compute_graph, "_enable_exception_catch", exception_catch);

  map<AscendString, AscendString> session_options = {};
  map<AscendString, AscendString> graph_options = {{"ge.experiment.data_flow_deploy_info_path", file_name}};
  std::vector<InputTensorInfo> inputs;
  Session session(session_options);
  session.AddGraph(1, graph, graph_options);
  auto ret = session.BuildGraph(1, inputs);
  ASSERT_EQ(ret, SUCCESS);
  remove(file_name);
}

TEST_F(DataFlowGraphTest, Build_deploy_info_not_all) {
  constexpr const char *file_name = "./st_data_flow_deploy_info.json";
  std::ofstream json_file(file_name);
  std::string content = R"(
      {
        "batch_deploy_info": [
          {
            "flow_node_list":["node0"],
            "logic_device_list":"0:0:-1:0"
          },
          {
            "flow_node_list":["node2"],
            "logic_device_list":"0:0:0:1"
          }
        ]
      })";
  json_file << content << std::endl;
  json_file.close();

  mock_handle = (void *)0xffffffff;
  std::map<std::string, std::string> options_runtime;
  ASSERT_EQ(ExecutionRuntime::InitHeterogeneousRuntime(options_runtime), SUCCESS);
  ge::ProcessNodeEngineRegisterar udf_engine_register __attribute__((unused)) (
      PNE_ID_UDF, []() -> ::ge::ProcessNodeEngine * { return new (std::nothrow) ge::UdfProcessNodeEngine(); });
  auto graph = BuildDataFlowGraphWithHostUdfCallNn("host_call_nn");
  map<AscendString, AscendString> session_options = {};
  map<AscendString, AscendString> graph_options = {{"ge.experiment.data_flow_deploy_info_path", file_name}};
  std::vector<InputTensorInfo> inputs;
  Session session(session_options);
  session.AddGraph(1, graph, graph_options);
  auto ret = session.BuildGraph(1, inputs);
  ASSERT_NE(ret, SUCCESS);
  remove(file_name);
}

TEST_F(DataFlowGraphTest, Build_with_deploy_info_repeat_config) {
  constexpr const char *file_name = "./st_data_flow_deploy_info.json";
  std::ofstream json_file(file_name);
  std::string content = R"(
      {
        "deploy_info": [
          {
            "flow_node_name":"node0",
            "logic_device_id":"0:0:-1:0"
          },
          {
            "flow_node_name":"node1",
            "logic_device_id":"0:0:1:0,0:0:1:1"
          },
          {
            "flow_node_name":"node1",
            "logic_device_id":"0:0:0:0"
          }
        ]
      })";
  json_file << content << std::endl;
  json_file.close();

  mock_handle = (void *)0xffffffff;
  std::map<std::string, std::string> options_runtime;
  ASSERT_EQ(ExecutionRuntime::InitHeterogeneousRuntime(options_runtime), SUCCESS);
  ge::ProcessNodeEngineRegisterar udf_engine_register __attribute__((unused)) (
      PNE_ID_UDF, []() -> ::ge::ProcessNodeEngine * { return new (std::nothrow) ge::UdfProcessNodeEngine(); });
  auto g1 = BuildDataFlowGraphWithOneUDF();
  auto graph = GraphUtilsEx::CreateGraphFromComputeGraph(g1);
  map<AscendString, AscendString> session_options = {};
  map<AscendString, AscendString> graph_options = {{"ge.experiment.data_flow_deploy_info_path", file_name}};
  std::vector<InputTensorInfo> inputs;
  Session session(session_options);
  session.AddGraph(1, graph, graph_options);
  auto ret = session.BuildGraph(1, inputs);
  ASSERT_NE(ret, SUCCESS);
  remove(file_name);
}

TEST_F(DataFlowGraphTest, Build_with_batch_deploy_info_repeat_config) {
  constexpr const char *file_name = "./st_data_flow_deploy_info.json";
  std::ofstream json_file(file_name);
  std::string content = R"(
      {
        "batch_deploy_info": [
          {
            "flow_node_list":["node0"],
            "logic_device_list":"0:0:-1:0"
          },
          {
            "flow_node_list":["node1"],
            "logic_device_list":"0:0:1:0~1,0:0:1"
          },
          {
            "flow_node_list":["node1", "node2"],
            "logic_device_list":"0:0:0:0"
          }
        ]
      })";
  json_file << content << std::endl;
  json_file.close();

  mock_handle = (void *)0xffffffff;
  std::map<std::string, std::string> options_runtime;
  ASSERT_EQ(ExecutionRuntime::InitHeterogeneousRuntime(options_runtime), SUCCESS);
  ge::ProcessNodeEngineRegisterar udf_engine_register __attribute__((unused)) (
      PNE_ID_UDF, []() -> ::ge::ProcessNodeEngine * { return new (std::nothrow) ge::UdfProcessNodeEngine(); });
  auto g1 = BuildDataFlowGraphWithOneUDF();
  auto graph = GraphUtilsEx::CreateGraphFromComputeGraph(g1);
  map<AscendString, AscendString> session_options = {};
  map<AscendString, AscendString> graph_options = {{"ge.experiment.data_flow_deploy_info_path", file_name}};
  std::vector<InputTensorInfo> inputs;
  Session session(session_options);
  session.AddGraph(1, graph, graph_options);
  auto ret = session.BuildGraph(1, inputs);
  ASSERT_NE(ret, SUCCESS);
  remove(file_name);
}

TEST_F(DataFlowGraphTest, Build_with_both_deploy_info) {
  constexpr const char *file_name = "./st_data_flow_deploy_info.json";
  std::ofstream json_file(file_name);
  std::string content = R"(
      {
        "deploy_info": [
          {
            "flow_node_name":"node0",
            "logic_device_id":"0:0:-1:0"
          }
        ],
        "batch_deploy_info": [
          {
            "flow_node_list":["node1", "node2"],
            "logic_device_list":"0:0:0:0~1,0:0:2~4:0~1"
          }
        ]
      })";
  json_file << content << std::endl;
  json_file.close();

  mock_handle = (void *)0xffffffff;
  std::map<std::string, std::string> options_runtime;
  ASSERT_EQ(ExecutionRuntime::InitHeterogeneousRuntime(options_runtime), SUCCESS);
  ge::ProcessNodeEngineRegisterar udf_engine_register __attribute__((unused)) (
      PNE_ID_UDF, []() -> ::ge::ProcessNodeEngine * { return new (std::nothrow) ge::UdfProcessNodeEngine(); });
  auto g1 = BuildDataFlowGraphWithOneUDF();
  auto graph = GraphUtilsEx::CreateGraphFromComputeGraph(g1);
  map<AscendString, AscendString> session_options = {};
  map<AscendString, AscendString> graph_options = {{"ge.experiment.data_flow_deploy_info_path", file_name}};
  std::vector<InputTensorInfo> inputs;
  Session session(session_options);
  session.AddGraph(1, graph, graph_options);
  auto ret = session.BuildGraph(1, inputs);
  ASSERT_EQ(ret, SUCCESS);
  remove(file_name);
}

TEST_F(DataFlowGraphTest, Build_with_batch_deploy_info_start_over_end) {
  constexpr const char *file_name = "./st_data_flow_deploy_info.json";
  std::ofstream json_file(file_name);
  std::string content = R"(
      {
        "batch_deploy_info": [
          {
            "flow_node_list":["node1", "node2"],
            "logic_device_list":"0:0:0:0~1,0:0:4~2:0~1"
          }
        ]
      })";
  json_file << content << std::endl;
  json_file.close();

  mock_handle = (void *)0xffffffff;
  std::map<std::string, std::string> options_runtime;
  ASSERT_EQ(ExecutionRuntime::InitHeterogeneousRuntime(options_runtime), SUCCESS);
  ge::ProcessNodeEngineRegisterar udf_engine_register __attribute__((unused)) (
      PNE_ID_UDF, []() -> ::ge::ProcessNodeEngine * { return new (std::nothrow) ge::UdfProcessNodeEngine(); });
  auto g1 = BuildDataFlowGraphWithoutUDFNodes();
  auto graph = GraphUtilsEx::CreateGraphFromComputeGraph(g1);
  map<AscendString, AscendString> session_options = {};
  map<AscendString, AscendString> graph_options = {{"ge.experiment.data_flow_deploy_info_path", file_name}};
  std::vector<InputTensorInfo> inputs;
  Session session(session_options);
  session.AddGraph(1, graph, graph_options);
  auto ret = session.BuildGraph(1, inputs);
  ASSERT_NE(ret, SUCCESS);
  remove(file_name);
}

TEST_F(DataFlowGraphTest, Build_with_batch_deploy_info_end_out_range) {
  constexpr const char *file_name = "./st_data_flow_deploy_info.json";
  std::ofstream json_file(file_name);
  std::string content = R"(
      {
        "batch_deploy_info": [
          {
            "flow_node_list":["node1", "node2"],
            "logic_device_list":"0:0:0~1,0:4~222222222:0~1"
          }
        ]
      })";
  json_file << content << std::endl;
  json_file.close();

  mock_handle = (void *)0xffffffff;
  std::map<std::string, std::string> options_runtime;
  ASSERT_EQ(ExecutionRuntime::InitHeterogeneousRuntime(options_runtime), SUCCESS);
  ge::ProcessNodeEngineRegisterar udf_engine_register __attribute__((unused)) (
      PNE_ID_UDF, []() -> ::ge::ProcessNodeEngine * { return new (std::nothrow) ge::UdfProcessNodeEngine(); });
  auto g1 = BuildDataFlowGraphWithoutUDFNodes();
  auto graph = GraphUtilsEx::CreateGraphFromComputeGraph(g1);
  map<AscendString, AscendString> session_options = {};
  map<AscendString, AscendString> graph_options = {{"ge.experiment.data_flow_deploy_info_path", file_name}};
  std::vector<InputTensorInfo> inputs;
  Session session(session_options);
  session.AddGraph(1, graph, graph_options);
  auto ret = session.BuildGraph(1, inputs);
  ASSERT_NE(ret, SUCCESS);
  remove(file_name);
}

TEST_F(DataFlowGraphTest, Build_with_both_deploy_info_repeat_config) {
  constexpr const char *file_name = "./st_data_flow_deploy_info.json";
  std::ofstream json_file(file_name);
  std::string content = R"(
      {
        "deploy_info": [
          {
            "flow_node_name":"node0",
            "logic_device_id":"0:0:-1:0"
          }
        ],
        "batch_deploy_info": [
          {
            "flow_node_list":["node0", "node1", "node2"],
            "logic_device_list":"0:0:0:0~1,0:0:2~4:0~1"
          }
        ]
      })";
  json_file << content << std::endl;
  json_file.close();

  mock_handle = (void *)0xffffffff;
  std::map<std::string, std::string> options_runtime;
  ASSERT_EQ(ExecutionRuntime::InitHeterogeneousRuntime(options_runtime), SUCCESS);
  ge::ProcessNodeEngineRegisterar udf_engine_register __attribute__((unused)) (
      PNE_ID_UDF, []() -> ::ge::ProcessNodeEngine * { return new (std::nothrow) ge::UdfProcessNodeEngine(); });
  auto g1 = BuildDataFlowGraphWithOneUDF();
  auto graph = GraphUtilsEx::CreateGraphFromComputeGraph(g1);
  map<AscendString, AscendString> session_options = {};
  map<AscendString, AscendString> graph_options = {{"ge.experiment.data_flow_deploy_info_path", file_name}};
  std::vector<InputTensorInfo> inputs;
  Session session(session_options);
  session.AddGraph(1, graph, graph_options);
  auto ret = session.BuildGraph(1, inputs);
  ASSERT_NE(ret, SUCCESS);
  remove(file_name);
}

TEST_F(DataFlowGraphTest, FAILED_InvokeKeysRepeat) {
  mock_handle = (void *)0xffffffff;
  std::map<std::string, std::string> options_runtime;
  ASSERT_EQ(ExecutionRuntime::InitHeterogeneousRuntime(options_runtime), SUCCESS);
  ge::ProcessNodeEngineRegisterar udf_engine_register __attribute__((unused)) (
      PNE_ID_UDF, []() -> ::ge::ProcessNodeEngine * { return new (std::nothrow) ge::UdfProcessNodeEngine(); });
  auto graph = BuildDataFlowGraphInvokeKeyRepeat("repeat_invoke_keys");
  map<AscendString, AscendString> options;
  Session session(options);
  session.AddGraph(1, graph, options);
  std::vector<InputTensorInfo> inputs;
  auto ret = session.BuildGraph(1, inputs);
  ASSERT_NE(ret, SUCCESS);
}

TEST_F(DataFlowGraphTest, Build_with_deploy_info_with_head_node) {
  constexpr const char *file_name = "./st_data_flow_deploy_info.json";
  std::ofstream json_file(file_name);
  std::string content = R"(
      {
        "deploy_info": [
          {
            "flow_node_name":"node0",
            "logic_device_id":"0:0:-1:0"
          },
          {
            "flow_node_name":"node1",
            "logic_device_id":"0:0:1:0,0:0:1:1"
          }
        ]
      })";
  json_file << content << std::endl;
  json_file.close();

  mock_handle = (void *)0xffffffff;
  std::map<std::string, std::string> options_runtime;
  ASSERT_EQ(ExecutionRuntime::InitHeterogeneousRuntime(options_runtime), SUCCESS);
  ge::ProcessNodeEngineRegisterar udf_engine_register __attribute__((unused)) (
      PNE_ID_UDF, []() -> ::ge::ProcessNodeEngine * { return new (std::nothrow) ge::UdfProcessNodeEngine(); });
  auto graph = BuildDataFlowGraphWithHostUdf("test_host_udf");
  map<AscendString, AscendString> session_options = {};
  map<AscendString, AscendString> graph_options = {{"ge.experiment.data_flow_deploy_info_path", file_name}};
  std::vector<InputTensorInfo> inputs;
  Session session(session_options);
  session.AddGraph(1, graph, graph_options);
  auto ret = session.BuildGraph(1, inputs);
  ASSERT_EQ(ret, SUCCESS);
  remove(file_name);
}

TEST_F(DataFlowGraphTest, Build_with_cache_exception_without_align_attrs) {
  constexpr const char *file_name = "./st_data_flow_deploy_info.json";
  std::ofstream json_file(file_name);
  std::string content = R"(
      {
        "deploy_info": [
          {
            "flow_node_name":"node0",
            "logic_device_id":"0:0:-1:0"
          },
          {
            "flow_node_name":"node1",
            "logic_device_id":"0:0:1:0,0:0:1:1"
          }
        ]
      })";
  json_file << content << std::endl;
  json_file.close();

  mock_handle = (void *)0xffffffff;
  std::map<std::string, std::string> options_runtime;
  ASSERT_EQ(ExecutionRuntime::InitHeterogeneousRuntime(options_runtime), SUCCESS);
  ge::ProcessNodeEngineRegisterar udf_engine_register __attribute__((unused)) (
      PNE_ID_UDF, []() -> ::ge::ProcessNodeEngine * { return new (std::nothrow) ge::UdfProcessNodeEngine(); });
  auto graph = BuildDataFlowGraphWithHostUdf("test_host_udf");
  // todo use interface to set catch exception
  const bool exception_catch = true;
  auto compute_graph = GraphUtilsEx::GetComputeGraph(graph);
  AttrUtils::SetBool(compute_graph, "_enable_exception_catch", exception_catch);

  map<AscendString, AscendString> session_options = {};
  map<AscendString, AscendString> graph_options = {{"ge.experiment.data_flow_deploy_info_path", file_name}};
  std::vector<InputTensorInfo> inputs;
  Session session(session_options);
  session.AddGraph(1, graph, graph_options);
  auto ret = session.BuildGraph(1, inputs);
  ASSERT_EQ(ret, FAILED);
  remove(file_name);
}

TEST_F(DataFlowGraphTest, Build_with_deploy_info_with_head_node_mismatch) {
  constexpr const char *file_name = "./st_data_flow_deploy_info.json";
  std::ofstream json_file(file_name);
  std::string content = R"(
      {
        "deploy_info": [
          {
            "flow_node_name":"node0",
            "logic_device_id":"0:0:0:0"
          },
          {
            "flow_node_name":"node1",
            "logic_device_id":"0:0:1:0,0:0:1:1"
          }
        ]
      })";
  json_file << content << std::endl;
  json_file.close();

  mock_handle = (void *)0xffffffff;
  std::map<std::string, std::string> options_runtime;
  ASSERT_EQ(ExecutionRuntime::InitHeterogeneousRuntime(options_runtime), SUCCESS);
  ge::ProcessNodeEngineRegisterar udf_engine_register __attribute__((unused)) (
      PNE_ID_UDF, []() -> ::ge::ProcessNodeEngine * { return new (std::nothrow) ge::UdfProcessNodeEngine(); });
  auto graph = BuildDataFlowGraphWithHostUdf("test_mismatch");
  map<AscendString, AscendString> session_options = {};
  map<AscendString, AscendString> graph_options = {{"ge.experiment.data_flow_deploy_info_path", file_name}};
  std::vector<InputTensorInfo> inputs;
  Session session(session_options);
  session.AddGraph(1, graph, graph_options);
  auto ret = session.BuildGraph(1, inputs);
  ASSERT_NE(ret, SUCCESS);
  remove(file_name);
}


TEST_F(DataFlowGraphTest, Build_with_sub_cache_and_deploy_info) {
  constexpr const char *file_name = "./st_data_flow_deploy_info.json";
  std::ofstream json_file(file_name);
  std::string content = R"(
      {
        "deploy_info": [
          {
            "flow_node_name":"node0",
            "logic_device_id":"0:0:-1:0"
          },
          {
            "flow_node_name":"node1",
            "logic_device_id":"0:0:1:0,0:0:1:1"
          },
          {
            "flow_node_name":"node2",
            "logic_device_id":"0:0:0:0"
          }
        ]
      })";
  json_file << content << std::endl;
  json_file.close();

  mock_handle = (void *)0xffffffff;
  std::map<std::string, std::string> options_runtime;
  ASSERT_EQ(ExecutionRuntime::InitHeterogeneousRuntime(options_runtime), SUCCESS);
  ge::ProcessNodeEngineRegisterar udf_engine_register __attribute__((unused)) (
      PNE_ID_UDF, []() -> ::ge::ProcessNodeEngine * { return new (std::nothrow) ge::UdfProcessNodeEngine(); });
  auto g1 = BuildDataFlowGraphWithOneUDF();
  auto graph = GraphUtilsEx::CreateGraphFromComputeGraph(g1);
  auto pp1_graph = g1->GetSubgraph("pp1");
  map<AscendString, AscendString> session_options = {{"ge.graph_compiler_cache_dir", "./build_cache_dir"}};
  map<AscendString, AscendString> graph_options = {{"ge.graph_key", "data_flow_graph_cache_key1"},
                                                   {"ge.experiment.data_flow_deploy_info_path", file_name}};
  std::vector<InputTensorInfo> inputs;
  Session session(session_options);
  session.AddGraph(1, graph, graph_options);
  auto ret = session.BuildGraph(1, inputs);
  ASSERT_EQ(ret, SUCCESS);

  (void)system("rm -rf ./build_cache_dir/data_flow_graph_cache_key1*.om");
  (void)system("rm -rf ./build_cache_dir/data_flow_graph_cache_key1*.idx");
  // udf build info will update compile info
  std::string old_dir_info;
  ASSERT_EQ(GetDirInfo("./build_cache_dir/data_flow_graph_cache_key1", "pp0", old_dir_info), SUCCESS);

  auto g2 = BuildDataFlowGraphWithOneUDF();
  auto graph2 = GraphUtilsEx::CreateGraphFromComputeGraph(g2);
  session.AddGraph(2, graph2, graph_options);
  ret = session.BuildGraph(2, inputs);
  ASSERT_EQ(ret, SUCCESS);
  (void)system("rm -rf ./build_cache_dir/data_flow_graph_cache_key1*.om");
  (void)system("rm -rf ./build_cache_dir/data_flow_graph_cache_key1*.idx");
  // udf build info will update compile info
  std::string new_dir_info;
  ASSERT_EQ(GetDirInfo("./build_cache_dir/data_flow_graph_cache_key1", "pp0", new_dir_info), SUCCESS);
  ASSERT_EQ(old_dir_info, new_dir_info);

  constexpr const char *file_name_new = "./st_data_flow_deploy_info_new.json";
  std::ofstream json_file_new(file_name_new);
  std::string content_new = R"(
      {
        "deploy_info": [
          {
            "flow_node_name":"node0",
            "logic_device_id":"0:0:-1:0"
          },
          {
            "flow_node_name":"node1",
            "logic_device_id":"0:0:1:0"
          },
          {
            "flow_node_name":"node2",
            "logic_device_id":"0:0:0:0"
          }
        ]
      })";
  json_file_new << content_new << std::endl;
  json_file_new.close();
  map<AscendString, AscendString> graph_options_new = {{"ge.graph_key", "data_flow_graph_cache_key1"},
                                                       {"ge.experiment.data_flow_deploy_info_path", file_name_new}};
  (void)system("rm -rf ./build_cache_dir/data_flow_graph_cache_key1*.om");
  (void)system("rm -rf ./build_cache_dir/data_flow_graph_cache_key1*.idx");
  // udf build info will update compile info
  ASSERT_EQ(GetDirInfo("./build_cache_dir/data_flow_graph_cache_key1", "pp0", old_dir_info), SUCCESS);
  auto g3 = BuildDataFlowGraphWithOneUDF();
  auto graph3 = GraphUtilsEx::CreateGraphFromComputeGraph(g3);
  session.RemoveGraph(1);
  session.AddGraph(1, graph3, graph_options_new);
  ret = session.BuildGraph(1, inputs);
  ASSERT_EQ(ret, SUCCESS);
  (void)system("rm -rf ./build_cache_dir/data_flow_graph_cache_key1*.om");
  (void)system("rm -rf ./build_cache_dir/data_flow_graph_cache_key1*.idx");
  // udf build info will update compile info
  ASSERT_EQ(GetDirInfo("./build_cache_dir/data_flow_graph_cache_key1", "pp0", new_dir_info), SUCCESS);
  ASSERT_EQ(old_dir_info, new_dir_info);
  remove(file_name);
  remove(file_name_new);
}

class RuntimeMock : public RuntimeStub {
 public:
  rtError_t rtGetIsHeterogenous(int32_t *heterogeneous) override {
    *heterogeneous = 1;
    return RT_ERROR_NONE;
  }
};

namespace {
Graph BuildGeGraph() {
  DEF_GRAPH(graph_def) {
    auto data0 = OP_CFG("Data").InCnt(1).OutCnt(1).Attr(ATTR_NAME_INDEX, 0).TensorDesc(FORMAT_ND, DT_INT32, {1, 2, 3});
    auto data1 = OP_CFG("Data").InCnt(1).OutCnt(1).Attr(ATTR_NAME_INDEX, 1).TensorDesc(FORMAT_ND, DT_INT32, {1, 2, 3});
    auto add = OP_CFG("Add").InCnt(2).OutCnt(1).TensorDesc(FORMAT_ND, DT_INT32, {1, 2, 3}).Build("add");
    CHAIN(NODE("data0", data0)->EDGE(0, 0)->NODE(add));
    CHAIN(NODE("data1", data1)->EDGE(0, 1)->NODE(add));
    ADD_OUTPUT(add, 0);
  };
  return ToGeGraph(graph_def);
}
}  // namespace

TEST_F(DataFlowGraphTest, BuildModelRelationNodeNotUse) {
  auto real_path = PathUtils::Join({EnvPath().GetAirBasePath(), "tests/st/config_file/right_json/host"});
  setenv("HELPER_RES_FILE_PATH", real_path.c_str(), 1);
  auto data0 = dflow::FlowData("Data0", 0);
  auto data1 = dflow::FlowData("Data1", 1);
  auto node0 = dflow::FlowNode("Node0", 2, 1).SetInput(0, data0).SetInput(1, data1);
  auto graph_pp0 = dflow::GraphPp("graph_pp0", BuildGeGraph);
  node0.AddPp(graph_pp0);
  auto node1 = dflow::FlowNode("Node1", 2, 1).SetInput(0, data0).SetInput(1, data1);
  auto graph_pp1 = dflow::GraphPp("graph_pp1", BuildGeGraph);
  node1.AddPp(graph_pp1);

  std::vector<dflow::FlowOperator> inputsOperator{data0, data1};
  std::vector<dflow::FlowOperator> outputsOperator{node0};

  dflow::FlowGraph flow_graph("FlowGraph");
  flow_graph.SetInputs(inputsOperator).SetOutputs(outputsOperator);
  std::map<AscendString, AscendString> options = {{"ge.runFlag", "0"}};
  Session session(options);
  session.AddGraph(0, flow_graph.ToGeGraph());
  std::vector<InputTensorInfo> inputs;
  RuntimeStub::SetInstance(std::make_shared<RuntimeMock>());
  auto ret = session.BuildGraph(0, inputs);
  ASSERT_EQ(ret, SUCCESS);
  RuntimeStub::Reset();
}

TEST_F(DataFlowGraphTest, DataFlowInfoSetUserData_Failed_InvalidParams) {
  DataFlowInfo info;
  ASSERT_EQ(info.SetUserData(nullptr, 0U), ACL_ERROR_GE_PARAM_INVALID);
  int8_t user_data[65];
  ASSERT_EQ(info.SetUserData(user_data, 0U), ACL_ERROR_GE_PARAM_INVALID);
  ASSERT_EQ(info.SetUserData(user_data, 65U), ACL_ERROR_GE_PARAM_INVALID);
}

TEST_F(DataFlowGraphTest, DataFlowInfoGetUserData_Failed_InvalidParams) {
  DataFlowInfo info;
  ASSERT_EQ(info.GetUserData(nullptr, 0U), ACL_ERROR_GE_PARAM_INVALID);
  int8_t user_data[65];
  ASSERT_EQ(info.GetUserData(user_data, 0U), ACL_ERROR_GE_PARAM_INVALID);
  ASSERT_EQ(info.GetUserData(user_data, 65U), ACL_ERROR_GE_PARAM_INVALID);
}

TEST_F(DataFlowGraphTest, TestDataFlowWithFlowSendAndFlowRecv) {
  auto data0 = dflow::FlowData("Data0", 0);
  auto flow_recv = dflow::FlowRecv("flow_recv", "tag_flow_recv");
  auto node0 = dflow::FlowNode("Node0", 2, 1).SetInput(0, data0).SetInput(1, flow_recv);
  auto graph_pp0 = dflow::GraphPp("graph_pp0", BuildGeGraph);
  node0.AddPp(graph_pp0);
  auto flow_send = dflow::FlowSend("flow_send", "tag_flow_send").SetInput("x", node0);
  std::vector<AscendString> tag_names{"tag_flow_send_1"};
  auto flow_send_1 = dflow::FlowSend("flow_send_1", tag_names).SetInput("x", data0);

  std::vector<dflow::FlowOperator> inputsOperator{data0};
  std::vector<dflow::FlowOperator> outputsOperator{node0};

  dflow::FlowGraph flow_graph("FlowGraph");
  flow_graph.SetInputs(inputsOperator).SetOutputs(outputsOperator);
  std::map<AscendString, AscendString> options = {{"ge.runFlag", "0"}};
  Session session(options);
  session.AddGraph(0, flow_graph.ToGeGraph());
  std::vector<InputTensorInfo> inputs;
  RuntimeStub::SetInstance(std::make_shared<RuntimeMock>());
  auto ret = session.BuildGraph(0, inputs);
  ASSERT_EQ(ret, SUCCESS);
}

/*
 * 用例描述: 构造dataflow图，用户指定部署节点和device上内存配置
 * 预期结果：
 * 1. 模型Build成功
 */
TEST_F(DataFlowGraphTest, Build_with_batch_deploy_info_and_mem_cfg) {
  constexpr const char *file_name = "./st_data_flow_deploy_info.json";
  std::ofstream json_file(file_name);
  std::string content = R"(
      {
        "batch_deploy_info": [
          {
            "flow_node_list":["node0"],
            "logic_device_list":"0:0:0:1"
          },
          {
            "flow_node_list":["node1"],
            "logic_device_list":"0:0:1:0~1,0:0:0:1"
          },
          {
            "flow_node_list":["node2"],
            "logic_device_list":"0:0:0:0"
          }
        ],
        "deploy_mem_info":[
          {
            "std_mem_size":"1024",
            "shared_mem_size":"1024",
            "logic_device_id":"0:0:0:0,0:0:1:0"
          },
          {
            "std_mem_size":"2048",
            "shared_mem_size":"2048",
            "logic_device_id":"0:0:2:0,0:0:0~1:1"
          }
        ]
      })";
  json_file << content << std::endl;
  json_file.close();

  mock_handle = (void *)0xffffffff;
  std::map<std::string, std::string> options_runtime;
  ASSERT_EQ(ExecutionRuntime::InitHeterogeneousRuntime(options_runtime), SUCCESS);
  ge::ProcessNodeEngineRegisterar udf_engine_register __attribute__((unused)) (
      PNE_ID_UDF, []() -> ::ge::ProcessNodeEngine * { return new (std::nothrow) ge::UdfProcessNodeEngine(); });
  auto g1 = BuildDataFlowGraphWithoutUDFNodes();
  auto graph = GraphUtilsEx::CreateGraphFromComputeGraph(g1);
  map<AscendString, AscendString> session_options = {};
  map<AscendString, AscendString> graph_options = {{"ge.experiment.data_flow_deploy_info_path", file_name}};
  std::vector<InputTensorInfo> inputs;
  Session session(session_options);
  session.AddGraph(1, graph, graph_options);
  auto ret = session.BuildGraph(1, inputs);
  ASSERT_EQ(ret, SUCCESS);
  remove(file_name);
}

/*
 * 用例描述: 构造dataflow图，用户指定部署节点和device上内存配置，device 内存配置错误
 * 预期结果：
 * 1. 模型Build失败
 */
TEST_F(DataFlowGraphTest, Build_with_batch_deploy_info_and_mem_cfg_Invalid1) {
  constexpr const char *file_name = "./st_data_flow_deploy_info.json";
  std::ofstream json_file(file_name);
  std::string content = R"(
      {
        "batch_deploy_info": [
          {
            "flow_node_list":["node0"],
            "logic_device_list":"0:0:0:1"
          },
          {
            "flow_node_list":["node1"],
            "logic_device_list":"0:0:1:0~1,0:0:0:1"
          },
          {
            "flow_node_list":["node2"],
            "logic_device_list":"0:0:0:0"
          }
        ],
        "deploy_mem_info":[
          {
            "std_mem_size":"1024",
            "shared_mem_size":"1024",
            "logic_device_id":"0:0:0:0,0:0:1:0"
          },
          {
            "std_mem_size":"2048",
            "shared_mem_size":"afwg",
            "logic_device_id":"0:0:2:0,0:0:0~1:1"
          }
        ]
      })";
  json_file << content << std::endl;
  json_file.close();

  mock_handle = (void *)0xffffffff;
  std::map<std::string, std::string> options_runtime;
  ASSERT_EQ(ExecutionRuntime::InitHeterogeneousRuntime(options_runtime), SUCCESS);
  ge::ProcessNodeEngineRegisterar udf_engine_register __attribute__((unused)) (
      PNE_ID_UDF, []() -> ::ge::ProcessNodeEngine * { return new (std::nothrow) ge::UdfProcessNodeEngine(); });
  auto g1 = BuildDataFlowGraphWithoutUDFNodes();
  auto graph = GraphUtilsEx::CreateGraphFromComputeGraph(g1);
  map<AscendString, AscendString> session_options = {};
  map<AscendString, AscendString> graph_options = {{"ge.experiment.data_flow_deploy_info_path", file_name}};
  std::vector<InputTensorInfo> inputs;
  Session session(session_options);
  session.AddGraph(1, graph, graph_options);
  auto ret = session.BuildGraph(1, inputs);
  ASSERT_EQ(ret, FAILED);
  remove(file_name);
}

/*
 * 用例描述: 构造dataflow图，用户指定部署节点和device上内存配置，配置内存限制的device数量小于部署模型的device数量，报错
 * 预期结果：
 * 1. 模型Build失败
 */
TEST_F(DataFlowGraphTest, Build_with_batch_deploy_info_and_mem_cfg_Invalid2) {
  constexpr const char *file_name = "./st_data_flow_deploy_info.json";
  std::ofstream json_file(file_name);
  std::string content = R"(
      {
        "batch_deploy_info": [
          {
            "flow_node_list":["node0"],
            "logic_device_list":"0:0:0:1"
          },
          {
            "flow_node_list":["node1"],
            "logic_device_list":"0:0:1:0~1,0:0:0:1"
          },
          {
            "flow_node_list":["node2"],
            "logic_device_list":"0:0:0:0"
          }
        ],
        "deploy_mem_info":[
          {
            "std_mem_size":"1024",
            "shared_mem_size":"1024",
            "logic_device_id":"0:0:1:0"
          },
          {
            "std_mem_size":"2048",
            "shared_mem_size":"2048",
            "logic_device_id":"0:0:2:0,0:0:0~1:1"
          }
        ]
      })";
  json_file << content << std::endl;
  json_file.close();

  mock_handle = (void *)0xffffffff;
  std::map<std::string, std::string> options_runtime;
  ASSERT_EQ(ExecutionRuntime::InitHeterogeneousRuntime(options_runtime), SUCCESS);
  ge::ProcessNodeEngineRegisterar udf_engine_register __attribute__((unused)) (
      PNE_ID_UDF, []() -> ::ge::ProcessNodeEngine * { return new (std::nothrow) ge::UdfProcessNodeEngine(); });
  auto g1 = BuildDataFlowGraphWithoutUDFNodes();
  auto graph = GraphUtilsEx::CreateGraphFromComputeGraph(g1);
  map<AscendString, AscendString> session_options = {};
  map<AscendString, AscendString> graph_options = {{"ge.experiment.data_flow_deploy_info_path", file_name}};
  std::vector<InputTensorInfo> inputs;
  Session session(session_options);
  session.AddGraph(1, graph, graph_options);
  auto ret = session.BuildGraph(1, inputs);
  ASSERT_EQ(ret, FAILED);
  remove(file_name);
}

/*
 * 用例描述: 构造dataflow图, 内存配置值异常 超过整形范围，执行报错
 * 预期结果：
 * 1. 模型Build失败
 */
TEST_F(DataFlowGraphTest, Build_with_batch_deploy_info_and_mem_cfg_Invalid3) {
  constexpr const char *file_name = "./st_data_flow_deploy_info.json";
  std::ofstream json_file(file_name);
  std::string content = R"(
      {
        "batch_deploy_info": [
          {
            "flow_node_list":["node0"],
            "logic_device_list":"0:0:0:1"
          },
          {
            "flow_node_list":["node1"],
            "logic_device_list":"0:0:1:0~1,0:0:0:1"
          },
          {
            "flow_node_list":["node2"],
            "logic_device_list":"0:0:0:0"
          }
        ],
        "deploy_mem_info":[
          {
            "std_mem_size":"9999999999999999999999999999999999999999999999999999999999999999999",
            "shared_mem_size":"1024",
            "logic_device_id":"0:0:1:0"
          },
          {
            "std_mem_size":"2048",
            "shared_mem_size":"2048",
            "logic_device_id":"0:0:2:0,0:0:0~1:1"
          }
        ]
      })";
  json_file << content << std::endl;
  json_file.close();

  mock_handle = (void *)0xffffffff;
  std::map<std::string, std::string> options_runtime;
  ASSERT_EQ(ExecutionRuntime::InitHeterogeneousRuntime(options_runtime), SUCCESS);
  ge::ProcessNodeEngineRegisterar udf_engine_register __attribute__((unused)) (
      PNE_ID_UDF, []() -> ::ge::ProcessNodeEngine * { return new (std::nothrow) ge::UdfProcessNodeEngine(); });
  auto g1 = BuildDataFlowGraphWithoutUDFNodes();
  auto graph = GraphUtilsEx::CreateGraphFromComputeGraph(g1);
  map<AscendString, AscendString> session_options = {};
  map<AscendString, AscendString> graph_options = {{"ge.experiment.data_flow_deploy_info_path", file_name}};
  std::vector<InputTensorInfo> inputs;
  Session session(session_options);
  session.AddGraph(1, graph, graph_options);
  auto ret = session.BuildGraph(1, inputs);
  ASSERT_EQ(ret, FAILED);
  remove(file_name);
}

/*
 * 用例描述: 构造dataflow图, 相通device 内存重复配置，且值不相同，build报错
 * 预期结果：
 * 1. 模型Build失败
 */
TEST_F(DataFlowGraphTest, Build_with_batch_deploy_info_and_mem_cfg_Invalid4) {
  constexpr const char *file_name = "./st_data_flow_deploy_info.json";
  std::ofstream json_file(file_name);
  std::string content = R"(
      {
        "batch_deploy_info": [
          {
            "flow_node_list":["node0"],
            "logic_device_list":"0:0:0:1"
          },
          {
            "flow_node_list":["node1"],
            "logic_device_list":"0:0:1:0~1,0:0:0:1"
          },
          {
            "flow_node_list":["node2"],
            "logic_device_list":"0:0:0:0"
          }
        ],
        "deploy_mem_info":[
          {
            "std_mem_size":"1024",
            "shared_mem_size":"1024",
            "logic_device_id":"0:0:1:0"
          },
          {
            "std_mem_size":"2048",
            "shared_mem_size":"2048",
            "logic_device_id":"0:0:1:0,0:0:0~1:1"
          }
        ]
      })";
  json_file << content << std::endl;
  json_file.close();

  mock_handle = (void *)0xffffffff;
  std::map<std::string, std::string> options_runtime;
  ASSERT_EQ(ExecutionRuntime::InitHeterogeneousRuntime(options_runtime), SUCCESS);
  ge::ProcessNodeEngineRegisterar udf_engine_register __attribute__((unused)) (
      PNE_ID_UDF, []() -> ::ge::ProcessNodeEngine * { return new (std::nothrow) ge::UdfProcessNodeEngine(); });
  auto g1 = BuildDataFlowGraphWithoutUDFNodes();
  auto graph = GraphUtilsEx::CreateGraphFromComputeGraph(g1);
  map<AscendString, AscendString> session_options = {};
  map<AscendString, AscendString> graph_options = {{"ge.experiment.data_flow_deploy_info_path", file_name}};
  std::vector<InputTensorInfo> inputs;
  Session session(session_options);
  session.AddGraph(1, graph, graph_options);
  auto ret = session.BuildGraph(1, inputs);
  ASSERT_EQ(ret, FAILED);
  remove(file_name);
}

TEST_F(DataFlowGraphTest, Build_with_cache_open_lock_file_failed) {
  class MockMmpaForOpenFailed : public MockMmpa {
   public:
    INT32 Open2(const CHAR *path_name, INT32 flags, MODE mode) override {
      return -1;
    }
  };
  mock_handle = (void *)0xffffffff;
  MmpaStub::GetInstance().SetImpl(std::make_shared<MockMmpaForOpenFailed>());
  std::map<std::string, std::string> options_runtime;
  ASSERT_EQ(ExecutionRuntime::InitHeterogeneousRuntime(options_runtime), SUCCESS);
  ge::ProcessNodeEngineRegisterar udf_engine_register __attribute__((unused)) (
      PNE_ID_UDF, []() -> ::ge::ProcessNodeEngine * { return new (std::nothrow) ge::UdfProcessNodeEngine(); });
  auto g1 = BuildDataFlowGraphWithoutUDFNodes();
  auto graph = GraphUtilsEx::CreateGraphFromComputeGraph(g1);
  map<AscendString, AscendString> session_options = {{"ge.graph_compiler_cache_dir", "./build_cache_dir"}};
  map<AscendString, AscendString> graph_options = {{"ge.graph_key", "data_flow_graph_cache_key1"}};
  std::vector<InputTensorInfo> inputs;
  Session session(session_options);

  session.AddGraph(1, graph, graph_options);
  auto ret = session.BuildGraph(1, inputs);
  ASSERT_EQ(ret, FAILED);
  MmpaStub::GetInstance().SetImpl(std::make_shared<MockMmpa>());
}

TEST_F(DataFlowGraphTest, Build_with_cache_lock_file_failed) {
  class MockMmpaForFlockFailed : public MockMmpa {
   public:
    INT32 Open2(const CHAR *path_name, INT32 flags, MODE mode) override {
      return INT32_MAX;
    }
  };
  mock_handle = (void *)0xffffffff;
  MmpaStub::GetInstance().SetImpl(std::make_shared<MockMmpaForFlockFailed>());
  std::map<std::string, std::string> options_runtime;
  ASSERT_EQ(ExecutionRuntime::InitHeterogeneousRuntime(options_runtime), SUCCESS);
  ge::ProcessNodeEngineRegisterar udf_engine_register __attribute__((unused)) (
      PNE_ID_UDF, []() -> ::ge::ProcessNodeEngine * { return new (std::nothrow) ge::UdfProcessNodeEngine(); });
  auto g1 = BuildDataFlowGraphWithoutUDFNodes();
  auto graph = GraphUtilsEx::CreateGraphFromComputeGraph(g1);
  map<AscendString, AscendString> session_options = {{"ge.graph_compiler_cache_dir", "./build_cache_dir"}};
  map<AscendString, AscendString> graph_options = {{"ge.graph_key", "data_flow_graph_cache_key1"}};
  std::vector<InputTensorInfo> inputs;
  Session session(session_options);

  session.AddGraph(1, graph, graph_options);
  auto ret = session.BuildGraph(1, inputs);
  ASSERT_EQ(ret, FAILED);
  MmpaStub::GetInstance().SetImpl(std::make_shared<MockMmpa>());
}

TEST_F(DataFlowGraphTest, Build_with_batch_deploy_info_and_dynamic_sched) {
  constexpr const char *file_name = "./st_data_flow_deploy_info.json";
  std::ofstream json_file(file_name);
  std::string content = R"(
      {
        "dynamic_schedule_enable": true,
        "batch_deploy_info": [
          {
            "flow_node_list":["node0"],
            "logic_device_list":"0:0:-1"
          },
          {
            "flow_node_list":["node1"],
            "logic_device_list":"0:1:0~1,0:0:1"
          },
          {
            "flow_node_list":["node2"],
            "logic_device_list":"0:0:0"
          }
        ]
      })";
  json_file << content << std::endl;
  json_file.close();

  mock_handle = (void *)0xffffffff;
  auto path = PathUtils::Join({EnvPath().GetAirBasePath(), "tests/st/config_file/right_json/host"});
  mmSetEnv("HELPER_RES_FILE_PATH", path.c_str(), MMPA_MAX_PATH);
  std::map<std::string, std::string> options_runtime;
  ASSERT_EQ(ExecutionRuntime::InitHeterogeneousRuntime(options_runtime), SUCCESS);
  ge::ProcessNodeEngineRegisterar udf_engine_register __attribute__((unused)) (
      PNE_ID_UDF, []() -> ::ge::ProcessNodeEngine * { return new (std::nothrow) ge::UdfProcessNodeEngine(); });
  auto g1 = BuildDataFlowGraph();
  auto graph = GraphUtilsEx::CreateGraphFromComputeGraph(g1);
  map<AscendString, AscendString> session_options = {};
  map<AscendString, AscendString> graph_options = {{"ge.experiment.data_flow_deploy_info_path", file_name}};
  std::vector<InputTensorInfo> inputs;
  Session session(session_options);
  session.AddGraph(1, graph, graph_options);
  auto ret = session.BuildGraph(1, inputs);
  ASSERT_EQ(ret, SUCCESS);
  remove(file_name);
}
TEST_F(DataFlowGraphTest, GetAscendLatestInstallPath) {
  constexpr const char_t *kAscendToolKitHome = "ASCEND_TOOLKIT_HOME";
  constexpr const char_t *kAscendHomePath = "ASCEND_HOME_PATH";
  constexpr const char_t *kAscendLatestInstallPath = "ASCEND_LATEST_INSTALL_PATH";
  std::string toolkit_home_path("/test/toolkit_home");
  std::string ascend_home_path("/test/ascend_path");
  std::string latest_install_home_path("/test/latest_path");
  mmSetEnv(kAscendToolKitHome, toolkit_home_path.c_str(), 1);
  mmSetEnv(kAscendHomePath, ascend_home_path.c_str(), 1);
  mmSetEnv(kAscendLatestInstallPath, latest_install_home_path.c_str(), 1);
  std::string path = FunctionCompile::GetAscendLatestInstallPath();
  EXPECT_EQ(path, toolkit_home_path);

  unsetenv(kAscendToolKitHome);
  path = FunctionCompile::GetAscendLatestInstallPath();
  EXPECT_EQ(path, ascend_home_path);

  unsetenv(kAscendHomePath);
  path = FunctionCompile::GetAscendLatestInstallPath();
  EXPECT_EQ(path, latest_install_home_path);
  unsetenv(kAscendLatestInstallPath);
  path = FunctionCompile::GetAscendLatestInstallPath();
  EXPECT_EQ(path, "/usr/local/Ascend/latest");
}
}  // namespace ge
