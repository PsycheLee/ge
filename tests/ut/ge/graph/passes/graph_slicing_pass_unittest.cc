/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "graph/passes/feature/graph_slicing_pass.h"

#include <gtest/gtest.h>
#include "graph_builder_utils.h"
#include "depends/mmpa/src/mmpa_stub.h"
#include "graph/parallelism/graph_parallel_option.h"
#include "framework/common/ge_types.h"
#include "graph/ge_local_context.h"
#include "graph/tuning_utils.h"
#include "graph/debug/ge_attr_define.h"

using namespace ge;

namespace {
void MakeGraphWithGraphSlicingScope(ComputeGraphPtr &graph, std::string scope_name, std::string scope_name1) {
  GeTensorDesc scalar_tensor(GeShape(), ge::FORMAT_NCHW, ge::DT_FLOAT);

  auto x_desc = std::make_shared<OpDesc>(scope_name + "/x", VARIABLEV2);
  x_desc->AddOutputDesc(scalar_tensor);
  auto x_node = graph->AddNode(x_desc);

  auto sqrt_desc0 = std::make_shared<OpDesc>(scope_name + "/sqrt", SQRT);
  (void)AttrUtils::SetStr(sqrt_desc0, ge::ATTR_NAME_GRAPH_SLICE_SCOPE, scope_name);
  (void)AttrUtils::SetStr(sqrt_desc0, ge::ATTR_NAME_GRAPH_SLICE_NUM, "2");
  sqrt_desc0->AddInputDesc(scalar_tensor);
  sqrt_desc0->AddOutputDesc(scalar_tensor);
  auto sqrt_node0 = graph->AddNode(sqrt_desc0);

  auto pow_desc0 = std::make_shared<OpDesc>("pow", POW);
  pow_desc0->AddInputDesc(scalar_tensor);
  pow_desc0->AddOutputDesc(scalar_tensor);
  auto pow_node0 = graph->AddNode(pow_desc0);

  auto sqrt_desc1 = std::make_shared<OpDesc>(scope_name + "/sqrt_1", SQRT);
  (void)AttrUtils::SetStr(sqrt_desc1, ge::ATTR_NAME_GRAPH_SLICE_SCOPE, scope_name);
  (void)AttrUtils::SetStr(sqrt_desc1, ge::ATTR_NAME_GRAPH_SLICE_NUM, "2");
  sqrt_desc1->AddInputDesc(scalar_tensor);
  sqrt_desc1->AddOutputDesc(scalar_tensor);
  auto sqrt_node1 = graph->AddNode(sqrt_desc1);

  auto pow_desc1 = std::make_shared<OpDesc>("pow_1", POW);
  pow_desc1->AddInputDesc(scalar_tensor);
  pow_desc1->AddOutputDesc(scalar_tensor);
  auto pow_node1 = graph->AddNode(pow_desc1);

  auto sqrt_desc2 = std::make_shared<OpDesc>(scope_name1 + "/sqrt_2", SQRT);
  (void)AttrUtils::SetStr(sqrt_desc2, ge::ATTR_NAME_GRAPH_SLICE_SCOPE, scope_name1);
  (void)AttrUtils::SetStr(sqrt_desc2, ge::ATTR_NAME_GRAPH_SLICE_NUM, "4");
  sqrt_desc2->AddInputDesc(scalar_tensor);
  sqrt_desc2->AddOutputDesc(scalar_tensor);
  auto sqrt_node2 = graph->AddNode(sqrt_desc2);

  auto output_desc = std::make_shared<OpDesc>("SliceNum-None-NpuGraphSlicing/NetOutput", "NetOutput");
  output_desc->AddInputDesc(scalar_tensor);
  output_desc->AddInputDesc(scalar_tensor);
  output_desc->AddOutputDesc(scalar_tensor);
  auto output_node = graph->AddNode(output_desc);

  auto partitioncall_0_desc = std::make_shared<OpDesc>("partitioncall_0", PARTITIONEDCALL);
  (void)AttrUtils::SetStr(partitioncall_0_desc, ge::ATTR_NAME_GRAPH_SLICE_SCOPE, scope_name1);
  (void)AttrUtils::SetStr(partitioncall_0_desc, ge::ATTR_NAME_GRAPH_SLICE_NUM, "4");
  partitioncall_0_desc->AddOutputDesc(scalar_tensor);
  auto partitioncall_0 = graph->AddNode(partitioncall_0_desc);
  // 1.build partitioncall_0 sub graph
  auto p1_sub_builder = ut::GraphBuilder("partitioncall_0_sub");
  const auto &partitioncall_0_const1 = p1_sub_builder.AddNode("partitioncall_0_const1", CONSTANT, 0, 1);
  const auto &partitioncall_0_netoutput = p1_sub_builder.AddNode("partitioncall_0_netoutput", NETOUTPUT, 1, 1);
  AttrUtils::SetInt(partitioncall_0_netoutput->GetOpDesc()->MutableInputDesc(0), "_parent_node_index", 0);
  p1_sub_builder.AddDataEdge(partitioncall_0_const1, 0, partitioncall_0_netoutput, 0);
  const auto &sub_graph = p1_sub_builder.GetGraph();
  sub_graph->SetParentNode(partitioncall_0);
  sub_graph->SetParentGraph(graph);
  partitioncall_0->GetOpDesc()->AddSubgraphName("f");
  partitioncall_0->GetOpDesc()->SetSubgraphInstanceName(0, "partitioncall_0_sub");
  graph->AddSubgraph(sub_graph->GetName(), sub_graph);

  (void)GraphUtils::AddEdge(x_node->GetOutDataAnchor(0), sqrt_node0->GetInDataAnchor(0));
  (void)GraphUtils::AddEdge(sqrt_node0->GetOutDataAnchor(0), pow_node0->GetInDataAnchor(0));
  (void)GraphUtils::AddEdge(pow_node0->GetOutDataAnchor(0), sqrt_node1->GetInDataAnchor(0));
  (void)GraphUtils::AddEdge(sqrt_node1->GetOutDataAnchor(0), pow_node1->GetInDataAnchor(0));
  (void)GraphUtils::AddEdge(pow_node1->GetOutDataAnchor(0), sqrt_node2->GetInDataAnchor(0));
  (void)GraphUtils::AddEdge(sqrt_node2->GetOutDataAnchor(0), output_node->GetInDataAnchor(0));
  (void)GraphUtils::AddEdge(partitioncall_0->GetOutDataAnchor(0), output_node->GetInDataAnchor(1));
}
std::function<Status(const std::map<std::string, std::string> &options, ComputeGraphPtr &compute_graph)>
    mock_gen_deploy_plan;

std::function<Status(const std::map<std::string, std::string> &options, ComputeGraphPtr &compute_graph)> mock_tp_split;

Status GenDeployPlan(const std::map<std::string, std::string> &options, GraphParallelOption &graph_parallel_option,
                     ComputeGraphPtr &compute_graph) {
  (void)graph_parallel_option;
  if (mock_gen_deploy_plan != nullptr) {
    return mock_gen_deploy_plan(options, compute_graph);
  }
  return SUCCESS;
}

Status MdeGraphParallelOptimize(const std::map<std::string, std::string> &options,
                                GraphParallelOption &graph_parallel_option, ComputeGraphPtr &compute_graph) {
  if (mock_tp_split != nullptr) {
    return mock_tp_split(options, compute_graph);
  }
  return SUCCESS;
}

Status SuspendGraphSlicingFunc(ComputeGraphPtr &compute_graph) {
  return SUCCESS;
}

Status GraphSlicingFunc(ComputeGraphPtr &compute_graph) {
  return SUCCESS;
}

void *mock_handle = nullptr;
class MockMmpa : public MmpaStubApiGe {
 public:
  void *DlSym(void *handle, const char *func_name) override {
    if (std::string(func_name) == "GenDeployPlan") {
      return (void *)&GenDeployPlan;
    }
    if (std::string(func_name) == "MdeParallelOptimize") {
      return (void *)&MdeGraphParallelOptimize;
    }
    if (std::string(func_name) == "SuspendGraphSlicing") {
      return (void *)&SuspendGraphSlicingFunc;
    }
    if (std::string(func_name) == "GraphSlicingImplement") {
      return (void *)&GraphSlicingFunc;
    }

    return dlsym(handle, func_name);
  }

  void *DlOpen(const char *file_name, int32_t mode) override {
    if (std::string(file_name).find("libauto_deploy.so") != std::string::npos ||
        std::string(file_name).find("libmdat.so") != std::string::npos) {
      return (void *)mock_handle;
    }
    return dlopen(file_name, mode);
  }
  int32_t DlClose(void *handle) override {
    return 0L;
  }
};
}  // namespace

class UtestGraphSlicingPass : public testing::Test {
 protected:
  void SetUp() {}
  void TearDown() {}
};

TEST_F(UtestGraphSlicingPass, test_inherit_nodes_scope) {
  MmpaStub::GetInstance().SetImpl(std::make_shared<MockMmpa>());
  mock_handle = reinterpret_cast<void *>(0xFFFFFFFF);
  ComputeGraphPtr graph = std::make_shared<ComputeGraph>("test_graph");
  MakeGraphWithGraphSlicingScope(graph, "SliceNum-1-NpuGraphSlicing", "SliceNum-2-NpuGraphSlicing");
  GraphSlicingPass graph_slicing_pass;
  graph_slicing_pass.Run(graph);
  auto pow = graph->FindNode("pow");
  EXPECT_EQ(pow != nullptr, true);
  std::string scope_name;
  std::string slice_num;
  (void)AttrUtils::GetStr(pow->GetOpDesc(), ge::ATTR_NAME_GRAPH_SLICE_SCOPE, scope_name);
  (void)AttrUtils::GetStr(pow->GetOpDesc(), ge::ATTR_NAME_GRAPH_SLICE_NUM, slice_num);
  EXPECT_EQ(scope_name, "SliceNum-1-NpuGraphSlicing");
  EXPECT_EQ(slice_num, "2");
  auto pow_1 = graph->FindNode("pow_1");
  EXPECT_EQ(pow_1 != nullptr, true);
  std::string pow_1_scope_name;
  std::string pow_1_slice_num;
  (void)AttrUtils::GetStr(pow_1->GetOpDesc(), ge::ATTR_NAME_GRAPH_SLICE_SCOPE, pow_1_scope_name);
  (void)AttrUtils::GetStr(pow_1->GetOpDesc(), ge::ATTR_NAME_GRAPH_SLICE_NUM, pow_1_slice_num);
  EXPECT_EQ(pow_1_scope_name.empty(), true);
  EXPECT_EQ(pow_1_slice_num.empty(), true);
  for (const auto &node : graph->GetAllNodes()) {
    if (node->GetName() == "partitioncall_0_const1") {
      std::string subgraph_scope_name;
      std::string subgraph_slice_num;
      (void)AttrUtils::GetStr(node->GetOpDesc(), ge::ATTR_NAME_GRAPH_SLICE_SCOPE, subgraph_scope_name);
      (void)AttrUtils::GetStr(node->GetOpDesc(), ge::ATTR_NAME_GRAPH_SLICE_NUM, subgraph_slice_num);
      EXPECT_EQ(subgraph_scope_name, "SliceNum-2-NpuGraphSlicing");
      EXPECT_EQ(subgraph_slice_num, "4");
    }
  }
  auto var = graph->FindNode("SliceNum-1-NpuGraphSlicing/x");
  EXPECT_EQ(var != nullptr, true);
  std::string var_scope_name;
  std::string var_slice_num;
  (void)AttrUtils::GetStr(var->GetOpDesc(), ge::ATTR_NAME_GRAPH_SLICE_SCOPE, var_scope_name);
  (void)AttrUtils::GetStr(var->GetOpDesc(), ge::ATTR_NAME_GRAPH_SLICE_NUM, var_slice_num);
  EXPECT_EQ(var_scope_name, "NpuGraphSlicing");
  EXPECT_EQ(var_slice_num, "1");

  auto output = graph->FindNode("SliceNum-None-NpuGraphSlicing/NetOutput");
  EXPECT_EQ(output != nullptr, true);
  std::string out_scope_name;
  std::string out_slice_num;
  (void)AttrUtils::GetStr(output->GetOpDesc(), ge::ATTR_NAME_GRAPH_SLICE_SCOPE, out_scope_name);
  (void)AttrUtils::GetStr(output->GetOpDesc(), ge::ATTR_NAME_GRAPH_SLICE_NUM, out_slice_num);
  EXPECT_EQ(out_scope_name, "NpuGraphSlicing");
  EXPECT_EQ(out_slice_num.empty(), true);

  MmpaStub::GetInstance().Reset();
}
