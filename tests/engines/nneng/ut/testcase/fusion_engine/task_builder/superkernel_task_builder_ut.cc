/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>
#include "fe_llt_utils.h"
#include "common/op_info_common.h"
#include "common/scope_allocator.h"
#include "adapter/common/op_store_adapter_manager.h"
#include "ops_kernel_builder/aicore_ops_kernel_builder.h"
#include "graph/utils/tensor_utils.h"
#include "ops_kernel_builder/task_builder/superkernel_task_builder.h"
#include "graph/ge_context.h"
#include "graph/ge_local_context.h"
#include "register/op_ext_gentask_registry.h"
#define private public
#include "common/platform_utils.h"
#undef private

ge::Status StubFunc(const ge::Node &node, std::vector<std::vector<domi::TaskDef>> &subTasks,
                    const std::vector<ge::Node *> &sub_nodes, std::vector<domi::TaskDef> &tasks) {
  domi::TaskDef sk_task = {};
  tasks.emplace_back(sk_task);
  return fe::SUCCESS;
}

ge::Status StubFuncFailed(const ge::Node &node, std::vector<std::vector<domi::TaskDef>> &subTasks,
                    const std::vector<ge::Node *> &sub_nodes, std::vector<domi::TaskDef> &tasks) {
  return fe::FAILED;
}

using namespace ge;
namespace fe {
class SuperkernelTaskBuilderUT : public testing::Test {
protected:
  static void SetUpTestCase() {
    OpStoreAdapterManager::Instance(AI_CORE_NAME).Finalize();
    map<string, string> options;
    OpStoreAdapterManager::Instance(AI_CORE_NAME).Initialize(options);
    PlatformUtils::Instance().short_soc_version_ = "Ascend910_93";
    cout << "SuperkernelTaskBuilderUT SetUp" << endl;
  }

  static void TearDownTestCase() {
    PlatformUtils::Instance().short_soc_version_ = "Ascend310P";
    cout << "SuperkernelTaskBuilderUT TearDown" << endl;
  }

  /**
   *    Const \
   * Data -> Conv2D -> Relu -> Add -> SoftmaxV2 -> StridedSliceD
   *          Data -> Sigmoid -/
   *
   */
  ge::ComputeGraphPtr CreateGraphWithType(const int case_type) {
    vector<int64_t> dims = {3, 4, 5, 6};
    ge::GeShape shape(dims);
    ge::GeTensorDesc tensor_desc(shape, ge::FORMAT_NCHW, ge::DT_FLOAT);
    tensor_desc.SetOriginShape(shape);
    tensor_desc.SetOriginDataType(ge::DT_FLOAT);
    tensor_desc.SetOriginFormat(ge::FORMAT_NCHW);
    ge::TensorUtils::SetSize(tensor_desc, 1472);

    OpDescPtr data1_op = std::make_shared<OpDesc>("data1", "PlaceHolder");
    OpDescPtr data2_op = std::make_shared<OpDesc>("data2", "PlaceHolder");
    OpDescPtr conv_op = std::make_shared<OpDesc>("conv", "Conv2D");
    OpDescPtr relu_op = std::make_shared<OpDesc>("relu", "Relu");
    OpDescPtr const_op = std::make_shared<OpDesc>("const", "Const");
    OpDescPtr softmax_op = std::make_shared<OpDesc>("softmax", "SoftmaxV2");
    OpDescPtr add_op = std::make_shared<OpDesc>("add", "Add");
    OpDescPtr sigmoid_op = std::make_shared<OpDesc>("sigmoid", "Sigmoid");

    data1_op->AddOutputDesc(tensor_desc);
    data2_op->AddOutputDesc(tensor_desc);
    const_op->AddOutputDesc(tensor_desc);
    conv_op->AddInputDesc(tensor_desc);
    conv_op->AddInputDesc(tensor_desc);
    conv_op->AddInputDesc(tensor_desc);
    conv_op->AddOutputDesc(tensor_desc);
    relu_op->AddInputDesc(tensor_desc);
    relu_op->AddOutputDesc(tensor_desc);
    sigmoid_op->AddInputDesc(tensor_desc);
    sigmoid_op->AddOutputDesc(tensor_desc);
    add_op->AddInputDesc(tensor_desc);
    add_op->AddInputDesc(tensor_desc);
    add_op->AddOutputDesc(tensor_desc);
    softmax_op->AddInputDesc(tensor_desc);
    softmax_op->AddOutputDesc(tensor_desc);

    AttrUtils::SetInt(conv_op, "_fe_imply_type", 6);
    AttrUtils::SetInt(relu_op, "_fe_imply_type", 6);
    AttrUtils::SetInt(sigmoid_op, "_fe_imply_type", 6);
    AttrUtils::SetInt(add_op, "_fe_imply_type", 6);
    AttrUtils::SetInt(softmax_op, "_fe_imply_type", 6);

    AttrUtils::SetStr(conv_op, ge::TVM_ATTR_NAME_MAGIC, "RT_DEV_BINARY_MAGIC_ELF");
    AttrUtils::SetStr(relu_op, ge::TVM_ATTR_NAME_MAGIC, "RT_DEV_BINARY_MAGIC_ELF");
    AttrUtils::SetStr(sigmoid_op, ge::TVM_ATTR_NAME_MAGIC, "RT_DEV_BINARY_MAGIC_ELF");
    AttrUtils::SetStr(add_op, ge::TVM_ATTR_NAME_MAGIC, "RT_DEV_BINARY_MAGIC_ELF");
    AttrUtils::SetStr(softmax_op, ge::TVM_ATTR_NAME_MAGIC, "RT_DEV_BINARY_MAGIC_ELF");

    AttrUtils::SetListInt(conv_op, "strides", {1, 1, 1, 1});
    AttrUtils::SetListInt(conv_op, "pads", {1, 1, 1, 1});
    AttrUtils::SetListInt(conv_op, "dilations", {1, 1, 1, 1});
    AttrUtils::SetBool(conv_op, ATTR_NAME_IS_FIRST_NODE, true);

    ComputeGraphPtr graph = std::make_shared<ComputeGraph>("test");
    NodePtr data1_node = graph->AddNode(data1_op);
    NodePtr const_node = graph->AddNode(const_op);
    NodePtr conv_node = graph->AddNode(conv_op);
    NodePtr relu_node = graph->AddNode(relu_op);
    NodePtr data2_node = graph->AddNode(data2_op);
    NodePtr sigmoid_node = graph->AddNode(sigmoid_op);
    NodePtr add_node = graph->AddNode(add_op);
    NodePtr softmax_node = graph->AddNode(softmax_op);
    GraphUtils::AddEdge(data1_node->GetOutDataAnchor(0), conv_node->GetInDataAnchor(0));
    GraphUtils::AddEdge(const_node->GetOutDataAnchor(0), conv_node->GetInDataAnchor(1));
    GraphUtils::AddEdge(conv_node->GetOutDataAnchor(0), relu_node->GetInDataAnchor(0));
    GraphUtils::AddEdge(relu_node->GetOutDataAnchor(0), add_node->GetInDataAnchor(0));
    GraphUtils::AddEdge(data2_node->GetOutDataAnchor(0), sigmoid_node->GetInDataAnchor(0));
    GraphUtils::AddEdge(sigmoid_node->GetOutDataAnchor(0), add_node->GetInDataAnchor(1));
    GraphUtils::AddEdge(add_node->GetOutDataAnchor(0), softmax_node->GetInDataAnchor(0));

    graph->TopologicalSorting();
    AttrUtils::SetStr(graph, ge::ATTR_NAME_SESSION_GRAPH_ID, "11_22");
    int64_t scope_id_1 = ScopeAllocator::Instance().AllocateSkpScopeId();
    switch (case_type) {
      case 1:
        ScopeAllocator::SetSkpScopeAttr(conv_op, scope_id_1);
        ScopeAllocator::SetSkpScopeAttr(relu_op, scope_id_1);
        ScopeAllocator::SetSkpScopeAttr(sigmoid_op, scope_id_1);
        ScopeAllocator::SetSkpScopeAttr(add_op, scope_id_1);
        ScopeAllocator::SetSkpScopeAttr(softmax_op, scope_id_1);
        AttrUtils::SetBool(relu_op, ge::ATTR_NAME_NOTASK, true);
        AttrUtils::SetBool(sigmoid_op, ge::ATTR_NAME_NOTASK, true);
        AttrUtils::SetBool(add_op, ge::ATTR_NAME_NOTASK, true);
        AttrUtils::SetBool(softmax_op, ge::ATTR_NAME_NOTASK, true);
        break;
      case 2:
        ScopeAllocator::SetSkpScopeAttr(conv_op, scope_id_1);
        ScopeAllocator::SetSkpScopeAttr(relu_op, scope_id_1);
        ScopeAllocator::SetSkpScopeAttr(sigmoid_op, scope_id_1);
        ScopeAllocator::SetSkpScopeAttr(softmax_op, scope_id_1);
        AttrUtils::SetBool(relu_op, ge::ATTR_NAME_NOTASK, true);
        AttrUtils::SetBool(sigmoid_op, ge::ATTR_NAME_NOTASK, true);
        AttrUtils::SetBool(softmax_op, ge::ATTR_NAME_NOTASK, true);
        break;
    }

    return graph;
  }
};

TEST_F(SuperkernelTaskBuilderUT, superkernel_plus_case1) {
  ge::ComputeGraphPtr graph_ptr = CreateGraphWithType(1);

  shared_ptr<AICoreOpsKernelBuilder> ops_kernel_builder = make_shared<AICoreOpsKernelBuilder>();
  uint8_t base = 128;
  ge::RunContext context;
  context.dataMemBase = &base;
  context.weightMemBase = &base;
  context.stream = reinterpret_cast<void *>(&base);
  context.model = reinterpret_cast<void *>(&base);
  std::vector<domi::TaskDef> tasks;
  FillGraphNodeParaType(graph_ptr);
  ge::ComputeGraphPtr sub_graph_ptr = CreateGraphWithType(1);
  FillGraphNodeParaType(sub_graph_ptr);
  for (const ge::NodePtr &node : graph_ptr->GetDirectNode()) {
    node->GetOpDesc()->SetExtAttr("_sk_sub_graph", sub_graph_ptr);
    if (IsTbeOp(node->GetOpDesc()) && !IsNoTaskOp(node)) {
      Status ret = ops_kernel_builder->GenerateTask(*node, context, tasks);
      EXPECT_EQ(ret, SUCCESS);
    }
  }
  EXPECT_EQ(tasks.size(), 2);
}

TEST_F(SuperkernelTaskBuilderUT, superkernel_plus_case2) {
  ge::ComputeGraphPtr graph_ptr = CreateGraphWithType(2);

  shared_ptr<AICoreOpsKernelBuilder> ops_kernel_builder = make_shared<AICoreOpsKernelBuilder>();
  uint8_t base = 128;
  ge::RunContext context;
  context.dataMemBase = &base;
  context.weightMemBase = &base;
  context.stream = reinterpret_cast<void *>(&base);
  context.model = reinterpret_cast<void *>(&base);
  std::vector<domi::TaskDef> tasks;
  FillGraphNodeParaType(graph_ptr);
  ge::ComputeGraphPtr sub_graph_ptr = CreateGraphWithType(2);
  FillGraphNodeParaType(sub_graph_ptr);
  for (const ge::NodePtr &node : graph_ptr->GetDirectNode()) {
    node->GetOpDesc()->SetExtAttr("_sk_sub_graph", sub_graph_ptr);
    if (IsTbeOp(node->GetOpDesc()) && !IsNoTaskOp(node)) {
      Status ret = ops_kernel_builder->GenerateTask(*node, context, tasks);
      EXPECT_EQ(ret, SUCCESS);
    }
  }
  EXPECT_EQ(tasks.size(), 4);
}

TEST_F(SuperkernelTaskBuilderUT, superkernel_plus_case3) {
  auto options_bk = ge::GetThreadLocalContext().GetAllGraphOptions();
  std::map<std::string, std::string> option_tmp;
  option_tmp["ge.buildMode"] = "tuning";
  ge::GetThreadLocalContext().SetGraphOption(option_tmp);
  ge::ComputeGraphPtr graph_ptr = CreateGraphWithType(2);
  shared_ptr<SuperkernelTaskBuilder> super_kernel_builder = make_shared<SuperkernelTaskBuilder>();
  uint8_t base = 128;
  ge::RunContext context;
  context.dataMemBase = &base;
  context.weightMemBase = &base;
  context.stream = reinterpret_cast<void *>(&base);
  context.model = reinterpret_cast<void *>(&base);
  std::vector<domi::TaskDef> tasks;
  FillGraphNodeParaType(graph_ptr);
  ge::ComputeGraphPtr sub_graph_ptr = CreateGraphWithType(2);
  FillGraphNodeParaType(sub_graph_ptr);
  for (const ge::NodePtr &node : sub_graph_ptr->GetDirectNode()) {
    if (node->GetType() == "PlaceHolder" || node->GetType() == "Const") {
      continue;
    }
    ge::AttrUtils::SetInt(node->GetOpDesc(), "_op_dfx_buffer_size", 10086);
    if (node->GetType() == "SoftmaxV2") {
      std::vector<int64_t> workspace = {10086};
      node->GetOpDesc()->SetWorkspaceBytes(workspace);
      node->GetOpDesc()->SetWorkspace(workspace);
    }
  }

  for (const ge::NodePtr &node : graph_ptr->GetDirectNode()) {
    if (node->GetOpDesc()->GetType() == "Conv2D") {
      node->GetOpDesc()->SetExtAttr("_sk_sub_graph", sub_graph_ptr);
      Status ret = super_kernel_builder->GenerateSuperKernelTask(*node, context, tasks);
      EXPECT_EQ(ret, FAILED);
      break;
    }
  }
  EXPECT_EQ(tasks.size(), 0);

  OpExtGenTaskRegistry::GetInstance().RegisterSKFunc("Conv2D", StubFuncFailed);
  for (const ge::NodePtr &node : graph_ptr->GetDirectNode()) {
    if (node->GetOpDesc()->GetType() == "Conv2D") {
      Status ret = super_kernel_builder->GenerateSuperKernelTask(*node, context, tasks);
      EXPECT_EQ(ret, FAILED);
    }
  }
  EXPECT_EQ(tasks.size(), 0);

  OpExtGenTaskRegistry::GetInstance().RegisterSKFunc("Conv2D", StubFunc);
  for (const ge::NodePtr &node : graph_ptr->GetDirectNode()) {
    if (node->GetOpDesc()->GetType() == "Conv2D") {
      Status ret = super_kernel_builder->GenerateSuperKernelTask(*node, context, tasks);
      EXPECT_EQ(ret, SUCCESS);
    }
  }
  EXPECT_EQ(tasks.size(), 1);
  ge::GetThreadLocalContext().SetGraphOption(options_bk);
  vector<int64_t> dims = {3, 4, 5, 6};
  ge::GeShape shape(dims);
  ge::GeTensorDesc tensor_desc(shape, ge::FORMAT_NCHW, ge::DT_FLOAT);
  tensor_desc.SetOriginShape(shape);
  tensor_desc.SetOriginDataType(ge::DT_FLOAT);
  tensor_desc.SetOriginFormat(ge::FORMAT_NCHW);
  ge::TensorUtils::SetSize(tensor_desc, 1472);
  OpDescPtr sk_op = std::make_shared<OpDesc>("sk", "SuperKernel");
  ComputeGraphPtr graph_tmp = std::make_shared<ComputeGraph>("sk_graph");
  NodePtr sk_node = graph_tmp->AddNode(sk_op);
  tasks.clear();
  std::shared_ptr<AICoreOpsKernelBuilder> ops_kernel_builder = make_shared<AICoreOpsKernelBuilder>();
  ops_kernel_builder->GenerateTask(*sk_node, context, tasks);
}

TEST_F(SuperkernelTaskBuilderUT, superkernel_plus_reuse_binary_not_tiling_sink_failed) {
  auto options_bk = ge::GetThreadLocalContext().GetAllGraphOptions();
  std::map<std::string, std::string> option_tmp;
  option_tmp["ge.buildMode"] = "tuning";
  ge::GetThreadLocalContext().SetGraphOption(option_tmp);
  ge::ComputeGraphPtr graph_ptr = CreateGraphWithType(2);
  shared_ptr<SuperkernelTaskBuilder> super_kernel_builder = make_shared<SuperkernelTaskBuilder>();
  uint8_t base = 128;
  ge::RunContext context;
  context.dataMemBase = &base;
  context.weightMemBase = &base;
  context.stream = reinterpret_cast<void *>(&base);
  context.model = reinterpret_cast<void *>(&base);
  std::vector<domi::TaskDef> tasks;
  FillGraphNodeParaType(graph_ptr);
  ge::ComputeGraphPtr sub_graph_ptr = CreateGraphWithType(2);
  FillGraphNodeParaType(sub_graph_ptr);
  for (const ge::NodePtr &node : sub_graph_ptr->GetDirectNode()) {
    if (node->GetType() == "PlaceHolder" || node->GetType() == "Const") {
      continue;
    }
    ge::AttrUtils::SetInt(node->GetOpDesc(), "_op_dfx_buffer_size", 10086);
    ge::AttrUtils::SetBool(node->GetOpDesc(), "super_kernel_reuse_binary", true);
    if (node->GetType() == "SoftmaxV2") {
      std::vector<int64_t> workspace = {10086};
      node->GetOpDesc()->SetWorkspaceBytes(workspace);
      node->GetOpDesc()->SetWorkspace(workspace);
    }
  }
  OpExtGenTaskRegistry::GetInstance().RegisterSKFunc("Conv2D", StubFunc);
  for (const ge::NodePtr &node : graph_ptr->GetDirectNode()) {
    if (node->GetOpDesc()->GetType() == "Conv2D") {
      node->GetOpDesc()->SetExtAttr("_sk_sub_graph", sub_graph_ptr);
      Status ret = super_kernel_builder->GenerateSuperKernelTask(*node, context, tasks);
      EXPECT_EQ(ret, FAILED);
    }
  }
  ge::GetThreadLocalContext().SetGraphOption(options_bk);
}
}
