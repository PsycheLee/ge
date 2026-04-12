/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>
#include <type_traits>
#include <utility>
#include <gtest/gtest.h>

#include "common/om2/codegen/om2_codegen_utils.h"
#include "common/om2/codegen/om2_document_builder.h"
#include "common/om2/codegen/emitter/cpp_emitter.h"
#include "common/om2/codegen/om2_model_utils.h"
#include "common/om2/codegen/ast/ast_build_context.h"
#include "common/om2/codegen/ast/ast_context.h"
#include "common/om2/codegen/handler/task_code_handler/aicpu/kernel_ex_task_code_handler.h"
#include "common/om2/codegen/handler/task_code_handler/fe/fusion_end_task_code_handler.h"
#include "common/om2/codegen/handler/task_code_handler/fe/fusion_start_task_code_handler.h"
#include "common/om2/codegen/handler/task_code_handler/fe/kernel_task_code_handler.h"
#include "common/om2/codegen/handler/task_code_handler/rts/end_graph_task_code_handler.h"
#include "common/om2/codegen/handler/task_code_handler/rts/memcpy_async_task_code_handler.h"
#include "framework/common/taskdown_common.h"
#include "ge_runtime_stub/include/common/share_graph.h"
#include "ge_runtime_stub/include/faker/aicore_taskdef_faker.h"
#include "ge_runtime_stub/include/faker/aicpu_taskdef_faker.h"
#include "ge_runtime_stub/include/faker/ge_model_builder.h"
#include "graph/debug/ge_attr_define.h"
#include "graph/utils/tensor_utils.h"

namespace ge {
namespace {
AstBuildContext &GetOm2DocumentBuilderUtAst() {
  static AstContext ast_ctx;
  static AstBuildContext ast(ast_ctx);
  return ast;
}

template <typename T, typename = void>
struct HasIsAllKernelMember : std::false_type {};

template <typename T>
struct HasIsAllKernelMember<T, std::void_t<decltype(std::declval<T &>().is_all_kernel)>> : std::true_type {};

template <typename T, typename = void>
struct HasIsAicpuMember : std::false_type {};

template <typename T>
struct HasIsAicpuMember<T, std::void_t<decltype(std::declval<T &>().is_aicpu)>> : std::true_type {};

template <typename T, typename = void>
struct HasLegacyLaunchAssembler : std::false_type {};

template <typename T>
struct HasLegacyLaunchAssembler<
    T, std::void_t<decltype(&T::AssembleLaunchKernelConfig)>> : std::true_type {};

template <typename NodeT>
void EmitCodeFromNodes(const std::vector<NodeT *> &nodes, std::stringstream &output) {
  CppEmitter emitter;
  for (const auto *node : nodes) {
    if (node != nullptr) {
      std::string code_content;
      ASSERT_EQ(node->Accept(emitter, code_content), SUCCESS);
      output << code_content << '\n';
    }
  }
}

void ExpectAddrSemanticEq(const AddrSemantic &actual, const AddrSemantic &expected) {
  EXPECT_EQ(actual.kind, expected.kind);
  EXPECT_EQ(actual.memory_app, expected.memory_app);
  EXPECT_EQ(actual.symbol_hint, expected.symbol_hint);
  EXPECT_EQ(actual.mem_offset, expected.mem_offset);
  EXPECT_EQ(actual.byte_size, expected.byte_size);
  EXPECT_EQ(actual.compile_state_io_addr_offset, expected.compile_state_io_addr_offset);
  EXPECT_EQ(actual.is_reused_from_upstream, expected.is_reused_from_upstream);
}

void ExpectAddrSemanticVecEq(const std::vector<AddrSemantic> &actual, const std::vector<AddrSemantic> &expected) {
  ASSERT_EQ(actual.size(), expected.size());
  for (size_t i = 0U; i < actual.size(); ++i) {
    ExpectAddrSemanticEq(actual[i], expected[i]);
  }
}

OpDescPtr FindOpDescById(const GeModelPtr &ge_model, const int64_t op_index) {
  if ((ge_model == nullptr) || (ge_model->GetGraph() == nullptr)) {
    return nullptr;
  }
  for (const auto &node : ge_model->GetGraph()->GetAllNodes()) {
    if (node == nullptr) {
      continue;
    }
    const auto op_desc = node->GetOpDesc();
    if ((op_desc != nullptr) && (op_desc->GetId() == op_index)) {
      return op_desc;
    }
  }
  return nullptr;
}

GeRootModelPtr CreateGeRootModelWithAicoreOp() {
  auto graph = gert::ShareGraph::AicoreStaticGraph();
  graph->TopologicalSorting();
  gert::GeModelBuilder builder(graph);
  auto ge_root_model =
      builder
          .AddTaskDef("Add",
                      gert::AiCoreTaskDefFaker("add_stub").ArgsFormat("{i_instance0*}{i_instance1*}{o_instance0*}{ws0*}"))
          .FakeTbeBin({"Add"})
          .BuildGeRootModel();
  auto &compute_graph = ge_root_model->GetRootGraph();

  compute_graph->SetGraphUnknownFlag(false);
  for (const auto &node : compute_graph->GetDirectNode()) {
    auto op_desc = node->GetOpDesc();
    if (op_desc == nullptr) {
      return nullptr;
    }
    if (op_desc->GetType() == DATA) {
      op_desc->SetOutputOffset({1024});
    } else if (op_desc->GetType() == NETOUTPUT) {
      op_desc->SetInputOffset({1024});
    } else {
      op_desc->AppendIrInput("x1", kIrInputRequired);
      op_desc->AppendIrInput("x2", kIrInputRequired);
      op_desc->AppendIrOutput("y", kIrOutputRequired);
      op_desc->SetInputOffset(std::vector<int64_t>(op_desc->GetInputsSize(), 1024));
      op_desc->SetOutputOffset(std::vector<int64_t>(op_desc->GetOutputsSize(), 1024));
      op_desc->SetWorkspaceBytes(std::vector<int64_t>(1, 64));
      op_desc->SetWorkspace(std::vector<int64_t>(1, 0));
    }
  }

  const auto ge_model = ge_root_model->GetSubgraphInstanceNameToModel().begin()->second;
  std::vector<uint64_t> weights_value(64, 1024);
  const size_t weight_size = weights_value.size() * sizeof(uint64_t);
  ge_model->SetWeight(Buffer::CopyFrom(reinterpret_cast<uint8_t *>(weights_value.data()), weight_size));

  (void)AttrUtils::SetInt(ge_model, ATTR_MODEL_MEMORY_SIZE, 2048);
  (void)AttrUtils::SetInt(ge_model, ATTR_MODEL_WEIGHT_SIZE, weight_size);
  (void)AttrUtils::SetInt(ge_model, ATTR_MODEL_STREAM_NUM, 1);
  return ge_root_model;
}

GeRootModelPtr CreateGeRootModelWithAicoreOp2() {
  auto graph = gert::ShareGraph::AicoreStaticGraph();
  graph->TopologicalSorting();
  for (const auto &node : graph->GetDirectNode()) {
    auto op_desc = node->GetOpDesc();
    if ((op_desc != nullptr) && (op_desc->GetType() == "Add")) {
      op_desc->AppendIrInput("x1", kIrInputRequired);
      op_desc->AppendIrInput("x2", kIrInputRequired);
      op_desc->AppendIrOutput("y", kIrOutputRequired);
    }
  }
  gert::GeModelBuilder builder(graph);
  auto ge_root_model =
      builder.AddTaskDef("Add", gert::AiCoreTaskDefFaker("add_stub").ArgsFormat("{i0*}{i1*}{o0*}{ws0*}"))
          .FakeTbeBin({"Add"})
          .BuildGeRootModel();
  auto &compute_graph = ge_root_model->GetRootGraph();

  compute_graph->SetGraphUnknownFlag(false);
  for (const auto &node : compute_graph->GetDirectNode()) {
    auto op_desc = node->GetOpDesc();
    if (op_desc == nullptr) {
      return nullptr;
    }
    if (op_desc->GetType() == DATA) {
      op_desc->SetOutputOffset({1024});
    } else if (op_desc->GetType() == NETOUTPUT) {
      op_desc->SetInputOffset({1024});
    } else {
      op_desc->SetInputOffset(std::vector<int64_t>(op_desc->GetInputsSize(), 1024));
      op_desc->SetOutputOffset(std::vector<int64_t>(op_desc->GetOutputsSize(), 1024));
      op_desc->SetWorkspaceBytes(std::vector<int64_t>(1, 64));
      op_desc->SetWorkspace(std::vector<int64_t>(1, 0));
    }
  }

  const auto ge_model = ge_root_model->GetSubgraphInstanceNameToModel().begin()->second;
  std::vector<uint64_t> weights_value(64, 1024);
  const size_t weight_size = weights_value.size() * sizeof(uint64_t);
  ge_model->SetWeight(Buffer::CopyFrom(reinterpret_cast<uint8_t *>(weights_value.data()), weight_size));

  (void)AttrUtils::SetInt(ge_model, ATTR_MODEL_MEMORY_SIZE, 2048);
  (void)AttrUtils::SetInt(ge_model, ATTR_MODEL_WEIGHT_SIZE, weight_size);
  (void)AttrUtils::SetInt(ge_model, ATTR_MODEL_STREAM_NUM, 1);
  return ge_root_model;
}

GeRootModelPtr CreateGeRootModelWithConstInputOp() {
  GeRootModelPtr ge_root_model = CreateGeRootModelWithAicoreOp();
  if (ge_root_model == nullptr) {
    return nullptr;
  }
  const auto &name_to_ge_model = ge_root_model->GetSubgraphInstanceNameToModel();
  if (name_to_ge_model.empty()) {
    return nullptr;
  }
  const auto ge_model = name_to_ge_model.begin()->second;
  const auto compute_graph = ge_model->GetGraph();
  if (compute_graph == nullptr) {
    return nullptr;
  }
  std::vector<uint8_t> weights_value(256 * 1024, 0);
  const size_t weight_size = weights_value.size();
  ge_model->SetWeight(Buffer::CopyFrom(weights_value.data(), weight_size));
  (void)AttrUtils::SetInt(ge_model, ATTR_MODEL_WEIGHT_SIZE, weight_size);
  for (const auto &node : compute_graph->GetDirectNode()) {
    auto op_desc = node->GetOpDesc();
    if ((op_desc == nullptr) || (op_desc->GetType() != "Add")) {
      continue;
    }
    op_desc->SetIsInputConst({true, false});
    auto input_desc = op_desc->MutableInputDesc(0);
    if (input_desc == nullptr) {
      return nullptr;
    }
    (void)TensorUtils::SetDataOffset(*input_desc, 128);
  }
  return ge_root_model;
}

GeRootModelPtr CreateGeRootModelWithAicoreOpOfDynamicIo() {
  auto graph = std::make_shared<ComputeGraph>("g1");
  GeTensorDesc tensor_desc(GeShape({1, 1, 224, 224}), FORMAT_NCHW, DT_FLOAT);
  auto data_x_desc = std::make_shared<OpDesc>("data_x", DATA);
  (void)data_x_desc->AddOutputDesc(tensor_desc);
  auto data_x = graph->AddNode(data_x_desc);
  auto data_dx_desc = std::make_shared<OpDesc>("data_dx", DATA);
  (void)data_dx_desc->AddOutputDesc(tensor_desc);
  auto data_dx = graph->AddNode(data_dx_desc);
  auto op_desc = std::make_shared<OpDesc>("add1", "Add");
  (void)op_desc->AddInputDesc("x", tensor_desc);
  (void)op_desc->AddDynamicInputDesc("dx", 1);
  (void)op_desc->AddDynamicOutputDesc("dy", 1);
  op_desc->AppendIrInput("x", kIrInputRequired);
  op_desc->AppendIrInput("dx", kIrInputDynamic);
  op_desc->AppendIrOutput("dy", kIrOutputDynamic);
  if (op_desc->GetInputsSize() > 1U) {
    (void)op_desc->UpdateInputDesc(1U, tensor_desc);
  }
  if (op_desc->GetOutputsSize() > 0U) {
    (void)op_desc->UpdateOutputDesc(0U, tensor_desc);
  }
  auto dynamic_node = graph->AddNode(op_desc);
  auto netoutput_desc = std::make_shared<OpDesc>("netoutput", NETOUTPUT);
  (void)netoutput_desc->AddInputDesc(tensor_desc);
  auto netoutput = graph->AddNode(netoutput_desc);
  if ((data_x == nullptr) || (data_dx == nullptr) || (dynamic_node == nullptr) || (netoutput == nullptr)) {
    return nullptr;
  }
  GraphUtils::AddEdge(data_x->GetOutDataAnchor(0), dynamic_node->GetInDataAnchor(0));
  GraphUtils::AddEdge(data_dx->GetOutDataAnchor(0), dynamic_node->GetInDataAnchor(1));
  GraphUtils::AddEdge(dynamic_node->GetOutDataAnchor(0), netoutput->GetInDataAnchor(0));
  graph->TopologicalSorting();
  gert::GeModelBuilder builder(graph);
  auto ge_root_model =
      builder.AddTaskDef("Add", gert::AiCoreTaskDefFaker("add_stub").ArgsFormat("{i_desc0}{i_desc1}{o_desc0}"))
          .FakeTbeBin({"Add"})
          .BuildGeRootModel();
  auto &compute_graph = ge_root_model->GetRootGraph();

  compute_graph->SetGraphUnknownFlag(false);
  for (const auto &node : compute_graph->GetDirectNode()) {
    op_desc = node->GetOpDesc();
    if (op_desc == nullptr) {
      return nullptr;
    }
    if (op_desc->GetType() == DATA) {
      op_desc->SetOutputOffset({1024});
    } else if (op_desc->GetType() == NETOUTPUT) {
      op_desc->SetInputOffset({1024});
    } else {
      op_desc->SetInputOffset(std::vector<int64_t>(op_desc->GetInputsSize(), 1024));
      op_desc->SetOutputOffset(std::vector<int64_t>(op_desc->GetOutputsSize(), 1024));
    }
  }

  const auto ge_model = ge_root_model->GetSubgraphInstanceNameToModel().begin()->second;
  std::vector<uint64_t> weights_value(64, 1024);
  const size_t weight_size = weights_value.size() * sizeof(uint64_t);
  ge_model->SetWeight(Buffer::CopyFrom(reinterpret_cast<uint8_t *>(weights_value.data()), weight_size));
  (void)AttrUtils::SetInt(ge_model, ATTR_MODEL_MEMORY_SIZE, 2048);
  (void)AttrUtils::SetInt(ge_model, ATTR_MODEL_WEIGHT_SIZE, weight_size);
  (void)AttrUtils::SetInt(ge_model, ATTR_MODEL_STREAM_NUM, 1);
  return ge_root_model;
}

GeRootModelPtr CreateGeRootModelWithConstInputsInTaskOrder() {
  auto graph = gert::ShareGraph::Aicpu4thGraph();
  graph->TopologicalSorting();
  gert::GeModelBuilder builder(graph);
  gert::AiCpuCCTaskDefFaker aicpu_task_def_faker;
  auto ge_root_model = builder.AddTaskDef("add2", aicpu_task_def_faker.SetNeedMemcpy(false))
                              .AddTaskDef("add1", aicpu_task_def_faker.SetNeedMemcpy(false))
                              .BuildGeRootModel();
  auto &compute_graph = ge_root_model->GetRootGraph();

  compute_graph->SetGraphUnknownFlag(false);
  for (const auto &node : compute_graph->GetDirectNode()) {
    auto op_desc = node->GetOpDesc();
    if (op_desc == nullptr) {
      return nullptr;
    }
    if (op_desc->GetType() == DATA) {
      op_desc->SetOutputOffset({1024});
    } else if (op_desc->GetType() == NETOUTPUT) {
      op_desc->SetInputOffset({1024});
    } else {
      op_desc->SetInputOffset(std::vector<int64_t>(op_desc->GetInputsSize(), 1024));
      op_desc->SetOutputOffset(std::vector<int64_t>(op_desc->GetOutputsSize(), 1024));
      if (node->GetName() == "add1") {
        op_desc->SetIsInputConst({true, false});
        auto input_desc = op_desc->MutableInputDesc(0);
        if (input_desc == nullptr) {
          return nullptr;
        }
        (void)TensorUtils::SetDataOffset(*input_desc, 128);
      } else if (node->GetName() == "add2") {
        op_desc->SetIsInputConst({true, false});
        auto input_desc = op_desc->MutableInputDesc(0);
        if (input_desc == nullptr) {
          return nullptr;
        }
        (void)TensorUtils::SetDataOffset(*input_desc, 256);
      }
    }
  }

  const auto ge_model = ge_root_model->GetSubgraphInstanceNameToModel().begin()->second;
  auto *model_task_def = ge_model->GetModelTaskDefPtr().get();
  if (model_task_def != nullptr) {
    for (int32_t i = 0; i < model_task_def->task_size(); ++i) {
      auto *task_def = model_task_def->mutable_task(i);
      if ((task_def != nullptr) && task_def->has_kernel()) {
        task_def->mutable_kernel()->mutable_context()->set_kernel_type(6U);
      }
    }
  }
  std::vector<uint64_t> weights_value(64, 1024);
  size_t weight_size = weights_value.size() * sizeof(uint64_t);
  ge_model->SetWeight(Buffer::CopyFrom(reinterpret_cast<uint8_t *>(weights_value.data()), weight_size));
  std::vector<uint8_t> expanded_weights(256 * 1024, 0);
  weight_size = expanded_weights.size();
  ge_model->SetWeight(Buffer::CopyFrom(expanded_weights.data(), weight_size));

  (void)AttrUtils::SetInt(ge_model, ATTR_MODEL_MEMORY_SIZE, 2048);
  (void)AttrUtils::SetInt(ge_model, ATTR_MODEL_WEIGHT_SIZE, weight_size);
  (void)AttrUtils::SetInt(ge_model, ATTR_MODEL_STREAM_NUM, 1);
  return ge_root_model;
}

GeRootModelPtr CreateGeRootModelWithAicpuOp() {
  auto graph = gert::ShareGraph::Aicpu4thGraph();
  graph->TopologicalSorting();
  gert::GeModelBuilder builder(graph);
  gert::AiCpuCCTaskDefFaker aicpu_task_def_faker;
  auto ge_root_model = builder.AddTaskDef("add1", aicpu_task_def_faker.SetNeedMemcpy(false))
                              .AddTaskDef("add2", aicpu_task_def_faker.SetNeedMemcpy(false))
                              .BuildGeRootModel();
  auto &compute_graph = ge_root_model->GetRootGraph();

  compute_graph->SetGraphUnknownFlag(false);
  for (const auto &node : compute_graph->GetDirectNode()) {
    auto op_desc = node->GetOpDesc();
    if (op_desc == nullptr) {
      return nullptr;
    }
    if (op_desc->GetType() == DATA) {
      op_desc->SetOutputOffset({1024});
    } else if (op_desc->GetType() == NETOUTPUT) {
      op_desc->SetInputOffset({1024});
    } else {
      op_desc->SetInputOffset(std::vector<int64_t>(op_desc->GetInputsSize(), 1024));
      op_desc->SetOutputOffset(std::vector<int64_t>(op_desc->GetOutputsSize(), 1024));
    }
  }

  const auto ge_model = ge_root_model->GetSubgraphInstanceNameToModel().begin()->second;
  auto *model_task_def = ge_model->GetModelTaskDefPtr().get();
  if (model_task_def != nullptr) {
    for (int32_t i = 0; i < model_task_def->task_size(); ++i) {
      auto *task_def = model_task_def->mutable_task(i);
      if ((task_def != nullptr) && task_def->has_kernel()) {
        task_def->mutable_kernel()->mutable_context()->set_kernel_type(6U);
      }
    }
  }
  std::vector<uint64_t> weights_value(64, 1024);
  const size_t weight_size = weights_value.size() * sizeof(uint64_t);
  ge_model->SetWeight(Buffer::CopyFrom(reinterpret_cast<uint8_t *>(weights_value.data()), weight_size));

  (void)AttrUtils::SetInt(ge_model, ATTR_MODEL_MEMORY_SIZE, 2048);
  (void)AttrUtils::SetInt(ge_model, ATTR_MODEL_WEIGHT_SIZE, weight_size);
  (void)AttrUtils::SetInt(ge_model, ATTR_MODEL_STREAM_NUM, 1);
  return ge_root_model;
}

GeRootModelPtr CreateGeRootModelWithAicoreChainOp() {
  auto graph = gert::ShareGraph::Aicpu4thGraph();
  graph->TopologicalSorting();
  gert::GeModelBuilder builder(graph);
  auto ge_root_model = builder.AddTaskDef(
                                  "add1",
                                  gert::AiCoreTaskDefFaker("add_stub").ArgsFormat(
                                      "{i_instance0*}{i_instance1*}{o_instance0*}{ws0*}"))
                              .AddTaskDef(
                                  "add2",
                                  gert::AiCoreTaskDefFaker("add_stub").ArgsFormat(
                                      "{i_instance0*}{i_instance1*}{o_instance0*}{ws0*}"))
                              .FakeTbeBin({"Add"})
                              .BuildGeRootModel();
  auto &compute_graph = ge_root_model->GetRootGraph();

  compute_graph->SetGraphUnknownFlag(false);
  for (const auto &node : compute_graph->GetDirectNode()) {
    auto op_desc = node->GetOpDesc();
    if (op_desc == nullptr) {
      return nullptr;
    }
    if (op_desc->GetType() == DATA) {
      op_desc->SetOutputOffset({1024});
    } else if (op_desc->GetType() == NETOUTPUT) {
      op_desc->SetInputOffset({1024});
    } else {
      op_desc->AppendIrInput("x1", kIrInputRequired);
      op_desc->AppendIrInput("x2", kIrInputRequired);
      op_desc->AppendIrOutput("y", kIrOutputRequired);
      op_desc->SetInputOffset(std::vector<int64_t>(op_desc->GetInputsSize(), 1024));
      op_desc->SetOutputOffset(std::vector<int64_t>(op_desc->GetOutputsSize(), 1024));
      op_desc->SetWorkspaceBytes(std::vector<int64_t>(1, 64));
      op_desc->SetWorkspace(std::vector<int64_t>(1, 0));
    }
  }

  const auto ge_model = ge_root_model->GetSubgraphInstanceNameToModel().begin()->second;
  std::vector<uint64_t> weights_value(64, 1024);
  const size_t weight_size = weights_value.size() * sizeof(uint64_t);
  ge_model->SetWeight(Buffer::CopyFrom(reinterpret_cast<uint8_t *>(weights_value.data()), weight_size));
  (void)AttrUtils::SetInt(ge_model, ATTR_MODEL_MEMORY_SIZE, 2048);
  (void)AttrUtils::SetInt(ge_model, ATTR_MODEL_WEIGHT_SIZE, weight_size);
  (void)AttrUtils::SetInt(ge_model, ATTR_MODEL_STREAM_NUM, 1);
  return ge_root_model;
}

GeRootModelPtr CreateGeRootModelWithSimpleTasksAndStub() {
  GeRootModelPtr ge_root_model = CreateGeRootModelWithAicoreOp();
  if (ge_root_model == nullptr) {
    return nullptr;
  }
  const auto &name_to_ge_model = ge_root_model->GetSubgraphInstanceNameToModel();
  if (name_to_ge_model.empty()) {
    return nullptr;
  }
  const auto ge_model = name_to_ge_model.begin()->second;
  auto *model_task_def = ge_model->GetModelTaskDefPtr().get();
  if ((model_task_def == nullptr) || (model_task_def->task_size() == 0)) {
    return nullptr;
  }

  const int64_t add_op_index = model_task_def->task(0).kernel().context().op_index();
  auto *fusion_start_task = model_task_def->add_task();
  auto *fusion_end_task = model_task_def->add_task();
  auto *end_graph_task = model_task_def->add_task();
  auto *memcpy_async_task = model_task_def->add_task();
  if ((fusion_start_task == nullptr) || (fusion_end_task == nullptr) || (end_graph_task == nullptr) ||
      (memcpy_async_task == nullptr)) {
    return nullptr;
  }

  fusion_start_task->set_type(static_cast<uint32_t>(ModelTaskType::MODEL_TASK_FUSION_START));
  fusion_start_task->set_stream_id(1U);

  fusion_end_task->set_type(static_cast<uint32_t>(ModelTaskType::MODEL_TASK_FUSION_END));
  fusion_end_task->set_stream_id(2U);

  end_graph_task->set_type(static_cast<uint32_t>(ModelTaskType::MODEL_TASK_END_GRAPH));
  end_graph_task->set_stream_id(3U);

  memcpy_async_task->set_type(static_cast<uint32_t>(ModelTaskType::MODEL_TASK_MEMCPY_ASYNC));
  memcpy_async_task->set_stream_id(4U);
  memcpy_async_task->mutable_memcpy_async()->set_op_index(static_cast<uint32_t>(add_op_index));
  return ge_root_model;
}

GeRootModelPtr CreateGeRootModelWithRuntimeAttrs() {
  GeRootModelPtr ge_root_model = CreateGeRootModelWithAicoreOp();
  if (ge_root_model == nullptr) {
    return nullptr;
  }
  const auto &name_to_ge_model = ge_root_model->GetSubgraphInstanceNameToModel();
  if (name_to_ge_model.empty()) {
    return nullptr;
  }
  const auto ge_model = name_to_ge_model.begin()->second;
  (void)AttrUtils::SetInt(ge_model, ATTR_MODEL_NOTIFY_NUM, 2);
  (void)AttrUtils::SetInt(ge_model, ATTR_MODEL_EVENT_NUM, 3);
  (void)AttrUtils::SetInt(ge_model, ATTR_MODEL_LABEL_NUM, 4);
  return ge_root_model;
}

GeRootModelPtr CreateGeRootModelWithoutDataAttrIndex() {
  GeRootModelPtr ge_root_model = CreateGeRootModelWithAicoreOp();
  if (ge_root_model == nullptr) {
    return nullptr;
  }
  const auto &name_to_ge_model = ge_root_model->GetSubgraphInstanceNameToModel();
  if (name_to_ge_model.empty()) {
    return nullptr;
  }
  const auto ge_model = name_to_ge_model.begin()->second;
  const auto compute_graph = ge_model->GetGraph();
  if (compute_graph == nullptr) {
    return nullptr;
  }
  for (const auto &node : compute_graph->GetDirectNode()) {
    auto op_desc = node->GetOpDesc();
    if ((op_desc == nullptr) || (op_desc->GetType() != DATA)) {
      continue;
    }
    (void)op_desc->DelAttr(ATTR_NAME_INDEX);
    break;
  }
  return ge_root_model;
}

GeRootModelPtr CreateGeRootModelWithReorderedDataAttrIndex() {
  GeRootModelPtr ge_root_model = CreateGeRootModelWithAicoreOp();
  if (ge_root_model == nullptr) {
    return nullptr;
  }
  const auto &name_to_ge_model = ge_root_model->GetSubgraphInstanceNameToModel();
  if (name_to_ge_model.empty()) {
    return nullptr;
  }
  const auto ge_model = name_to_ge_model.begin()->second;
  const auto compute_graph = ge_model->GetGraph();
  if (compute_graph == nullptr) {
    return nullptr;
  }
  for (const auto &node : compute_graph->GetDirectNode()) {
    auto op_desc = node->GetOpDesc();
    if ((op_desc == nullptr) || (op_desc->GetType() != DATA)) {
      continue;
    }
    if (node->GetName() == "data1") {
      (void)AttrUtils::SetInt(op_desc, ATTR_NAME_INDEX, 1);
      op_desc->SetOutputOffset({2048});
    } else if (node->GetName() == "data2") {
      (void)AttrUtils::SetInt(op_desc, ATTR_NAME_INDEX, 0);
      op_desc->SetOutputOffset({1024});
    }
  }
  return ge_root_model;
}

class CustomFusionStartTaskCodeHandler : public FusionStartTaskCodeHandler {
 public:
  using FusionStartTaskCodeHandler::FusionStartTaskCodeHandler;

  Status Contribute(const TaskSemanticContributeContext &context) override {
    contribute_called_ = true;
    return FusionStartTaskCodeHandler::Contribute(context);
  }

  bool WasContributeCalled() const {
    return contribute_called_;
  }

  void SetSemanticStreamIdForTest(const uint32_t stream_id) {
    header_.stream_id = stream_id;
  }

 private:
  bool contribute_called_{false};
};

class CustomFusionEndTaskCodeHandler : public FusionEndTaskCodeHandler {
 public:
  using FusionEndTaskCodeHandler::FusionEndTaskCodeHandler;

  void SetSemanticStreamIdForTest(const uint32_t stream_id) {
    header_.stream_id = stream_id;
  }
};

class CustomEndGraphTaskCodeHandler : public EndGraphTaskCodeHandler {
 public:
  using EndGraphTaskCodeHandler::EndGraphTaskCodeHandler;

  void SetSemanticStreamIdForTest(const uint32_t stream_id) {
    header_.stream_id = stream_id;
  }
};

Status BuildDocument(const GeRootModelPtr &ge_root_model, Om2Document &doc,
                     std::vector<TaskCodeHandlerPtr> *task_generators_out = nullptr) {
  GE_ASSERT_NOTNULL(ge_root_model);
  const auto &name_to_ge_model = ge_root_model->GetSubgraphInstanceNameToModel();
  GE_ASSERT_TRUE(!name_to_ge_model.empty());
  const auto &ge_model = name_to_ge_model.begin()->second;
  GE_ASSERT_NOTNULL(ge_model);
  const auto &model_task_def = ge_model->GetModelTaskDefPtr();
  GE_ASSERT_NOTNULL(model_task_def);
  std::vector<TaskCodeHandlerPtr> task_generators;
  const size_t task_size = static_cast<size_t>(model_task_def->task_size());
  task_generators.resize(task_size);
  for (size_t i = 0U; i < task_size; ++i) {
    auto task_type = static_cast<ModelTaskType>(model_task_def->task(static_cast<int32_t>(i)).type());
    switch (task_type) {
      case ModelTaskType::MODEL_TASK_KERNEL:
      case ModelTaskType::MODEL_TASK_ALL_KERNEL:
      case ModelTaskType::MODEL_TASK_VECTOR_KERNEL:
      case ModelTaskType::MODEL_TASK_VECTOR_ALL_KERNEL:
      case ModelTaskType::MODEL_TASK_PREPROCESS_KERNEL:
        task_generators[i] = MakeShared<KernelTaskCodeHandler>(GetOm2DocumentBuilderUtAst());
        break;
      case ModelTaskType::MODEL_TASK_KERNEL_EX:
        task_generators[i] = MakeShared<KernelExTaskCodeHandler>(GetOm2DocumentBuilderUtAst());
        break;
      case ModelTaskType::MODEL_TASK_FUSION_START:
        task_generators[i] = MakeShared<FusionStartTaskCodeHandler>(GetOm2DocumentBuilderUtAst());
        break;
      case ModelTaskType::MODEL_TASK_FUSION_END:
        task_generators[i] = MakeShared<FusionEndTaskCodeHandler>(GetOm2DocumentBuilderUtAst());
        break;
      case ModelTaskType::MODEL_TASK_END_GRAPH:
        task_generators[i] = MakeShared<EndGraphTaskCodeHandler>(GetOm2DocumentBuilderUtAst());
        break;
      case ModelTaskType::MODEL_TASK_MEMCPY_ASYNC:
        task_generators[i] = MakeShared<MemcpyAsyncTaskCodeHandler>(GetOm2DocumentBuilderUtAst());
        break;
      default:
        break;
    }
    if (Om2CodegenUtils::IsSupportedTask(task_type)) {
      GE_ASSERT_NOTNULL(task_generators[i], "[UT] Failed to create task code generator from type %d, task index %zu",
                        static_cast<int32_t>(task_type), i);
    }
  }

  Om2DocumentBuilder builder;
  Om2ConstMetas const_metas;
  GE_CHK_STATUS_RET(builder.Build(ge_model, task_generators, doc, const_metas));
  if (task_generators_out != nullptr) {
    *task_generators_out = task_generators;
  }
  return SUCCESS;
}

Status BuildDocumentWithTaskGenerators(const GeRootModelPtr &ge_root_model,
                                       const std::vector<TaskCodeHandlerPtr> &task_generators,
                                       Om2Document &doc) {
  GE_ASSERT_NOTNULL(ge_root_model);
  const auto &name_to_ge_model = ge_root_model->GetSubgraphInstanceNameToModel();
  GE_ASSERT_TRUE(!name_to_ge_model.empty());
  const auto &ge_model = name_to_ge_model.begin()->second;
  GE_ASSERT_NOTNULL(ge_model);
  Om2DocumentBuilder builder;
  Om2ConstMetas const_metas;
  return builder.Build(ge_model, task_generators, doc, const_metas);
}

struct LegacyConstInputEntry {
  int64_t weight_offset{0};
  std::string var_name;
};

Status BuildLegacyConstInputs(const GeRootModelPtr &ge_root_model, std::vector<LegacyConstInputEntry> &const_inputs) {
  GE_ASSERT_NOTNULL(ge_root_model);
  const auto &name_to_ge_model = ge_root_model->GetSubgraphInstanceNameToModel();
  GE_ASSERT_TRUE(!name_to_ge_model.empty());
  const auto &ge_model = name_to_ge_model.begin()->second;
  GE_ASSERT_NOTNULL(ge_model);
  const auto &model_task_def = ge_model->GetModelTaskDefPtr();
  GE_ASSERT_NOTNULL(model_task_def);

  std::unordered_map<int64_t, OpDescPtr> op_desc_by_index;
  for (const auto &node : ge_model->GetGraph()->GetAllNodes()) {
    GE_ASSERT_NOTNULL(node);
    const auto &op_desc = node->GetOpDesc();
    GE_ASSERT_NOTNULL(op_desc);
    op_desc_by_index.emplace(op_desc->GetId(), op_desc);
  }

  std::unordered_map<int64_t, std::string> weight_offset_to_varname;
  const size_t task_size = static_cast<size_t>(model_task_def->task_size());
  for (size_t i = 0U; i < task_size; ++i) {
    TaskCodeHandlerPtr task_generator = nullptr;
    auto task_type = static_cast<ModelTaskType>(model_task_def->task(static_cast<int32_t>(i)).type());
    switch (task_type) {
      case ModelTaskType::MODEL_TASK_KERNEL:
      case ModelTaskType::MODEL_TASK_ALL_KERNEL:
      case ModelTaskType::MODEL_TASK_VECTOR_KERNEL:
      case ModelTaskType::MODEL_TASK_VECTOR_ALL_KERNEL:
      case ModelTaskType::MODEL_TASK_PREPROCESS_KERNEL:
        task_generator = MakeShared<KernelTaskCodeHandler>(GetOm2DocumentBuilderUtAst());
        break;
      case ModelTaskType::MODEL_TASK_KERNEL_EX:
        task_generator = MakeShared<KernelExTaskCodeHandler>(GetOm2DocumentBuilderUtAst());
        break;
      case ModelTaskType::MODEL_TASK_FUSION_START:
        task_generator = MakeShared<FusionStartTaskCodeHandler>(GetOm2DocumentBuilderUtAst());
        break;
      case ModelTaskType::MODEL_TASK_FUSION_END:
        task_generator = MakeShared<FusionEndTaskCodeHandler>(GetOm2DocumentBuilderUtAst());
        break;
      case ModelTaskType::MODEL_TASK_END_GRAPH:
        task_generator = MakeShared<EndGraphTaskCodeHandler>(GetOm2DocumentBuilderUtAst());
        break;
      default:
        break;
    }
    if (task_generator == nullptr) {
      continue;
    }

    const auto &task_def = model_task_def->task(static_cast<int32_t>(i));
    const int64_t op_index = task_generator->ParseOpIndex(task_def);
    if (op_index == kInvalidOpIndex) {
      continue;
    }
    const auto op_desc_it = op_desc_by_index.find(op_index);
    GE_ASSERT_TRUE(op_desc_it != op_desc_by_index.end());
    const auto &op_desc = op_desc_it->second;
    const vector_bit_t &v_is_input_const = op_desc->GetIsInputConst();
    for (size_t input_idx = 0U; input_idx < op_desc->GetAllInputsSize(); ++input_idx) {
      if ((input_idx >= v_is_input_const.size()) || !v_is_input_const[input_idx]) {
        continue;
      }
      const auto tensor_desc = op_desc->MutableInputDesc(static_cast<uint32_t>(input_idx));
      if (tensor_desc == nullptr) {
        continue;
      }
      int64_t data_offset = 0;
      GE_CHK_STATUS(TensorUtils::GetDataOffset(*tensor_desc, data_offset));
      if (weight_offset_to_varname.find(data_offset) != weight_offset_to_varname.end()) {
        continue;
      }
      const std::string var_name = "const_" + std::to_string(weight_offset_to_varname.size());
      const_inputs.push_back(LegacyConstInputEntry{data_offset, var_name});
      weight_offset_to_varname.emplace(data_offset, var_name);
    }
  }
  return SUCCESS;
}

Status BuildLegacyKernelRegistry(const GeRootModelPtr &ge_root_model, KernelRegistrySemantic &kernel_registry,
                                 uint32_t &kernel_bin_num) {
  GE_ASSERT_NOTNULL(ge_root_model);
  const auto &name_to_ge_model = ge_root_model->GetSubgraphInstanceNameToModel();
  GE_ASSERT_TRUE(!name_to_ge_model.empty());
  const auto &ge_model = name_to_ge_model.begin()->second;
  GE_ASSERT_NOTNULL(ge_model);
  const auto &model_task_def = ge_model->GetModelTaskDefPtr();
  GE_ASSERT_NOTNULL(model_task_def);

  std::unordered_map<int64_t, OpDescPtr> op_desc_by_index;
  for (const auto &node : ge_model->GetGraph()->GetAllNodes()) {
    GE_ASSERT_NOTNULL(node);
    const auto &op_desc = node->GetOpDesc();
    GE_ASSERT_NOTNULL(op_desc);
    op_desc_by_index.emplace(op_desc->GetId(), op_desc);
  }

  const size_t task_size = static_cast<size_t>(model_task_def->task_size());
  for (size_t i = 0U; i < task_size; ++i) {
    TaskCodeHandlerPtr task_generator = nullptr;
    auto task_type = static_cast<ModelTaskType>(model_task_def->task(static_cast<int32_t>(i)).type());
    switch (task_type) {
      case ModelTaskType::MODEL_TASK_KERNEL:
      case ModelTaskType::MODEL_TASK_ALL_KERNEL:
      case ModelTaskType::MODEL_TASK_VECTOR_KERNEL:
      case ModelTaskType::MODEL_TASK_VECTOR_ALL_KERNEL:
      case ModelTaskType::MODEL_TASK_PREPROCESS_KERNEL:
        task_generator = MakeShared<KernelTaskCodeHandler>(GetOm2DocumentBuilderUtAst());
        break;
      case ModelTaskType::MODEL_TASK_KERNEL_EX:
        task_generator = MakeShared<KernelExTaskCodeHandler>(GetOm2DocumentBuilderUtAst());
        break;
      default:
        break;
    }
    if ((task_generator == nullptr) || !Om2CodegenUtils::RequireBinaryKernel(task_type)) {
      continue;
    }

    const auto &task_def = model_task_def->task(static_cast<int32_t>(i));
    const int64_t op_index = task_generator->ParseOpIndex(task_def);
    if (op_index == kInvalidOpIndex) {
      continue;
    }
    const auto op_desc_it = op_desc_by_index.find(op_index);
    GE_ASSERT_TRUE(op_desc_it != op_desc_by_index.end());
    const auto &op_desc = op_desc_it->second;
    const auto &kernel_name = task_def.kernel().kernel_name();
    const uint32_t kernel_type = Om2CodegenUtils::IsAllKernel(task_type)
                                     ? task_def.kernel_with_handle().context().kernel_type()
                                     : task_def.kernel().context().kernel_type();
    if (Om2CodegenUtils::IsAllKernel(task_type) ||
        Om2CodegenUtils::IsAICoreKernel(static_cast<ge::ccKernelType>(kernel_type))) {
      if (kernel_registry.func_handle_indices.find(kernel_name) != kernel_registry.func_handle_indices.end()) {
        continue;
      }
      std::string magic;
      GE_CHK_STATUS(Om2CodegenUtils::GetMagic(op_desc, magic));
      const uint32_t func_handle_index = static_cast<uint32_t>(kernel_registry.func_handle_indices.size());
      kernel_registry.binaries.push_back(KernelBinaryRecord{KernelBinaryKind::kAicore,
                                                            kernel_name,
                                                            Om2CodegenUtils::GetKernelNameWithExtension(kernel_name),
                                                            "",
                                                            "",
                                                            "",
                                                            magic,
                                                            func_handle_index});
      kernel_registry.func_handle_indices.emplace(kernel_name, func_handle_index);
      continue;
    }

    if (static_cast<ge::ccKernelType>(kernel_type) == ge::ccKernelType::AI_CPU) {
      const std::string op_type = op_desc->GetType();
      const std::string aicpu_kernel_sign = op_type + kernel_name;
      if (kernel_registry.func_handle_indices.find(aicpu_kernel_sign) != kernel_registry.func_handle_indices.end()) {
        continue;
      }
      const uint32_t func_handle_index = static_cast<uint32_t>(kernel_registry.func_handle_indices.size());
      kernel_registry.binaries.push_back(KernelBinaryRecord{KernelBinaryKind::kAicpu,
                                                            kernel_name,
                                                            "",
                                                            op_type,
                                                            task_def.kernel().so_name(),
                                                            "AICPUKernel",
                                                            "",
                                                            func_handle_index});
      kernel_registry.func_handle_indices.emplace(aicpu_kernel_sign, func_handle_index);
      continue;
    }
    return FAILED;
  }

  kernel_bin_num = static_cast<uint32_t>(kernel_registry.binaries.size());
  return SUCCESS;
}

Status BuildLegacyOpInputEdges(const ComputeGraphPtr &compute_graph,
                               std::unordered_map<int64_t, OpInputEdges> &op_id_to_input_edges) {
  GE_ASSERT_NOTNULL(compute_graph);
  for (const auto &node : compute_graph->GetAllNodes()) {
    const auto &op_desc = node->GetOpDesc();
    GE_ASSERT_NOTNULL(op_desc);
    const int64_t op_id = op_desc->GetId();
    OpInputEdges edges;
    const size_t all_inputs_size = op_desc->GetAllInputsSize();
    edges.input_op_ids.resize(all_inputs_size, kInvalidOpId);
    edges.input_anchor_indices.resize(all_inputs_size, kInvalidAnchorIndex);
    edges.output_var_names.resize(op_desc->GetOutputsSize());
    op_id_to_input_edges[op_id] = edges;
  }
  for (const auto &node : compute_graph->GetAllNodes()) {
    const auto &op_desc = node->GetOpDesc();
    GE_ASSERT_NOTNULL(op_desc);
    const int64_t op_id = op_desc->GetId();
    const auto &in_anchors = node->GetAllInDataAnchorsPtr();
    for (size_t i = 0U; i < in_anchors.size(); ++i) {
      InDataAnchor *in_anchor = in_anchors[i];
      if (in_anchor == nullptr) {
        continue;
      }
      const OutDataAnchorPtr peer_out_anchor = in_anchor->GetPeerOutAnchor();
      if (peer_out_anchor == nullptr) {
        continue;
      }
      Node *src_node = peer_out_anchor->GetOwnerNodeBarePtr();
      GE_ASSERT_NOTNULL(src_node);
      const auto &src_op_desc = src_node->GetOpDesc();
      if (src_op_desc == nullptr) {
        continue;
      }
      op_id_to_input_edges[op_id].input_op_ids[i] = src_op_desc->GetId();
      op_id_to_input_edges[op_id].input_anchor_indices[i] = peer_out_anchor->GetIdx();
    }
  }
  return SUCCESS;
}

struct LegacyKernelLaunchAndArgsInfo {
  TaskSemanticHeader header;
  LaunchCallSemantic launch;
  std::vector<std::string> ordered_arg_symbols;
  uint64_t args_size{0U};
  uint64_t host_offset{0U};
  std::vector<uint64_t> model_io_host_offsets;
  std::vector<int64_t> io_compile_state_offsets;
  std::optional<AicpuArgsSemantic> aicpu_args;
  std::optional<AicpuExtInfoSemantic> aicpu_ext_info;
};

std::vector<std::vector<uint64_t>> BuildLegacyHostArgsOffsets(
    const std::vector<LegacyKernelLaunchAndArgsInfo> &legacy_infos, const std::vector<ModelIoEntry> &model_io_entries) {
  std::unordered_multimap<uint64_t, uint64_t> io_addr_offset_map;
  for (const auto &legacy_info : legacy_infos) {
    GE_ASSERT_TRUE(legacy_info.model_io_host_offsets.size() == legacy_info.io_compile_state_offsets.size());
    for (size_t i = 0U; i < legacy_info.model_io_host_offsets.size(); ++i) {
      io_addr_offset_map.emplace(static_cast<uint64_t>(legacy_info.io_compile_state_offsets[i]),
                                 legacy_info.model_io_host_offsets[i]);
    }
  }

  std::vector<std::vector<uint64_t>> groups;
  groups.reserve(model_io_entries.size());
  for (const auto &entry : model_io_entries) {
    const auto io_addr_offset = static_cast<uint64_t>(entry.memory_offset);
    std::vector<uint64_t> host_offsets;
    const auto ranges = io_addr_offset_map.equal_range(io_addr_offset);
    for (auto it = ranges.first; it != ranges.second; ++it) {
      host_offsets.push_back(it->second);
    }
    std::sort(host_offsets.begin(), host_offsets.end());
    groups.push_back(std::move(host_offsets));
  }
  return groups;
}

Status BuildLegacyKernelLaunchAndArgsInfo(const GeRootModelPtr &ge_root_model,
                                          std::vector<LegacyKernelLaunchAndArgsInfo> &legacy_infos) {
  GE_ASSERT_NOTNULL(ge_root_model);
  const auto &name_to_ge_model = ge_root_model->GetSubgraphInstanceNameToModel();
  GE_ASSERT_TRUE(!name_to_ge_model.empty());
  const auto &ge_model = name_to_ge_model.begin()->second;
  GE_ASSERT_NOTNULL(ge_model);
  const auto compute_graph = ge_model->GetGraph();
  GE_ASSERT_NOTNULL(compute_graph);
  const auto &model_task_def = ge_model->GetModelTaskDefPtr();
  GE_ASSERT_NOTNULL(model_task_def);

  KernelRegistrySemantic legacy_kernel_registry;
  uint32_t legacy_kernel_bin_num = 0U;
  GE_ASSERT_SUCCESS(BuildLegacyKernelRegistry(ge_root_model, legacy_kernel_registry, legacy_kernel_bin_num));

  std::unordered_map<int64_t, OpDescPtr> op_desc_by_index;
  for (const auto &node : compute_graph->GetAllNodes()) {
    GE_ASSERT_NOTNULL(node);
    const auto &op_desc = node->GetOpDesc();
    GE_ASSERT_NOTNULL(op_desc);
    op_desc_by_index.emplace(op_desc->GetId(), op_desc);
  }
  std::unordered_map<int64_t, OpInputEdges> op_id_to_input_edges;
  GE_ASSERT_SUCCESS(BuildLegacyOpInputEdges(compute_graph, op_id_to_input_edges));

  std::unordered_map<int64_t, std::string> weight_offset_to_varname;
  std::vector<LegacyConstInputEntry> const_inputs;
  GE_ASSERT_SUCCESS(BuildLegacyConstInputs(ge_root_model, const_inputs));
  for (const auto &entry : const_inputs) {
    weight_offset_to_varname.emplace(entry.weight_offset, entry.var_name);
  }

  std::set<int64_t> model_io_offsets;
  for (const auto &node : compute_graph->GetDirectNode()) {
    const auto &op_desc = node->GetOpDesc();
    GE_ASSERT_NOTNULL(op_desc);
    if (op_desc->GetType() == DATA) {
      const auto &offsets = op_desc->GetOutputOffset();
      if (!offsets.empty()) {
        model_io_offsets.emplace(offsets[0]);
      }
    } else if (op_desc->GetType() == NETOUTPUT) {
      for (const auto &offset : op_desc->GetInputOffset()) {
        model_io_offsets.emplace(offset);
      }
    }
  }

  uint64_t mem_size = 0U;
  uint64_t weight_size = 0U;
  (void)AttrUtils::GetInt(ge_model, ATTR_MODEL_MEMORY_SIZE, mem_size);
  (void)AttrUtils::GetInt(ge_model, ATTR_MODEL_WEIGHT_SIZE, weight_size);
  RuntimeResourceSemantic runtime_semantic;
  runtime_semantic.total_mem_size = mem_size;
  runtime_semantic.total_weight_size = weight_size;
  ModelIoSemantic model_io_semantic;
  model_io_semantic.io_offsets = model_io_offsets;
  AstContext ast_ctx;
  AstBuildContext ast(ast_ctx);
  uint64_t args_table_index = 0U;
  uint64_t aicpu_task_index = 0U;
  uint64_t next_host_args_offset = 0U;
  for (int32_t i = 0; i < model_task_def->task_size(); ++i) {
    const auto &task_def = model_task_def->task(i);
    const auto task_type = static_cast<ModelTaskType>(task_def.type());
    TaskCodeHandlerPtr task_generator = nullptr;
    switch (task_type) {
      case ModelTaskType::MODEL_TASK_KERNEL:
      case ModelTaskType::MODEL_TASK_ALL_KERNEL:
      case ModelTaskType::MODEL_TASK_VECTOR_KERNEL:
      case ModelTaskType::MODEL_TASK_VECTOR_ALL_KERNEL:
      case ModelTaskType::MODEL_TASK_PREPROCESS_KERNEL:
        task_generator = MakeShared<KernelTaskCodeHandler>(GetOm2DocumentBuilderUtAst());
        break;
      default:
        break;
    }
    if (task_generator == nullptr) {
      continue;
    }
    const int64_t op_index = task_generator->ParseOpIndex(task_def);
    if (op_index == kInvalidOpIndex) {
      continue;
    }
    const auto op_desc_it = op_desc_by_index.find(op_index);
    GE_ASSERT_TRUE(op_desc_it != op_desc_by_index.end());
    const auto &op_desc = op_desc_it->second;
    auto *kernel_generator = dynamic_cast<KernelTaskCodeHandler *>(task_generator.get());
    GE_ASSERT_NOTNULL(kernel_generator);
    uint64_t semantic_args_table_index = args_table_index;
    uint64_t semantic_host_args_offset = next_host_args_offset;
    uint32_t semantic_aicpu_task_count = static_cast<uint32_t>(aicpu_task_index);
    std::unordered_map<int64_t, std::string> fileconst_output_offset_to_varname;
    TaskSemanticContributeContext semantic_context{task_type,
                                                   task_def,
                                                   op_index,
                                                   op_desc,
                                                   &runtime_semantic,
                                                   &model_io_semantic,
                                                   &legacy_kernel_registry.func_handle_indices,
                                                   &weight_offset_to_varname,
                                                   &fileconst_output_offset_to_varname,
                                                   &op_id_to_input_edges,
                                                   &semantic_args_table_index,
                                                   &semantic_host_args_offset,
                                                   &semantic_aicpu_task_count};
    GE_ASSERT_SUCCESS(kernel_generator->Contribute(semantic_context));

    LegacyKernelLaunchAndArgsInfo legacy_info;
    legacy_info.header.task_type = task_type;
    legacy_info.header.op_index = op_index;
    legacy_info.header.op_name = op_desc->GetName();
    legacy_info.header.op_type = op_desc->GetType();
    legacy_info.header.stream_id = task_def.stream_id();

    legacy_info.launch.stream_id = task_def.stream_id();
    if ((task_type == ModelTaskType::MODEL_TASK_VECTOR_ALL_KERNEL) ||
        (task_type == ModelTaskType::MODEL_TASK_VECTOR_KERNEL)) {
      legacy_info.launch.config.engine_type = "ACL_RT_ENGINE_TYPE_AIV";
    }
    bool op_exec_never_timeout = false;
    if (AttrUtils::GetBool(op_desc, public_attr::OP_EXEC_NEVER_TIMEOUT, op_exec_never_timeout) &&
        op_exec_never_timeout) {
      legacy_info.launch.config.time_out = op_exec_never_timeout;
    }
    const uint32_t kernel_type = Om2CodegenUtils::IsAllKernel(task_type)
                                     ? task_def.kernel_with_handle().context().kernel_type()
                                     : task_def.kernel().context().kernel_type();
    if (Om2CodegenUtils::IsAllKernel(task_type)) {
      const auto &kernel_def = task_def.kernel_with_handle();
      legacy_info.launch.config.block_dim_offset = kernel_def.block_dim_offset();
      legacy_info.launch.config.is_block_task_prefetch = kernel_def.is_block_task_prefetch();
      legacy_info.launch.block_dim = kernel_def.block_dim() == 0U ? 1U : kernel_def.block_dim();
      legacy_info.launch.config.schedule_mode = static_cast<uint8_t>(kernel_def.schedule_mode() & 0x00000003U);
    } else {
      const auto &kernel_def = task_def.kernel();
      legacy_info.launch.config.block_dim_offset = kernel_def.block_dim_offset();
      legacy_info.launch.config.is_block_task_prefetch = kernel_def.is_block_task_prefetch();
      legacy_info.launch.block_dim = kernel_def.block_dim() == 0U ? 1U : kernel_def.block_dim();
      if (Om2CodegenUtils::IsAICoreKernel(static_cast<ccKernelType>(kernel_type))) {
        legacy_info.launch.config.schedule_mode = static_cast<uint8_t>(kernel_def.schedule_mode() & 0x00000003U);
      }
    }
    const bool is_aicpu = static_cast<ccKernelType>(kernel_type) == ge::ccKernelType::AI_CPU;
    const std::string kernel_name = task_def.kernel().kernel_name();
    const std::string func_handle_key = is_aicpu ? op_desc->GetType() + kernel_name : kernel_name;
    legacy_info.launch.func_handle_index = legacy_kernel_registry.func_handle_indices.at(func_handle_key);

    GE_ASSERT_SUCCESS(kernel_generator->GenArgsCode(ast));
    const auto *args_table_entry = kernel_generator->GetArgsTableEntry();
    GE_ASSERT_NOTNULL(args_table_entry);
    if (is_aicpu) {
      domi::KernelContext kernel_context;
      uint32_t legacy_args_size = 0U;
      uint32_t legacy_kernel_type = 0U;
      GE_ASSERT_SUCCESS(kernel_generator->GetKernelTaskMeta(task_def, kernel_context, legacy_args_size,
                                                            legacy_kernel_type));
      legacy_info.args_size = args_table_entry->args_size;
      legacy_info.host_offset = args_table_entry->host_offset;
      const auto &args = task_def.kernel().args();
      legacy_info.aicpu_args.emplace();
      legacy_info.aicpu_args->args_size = legacy_args_size;
      legacy_info.aicpu_args->args_buffer.assign(args.begin(), args.end());

      const auto &ext_info = task_def.kernel().kernel_ext_info();
      std::vector<uint8_t> ext_info_buffer(ext_info.begin(), ext_info.end());
      int32_t session_info_offset = -1;
      GE_ASSERT_SUCCESS(kernel_generator->InitAicpuTaskExtInfo(ext_info_buffer.data(), ext_info_buffer.size(), op_desc,
                                                               session_info_offset));
      legacy_info.aicpu_ext_info.emplace();
      legacy_info.aicpu_ext_info->total_len = ext_info_buffer.size();
      legacy_info.aicpu_ext_info->session_info_offset = session_info_offset;
      legacy_info.aicpu_ext_info->serialized_bytes = std::move(ext_info_buffer);
    } else {
      legacy_info.args_size = args_table_entry->args_size;
      legacy_info.host_offset = args_table_entry->host_offset;
    }
    for (const auto &record : kernel_generator->GetIoAddrRefreshRecords()) {
      if ((record.host_offset >= legacy_info.host_offset) &&
          (record.host_offset < legacy_info.host_offset + legacy_info.args_size)) {
        legacy_info.model_io_host_offsets.push_back(record.host_offset);
        legacy_info.io_compile_state_offsets.push_back(static_cast<int64_t>(record.compile_state_io_addr_offset));
      }
    }

    for (const auto &addr_node : kernel_generator->args_addr_nodes_) {
      legacy_info.ordered_arg_symbols.push_back(addr_node.var_name);
    }
    if (is_aicpu) {
      ++aicpu_task_index;
    }
    ++args_table_index;
    next_host_args_offset = std::max(next_host_args_offset, legacy_info.host_offset + legacy_info.args_size);
    legacy_infos.push_back(std::move(legacy_info));
  }
  return SUCCESS;
}
}  // namespace

class Om2DocumentBuilderUt : public testing::Test {};

TEST_F(Om2DocumentBuilderUt, BuildRuntimeSemantic_Aicore_Ok) {
  GeRootModelPtr ge_root_model = CreateGeRootModelWithAicoreOp();
  ASSERT_NE(ge_root_model, nullptr);
  Om2Document doc;
  ASSERT_EQ(BuildDocument(ge_root_model, doc), SUCCESS);

  EXPECT_EQ(doc.model_name, "g1");
  EXPECT_EQ(doc.runtime.total_mem_size, 2048U);
  EXPECT_EQ(doc.runtime.total_weight_size, 512U);
  EXPECT_EQ(doc.runtime.stream_num, 1U);
  EXPECT_EQ(doc.runtime.notify_num, 0U);
  EXPECT_EQ(doc.runtime.event_num, 0U);
  EXPECT_EQ(doc.runtime.label_num, 0U);
  ASSERT_EQ(doc.runtime.stream_flag_values.size(), 1U);
  EXPECT_EQ(doc.runtime.stream_flag_values[0], "ACL_STREAM_PERSISTENT");
}

TEST_F(Om2DocumentBuilderUt, BuildRuntimeSemantic_WithNotifyEventLabel_Ok) {
  GeRootModelPtr ge_root_model = CreateGeRootModelWithRuntimeAttrs();
  ASSERT_NE(ge_root_model, nullptr);
  Om2Document doc;
  ASSERT_EQ(BuildDocument(ge_root_model, doc), SUCCESS);

  EXPECT_EQ(doc.runtime.total_mem_size, 2048U);
  EXPECT_EQ(doc.runtime.total_weight_size, 512U);
  EXPECT_EQ(doc.runtime.stream_num, 1U);
  EXPECT_EQ(doc.runtime.notify_num, 2U);
  EXPECT_EQ(doc.runtime.event_num, 3U);
  EXPECT_EQ(doc.runtime.label_num, 4U);
  ASSERT_EQ(doc.runtime.stream_flag_values.size(), 1U);
  EXPECT_EQ(doc.runtime.stream_flag_values[0], "ACL_STREAM_PERSISTENT");
}

TEST_F(Om2DocumentBuilderUt, BuildModelIoSemantic_Aicore_Ok) {
  GeRootModelPtr ge_root_model = CreateGeRootModelWithAicoreOp();
  ASSERT_NE(ge_root_model, nullptr);
  Om2Document doc;
  ASSERT_EQ(BuildDocument(ge_root_model, doc), SUCCESS);

  ASSERT_EQ(doc.model_io.input_count, 2U);
  ASSERT_EQ(doc.model_io.output_count, 1U);
  ASSERT_EQ(doc.model_io.entries.size(), 3U);
  EXPECT_EQ(doc.model_io.io_offsets, std::set<int64_t>({1024}));

  EXPECT_EQ(doc.model_io.entries[0].index, 0U);
  EXPECT_EQ(doc.model_io.entries[0].memory_offset, 1024);
  EXPECT_EQ(doc.model_io.entries[0].update_host_args_index, 0U);
  EXPECT_TRUE(doc.model_io.entries[0].is_input);
  EXPECT_TRUE(doc.model_io.entries[0].is_addr_refreshable);

  EXPECT_EQ(doc.model_io.entries[1].index, 1U);
  EXPECT_EQ(doc.model_io.entries[1].memory_offset, 1024);
  EXPECT_EQ(doc.model_io.entries[1].update_host_args_index, 1U);
  EXPECT_TRUE(doc.model_io.entries[1].is_input);
  EXPECT_TRUE(doc.model_io.entries[1].is_addr_refreshable);

  EXPECT_EQ(doc.model_io.entries[2].index, 0U);
  EXPECT_EQ(doc.model_io.entries[2].memory_offset, 1024);
  EXPECT_EQ(doc.model_io.entries[2].update_host_args_index, 2U);
  EXPECT_FALSE(doc.model_io.entries[2].is_input);
  EXPECT_TRUE(doc.model_io.entries[2].is_addr_refreshable);
}

TEST_F(Om2DocumentBuilderUt, BuildModelIoSemantic_WithoutDataAttrIndex_Ok) {
  GeRootModelPtr ge_root_model = CreateGeRootModelWithoutDataAttrIndex();
  ASSERT_NE(ge_root_model, nullptr);
  Om2Document doc;
  ASSERT_EQ(BuildDocument(ge_root_model, doc), SUCCESS);
  ASSERT_EQ(doc.model_io.entries.size(), 3U);
  EXPECT_EQ(doc.model_io.entries[0].index, 0U);
  EXPECT_EQ(doc.model_io.entries[0].update_host_args_index, 0U);
  EXPECT_EQ(doc.model_io.entries[1].index, 1U);
  EXPECT_EQ(doc.model_io.entries[1].update_host_args_index, 1U);
  EXPECT_EQ(doc.model_io.entries[2].index, 0U);
  EXPECT_FALSE(doc.model_io.entries[2].is_input);
}

TEST_F(Om2DocumentBuilderUt, BuildModelIoSemantic_ReorderedDataAttrIndex_Ok) {
  GeRootModelPtr ge_root_model = CreateGeRootModelWithReorderedDataAttrIndex();
  ASSERT_NE(ge_root_model, nullptr);
  Om2Document doc;
  ASSERT_EQ(BuildDocument(ge_root_model, doc), SUCCESS);
  ASSERT_EQ(doc.model_io.entries.size(), 3U);
  EXPECT_EQ(doc.model_io.entries[0].index, 0U);
  EXPECT_EQ(doc.model_io.entries[0].memory_offset, 1024);
  EXPECT_EQ(doc.model_io.entries[0].update_host_args_index, 0U);
  EXPECT_EQ(doc.model_io.entries[1].index, 1U);
  EXPECT_EQ(doc.model_io.entries[1].memory_offset, 2048);
  EXPECT_EQ(doc.model_io.entries[1].update_host_args_index, 1U);
  EXPECT_EQ(doc.model_io.entries[2].index, 0U);
  EXPECT_FALSE(doc.model_io.entries[2].is_input);
}

TEST_F(Om2DocumentBuilderUt, BuildConstInputs_Ok) {
  GeRootModelPtr ge_root_model = CreateGeRootModelWithConstInputOp();
  ASSERT_NE(ge_root_model, nullptr);
  Om2Document doc;
  ASSERT_EQ(BuildDocument(ge_root_model, doc), SUCCESS);

  ASSERT_EQ(doc.const_inputs.size(), 1U);
  EXPECT_EQ(doc.const_inputs[0].const_index, 0U);
  EXPECT_EQ(doc.const_inputs[0].var_name, "const_0");
}

TEST_F(Om2DocumentBuilderUt, BuildConstInputs_FollowsTaskOrder_Ok) {
  GeRootModelPtr ge_root_model = CreateGeRootModelWithConstInputsInTaskOrder();
  ASSERT_NE(ge_root_model, nullptr);
  Om2Document doc;
  ASSERT_EQ(BuildDocument(ge_root_model, doc), SUCCESS);
  std::vector<LegacyConstInputEntry> legacy_const_inputs;
  ASSERT_EQ(BuildLegacyConstInputs(ge_root_model, legacy_const_inputs), SUCCESS);

  ASSERT_EQ(doc.const_inputs.size(), legacy_const_inputs.size());
  for (size_t i = 0U; i < doc.const_inputs.size(); ++i) {
    EXPECT_EQ(doc.const_inputs[i].const_index, i);
    EXPECT_EQ(doc.const_inputs[i].var_name, legacy_const_inputs[i].var_name);
  }
}

TEST_F(Om2DocumentBuilderUt, BuildKernelRegistry_Aicore_Ok) {
  GeRootModelPtr ge_root_model = CreateGeRootModelWithAicoreOp();
  ASSERT_NE(ge_root_model, nullptr);
  Om2Document doc;
  ASSERT_EQ(BuildDocument(ge_root_model, doc), SUCCESS);
  KernelRegistrySemantic legacy_kernel_registry;
  uint32_t legacy_kernel_bin_num = 0U;
  ASSERT_EQ(BuildLegacyKernelRegistry(ge_root_model, legacy_kernel_registry, legacy_kernel_bin_num), SUCCESS);

  ASSERT_EQ(doc.kernel_registry.binaries.size(), legacy_kernel_registry.binaries.size());
  EXPECT_EQ(doc.runtime.kernel_bin_num, legacy_kernel_bin_num);
  EXPECT_EQ(doc.kernel_registry.func_handle_indices, legacy_kernel_registry.func_handle_indices);

  const auto &binary = doc.kernel_registry.binaries[0];
  const auto &legacy_binary = legacy_kernel_registry.binaries[0];
  EXPECT_EQ(binary.kind, KernelBinaryKind::kAicore);
  EXPECT_EQ(binary.kind, legacy_binary.kind);
  EXPECT_EQ(binary.kernel_name, legacy_binary.kernel_name);
  EXPECT_EQ(binary.file_name, legacy_binary.file_name);
  EXPECT_EQ(binary.magic, legacy_binary.magic);
  EXPECT_EQ(binary.func_handle_index, legacy_binary.func_handle_index);
}

TEST_F(Om2DocumentBuilderUt, BuildKernelRegistry_Aicpu_Ok) {
  GeRootModelPtr ge_root_model = CreateGeRootModelWithAicpuOp();
  ASSERT_NE(ge_root_model, nullptr);
  Om2Document doc;
  ASSERT_EQ(BuildDocument(ge_root_model, doc), SUCCESS);
  KernelRegistrySemantic legacy_kernel_registry;
  uint32_t legacy_kernel_bin_num = 0U;
  ASSERT_EQ(BuildLegacyKernelRegistry(ge_root_model, legacy_kernel_registry, legacy_kernel_bin_num), SUCCESS);

  ASSERT_EQ(doc.kernel_registry.binaries.size(), legacy_kernel_registry.binaries.size());
  EXPECT_EQ(doc.runtime.kernel_bin_num, legacy_kernel_bin_num);
  EXPECT_EQ(doc.kernel_registry.func_handle_indices, legacy_kernel_registry.func_handle_indices);

  const auto &binary0 = doc.kernel_registry.binaries[0];
  const auto &legacy_binary0 = legacy_kernel_registry.binaries[0];
  EXPECT_EQ(binary0.kind, KernelBinaryKind::kAicpu);
  EXPECT_EQ(binary0.kind, legacy_binary0.kind);
  EXPECT_EQ(binary0.kernel_name, legacy_binary0.kernel_name);
  EXPECT_EQ(binary0.op_type, legacy_binary0.op_type);
  EXPECT_EQ(binary0.so_name, legacy_binary0.so_name);
  EXPECT_EQ(binary0.op_kernel_lib, legacy_binary0.op_kernel_lib);
  EXPECT_EQ(binary0.func_handle_index, legacy_binary0.func_handle_index);
}

TEST_F(Om2DocumentBuilderUt, BuildTaskSemantics_SimpleTasksAndStub_Ok) {
  GeRootModelPtr ge_root_model = CreateGeRootModelWithSimpleTasksAndStub();
  ASSERT_NE(ge_root_model, nullptr);
  Om2Document doc;
  std::vector<TaskCodeHandlerPtr> task_generators;
  ASSERT_EQ(BuildDocument(ge_root_model, doc, &task_generators), SUCCESS);

  ASSERT_EQ(task_generators.size(), 5U);

  const auto *kernel_generator = dynamic_cast<KernelTaskCodeHandler *>(task_generators[0].get());
  ASSERT_NE(kernel_generator, nullptr);
  const auto &kernel_task = kernel_generator->GetTaskSemantic();
  ASSERT_TRUE(kernel_task.args_table_entry.has_value());
  EXPECT_EQ(kernel_task.launch.stream_id, 0U);
  EXPECT_EQ(kernel_task.launch.func_handle_index, 0U);
  EXPECT_EQ(kernel_task.task_type, ModelTaskType::MODEL_TASK_KERNEL);
  EXPECT_TRUE(Om2CodegenUtils::IsAICoreKernel(kernel_task.kernel_type));

  const auto *fusion_start_generator = dynamic_cast<FusionStartTaskCodeHandler *>(task_generators[1].get());
  ASSERT_NE(fusion_start_generator, nullptr);

  const auto *fusion_end_generator = dynamic_cast<FusionEndTaskCodeHandler *>(task_generators[2].get());
  ASSERT_NE(fusion_end_generator, nullptr);

  const auto *end_graph_generator = dynamic_cast<EndGraphTaskCodeHandler *>(task_generators[3].get());
  ASSERT_NE(end_graph_generator, nullptr);

  const auto *memcpy_async_handler = dynamic_cast<MemcpyAsyncTaskCodeHandler *>(task_generators[4].get());
  ASSERT_NE(memcpy_async_handler, nullptr);
}

TEST_F(Om2DocumentBuilderUt, BuildTaskSemantics_AicpuTaskCount_Ok) {
  GeRootModelPtr ge_root_model = CreateGeRootModelWithAicpuOp();
  ASSERT_NE(ge_root_model, nullptr);
  Om2Document doc;
  std::vector<TaskCodeHandlerPtr> task_generators;
  ASSERT_EQ(BuildDocument(ge_root_model, doc, &task_generators), SUCCESS);

  EXPECT_EQ(doc.aicpu_task_count, 2U);
  ASSERT_EQ(task_generators.size(), 2U);
  const auto *task0_generator = dynamic_cast<KernelTaskCodeHandler *>(task_generators[0].get());
  const auto *task1_generator = dynamic_cast<KernelTaskCodeHandler *>(task_generators[1].get());
  ASSERT_NE(task0_generator, nullptr);
  ASSERT_NE(task1_generator, nullptr);
  const auto &task0 = task0_generator->GetTaskSemantic();
  const auto &task1 = task1_generator->GetTaskSemantic();
  EXPECT_EQ(task0.task_type, ModelTaskType::MODEL_TASK_KERNEL);
  EXPECT_EQ(task1.task_type, ModelTaskType::MODEL_TASK_KERNEL);
  EXPECT_EQ(task0.kernel_type, ccKernelType::AI_CPU);
  EXPECT_EQ(task1.kernel_type, ccKernelType::AI_CPU);
  EXPECT_EQ(task0.aicpu_task_index, 0U);
  EXPECT_EQ(task1.aicpu_task_index, 1U);
}

TEST_F(Om2DocumentBuilderUt, BuildTaskSemantics_KernelTask_UsesTaskTypeAndKernelType_Ok) {
  EXPECT_FALSE(HasIsAllKernelMember<KernelTaskSemantic>::value);
  EXPECT_FALSE(HasIsAicpuMember<KernelTaskSemantic>::value);
  EXPECT_FALSE(HasLegacyLaunchAssembler<KernelTaskCodeHandler>::value);
}

TEST_F(Om2DocumentBuilderUt, BuildTaskSemantics_UsesGeneratorContribute_Ok) {
  GeRootModelPtr ge_root_model = CreateGeRootModelWithSimpleTasksAndStub();
  ASSERT_NE(ge_root_model, nullptr);
  std::vector<TaskCodeHandlerPtr> task_generators(5U);
  task_generators[0] = MakeShared<KernelTaskCodeHandler>(GetOm2DocumentBuilderUtAst());
  task_generators[1] = MakeShared<CustomFusionStartTaskCodeHandler>(GetOm2DocumentBuilderUtAst());
  task_generators[2] = MakeShared<FusionEndTaskCodeHandler>(GetOm2DocumentBuilderUtAst());
  task_generators[3] = MakeShared<EndGraphTaskCodeHandler>(GetOm2DocumentBuilderUtAst());
  task_generators[4] = MakeShared<MemcpyAsyncTaskCodeHandler>(GetOm2DocumentBuilderUtAst());
  Om2Document doc;
  ASSERT_EQ(BuildDocumentWithTaskGenerators(ge_root_model, task_generators, doc), SUCCESS);

  const auto *fusion_start_generator = dynamic_cast<CustomFusionStartTaskCodeHandler *>(task_generators[1].get());
  ASSERT_NE(fusion_start_generator, nullptr);
  EXPECT_TRUE(fusion_start_generator->WasContributeCalled());
}

TEST_F(Om2DocumentBuilderUt, BuildTaskSemantics_KernelLaunchAndArgs_AicoreFormat_Ok) {
  GeRootModelPtr ge_root_model = CreateGeRootModelWithAicoreOp2();
  ASSERT_NE(ge_root_model, nullptr);
  Om2Document doc;
  std::vector<TaskCodeHandlerPtr> task_generators;
  ASSERT_EQ(BuildDocument(ge_root_model, doc, &task_generators), SUCCESS);
  std::vector<LegacyKernelLaunchAndArgsInfo> legacy_infos;
  ASSERT_EQ(BuildLegacyKernelLaunchAndArgsInfo(ge_root_model, legacy_infos), SUCCESS);

  ASSERT_EQ(legacy_infos.size(), 1U);
  const auto *kernel_generator = dynamic_cast<KernelTaskCodeHandler *>(task_generators[0].get());
  ASSERT_NE(kernel_generator, nullptr);
  const auto &kernel_task = kernel_generator->GetTaskSemantic();
  ASSERT_TRUE(kernel_task.args_table_entry.has_value());

  EXPECT_EQ(kernel_task.launch.block_dim, legacy_infos[0].launch.block_dim);
  EXPECT_EQ(kernel_task.launch.stream_id, legacy_infos[0].launch.stream_id);
  EXPECT_EQ(kernel_task.launch.config.schedule_mode, legacy_infos[0].launch.config.schedule_mode);
  EXPECT_EQ(kernel_task.launch.config.engine_type, legacy_infos[0].launch.config.engine_type);
  EXPECT_EQ(kernel_task.launch.func_handle_index, legacy_infos[0].launch.func_handle_index);
  EXPECT_EQ(kernel_task.args_table_entry->args_size, legacy_infos[0].args_size);
  EXPECT_EQ(kernel_task.args_table_entry->host_offset, legacy_infos[0].host_offset);
  EXPECT_EQ(kernel_task.args_table_entry->table_index, 0U);

  std::vector<std::string> ordered_arg_symbols;
  for (const auto &addr : kernel_task.ordered_arg_values) {
    ordered_arg_symbols.push_back(addr.symbol_hint);
  }
  EXPECT_EQ(ordered_arg_symbols, legacy_infos[0].ordered_arg_symbols);
  std::vector<uint64_t> io_addr_refresh_host_offsets;
  std::vector<int64_t> io_addr_refresh_compile_offsets;
  for (const auto &record : kernel_generator->GetIoAddrRefreshRecords()) {
    io_addr_refresh_host_offsets.push_back(record.host_offset);
    io_addr_refresh_compile_offsets.push_back(static_cast<int64_t>(record.compile_state_io_addr_offset));
  }
  std::sort(io_addr_refresh_host_offsets.begin(), io_addr_refresh_host_offsets.end());
  EXPECT_EQ(io_addr_refresh_host_offsets, legacy_infos[0].model_io_host_offsets);
  EXPECT_EQ(io_addr_refresh_compile_offsets, legacy_infos[0].io_compile_state_offsets);
}

TEST_F(Om2DocumentBuilderUt, BuildTaskSemantics_KernelLaunchAndArgs_DynamicIo_Ok) {
  GeRootModelPtr ge_root_model = CreateGeRootModelWithAicoreOpOfDynamicIo();
  ASSERT_NE(ge_root_model, nullptr);
  Om2Document doc;
  std::vector<TaskCodeHandlerPtr> task_generators;
  ASSERT_EQ(BuildDocument(ge_root_model, doc, &task_generators), SUCCESS);
  std::vector<LegacyKernelLaunchAndArgsInfo> legacy_infos;
  ASSERT_EQ(BuildLegacyKernelLaunchAndArgsInfo(ge_root_model, legacy_infos), SUCCESS);

  ASSERT_EQ(legacy_infos.size(), 1U);
  const auto *kernel_generator = dynamic_cast<KernelTaskCodeHandler *>(task_generators[0].get());
  ASSERT_NE(kernel_generator, nullptr);
  const auto &kernel_task = kernel_generator->GetTaskSemantic();
  ASSERT_TRUE(kernel_task.args_table_entry.has_value());

  std::vector<std::string> ordered_arg_symbols;
  for (const auto &addr : kernel_task.ordered_arg_values) {
    ordered_arg_symbols.push_back(addr.symbol_hint);
  }
  EXPECT_EQ(ordered_arg_symbols, legacy_infos[0].ordered_arg_symbols);
  EXPECT_EQ(kernel_task.args_table_entry->args_size, legacy_infos[0].args_size);
  EXPECT_EQ(kernel_task.args_table_entry->host_offset, legacy_infos[0].host_offset);

  ASSERT_GE(kernel_task.ordered_arg_values.size(), 6U);
  EXPECT_EQ(kernel_task.ordered_arg_values[0].kind, AddrValueKind::kLevel1DescPtr);
  EXPECT_EQ(kernel_task.ordered_arg_values[1].kind, AddrValueKind::kLevel1DescPtr);
  EXPECT_EQ(kernel_task.ordered_arg_values[2].kind, AddrValueKind::kLevel1DescPtr);
  EXPECT_EQ(kernel_task.ordered_arg_values[3].kind, AddrValueKind::kShapeInfoBuffer);
  EXPECT_EQ(kernel_task.ordered_arg_values[4].kind, AddrValueKind::kInputInstance);
  EXPECT_EQ(kernel_task.ordered_arg_values[5].kind, AddrValueKind::kShapeInfoBuffer);
  ASSERT_TRUE(kernel_task.ordered_arg_values[0].level1_target_offset.has_value());
  ASSERT_TRUE(kernel_task.ordered_arg_values[1].level1_target_offset.has_value());
  ASSERT_TRUE(kernel_task.ordered_arg_values[2].level1_target_offset.has_value());
  EXPECT_EQ(*kernel_task.ordered_arg_values[0].level1_target_offset, 0U);
  EXPECT_LT(*kernel_task.ordered_arg_values[0].level1_target_offset,
            *kernel_task.ordered_arg_values[1].level1_target_offset);
  EXPECT_LT(*kernel_task.ordered_arg_values[1].level1_target_offset,
            *kernel_task.ordered_arg_values[2].level1_target_offset);
}

TEST_F(Om2DocumentBuilderUt, BuildTaskSemantics_KernelLaunchAndArgs_Aicpu_Ok) {
  GeRootModelPtr ge_root_model = CreateGeRootModelWithAicpuOp();
  ASSERT_NE(ge_root_model, nullptr);
  Om2Document doc;
  std::vector<TaskCodeHandlerPtr> task_generators;
  ASSERT_EQ(BuildDocument(ge_root_model, doc, &task_generators), SUCCESS);
  std::vector<LegacyKernelLaunchAndArgsInfo> legacy_infos;
  ASSERT_EQ(BuildLegacyKernelLaunchAndArgsInfo(ge_root_model, legacy_infos), SUCCESS);

  ASSERT_EQ(legacy_infos.size(), 2U);
  const auto *task0_generator = dynamic_cast<KernelTaskCodeHandler *>(task_generators[0].get());
  const auto *task1_generator = dynamic_cast<KernelTaskCodeHandler *>(task_generators[1].get());
  ASSERT_NE(task0_generator, nullptr);
  ASSERT_NE(task1_generator, nullptr);
  const auto &task0 = task0_generator->GetTaskSemantic();
  const auto &task1 = task1_generator->GetTaskSemantic();
  ASSERT_TRUE(task0.args_table_entry.has_value());
  ASSERT_TRUE(task1.args_table_entry.has_value());

  const std::vector<const KernelTaskSemantic *> tasks{&task0, &task1};
  for (size_t i = 0U; i < tasks.size(); ++i) {
    std::vector<std::string> ordered_arg_symbols;
    for (const auto &addr : tasks[i]->ordered_arg_values) {
      ordered_arg_symbols.push_back(addr.symbol_hint);
    }
    EXPECT_EQ(tasks[i]->launch.func_handle_index, legacy_infos[i].launch.func_handle_index);
    EXPECT_EQ(tasks[i]->kernel_type, ccKernelType::AI_CPU);
    EXPECT_EQ(tasks[i]->args_table_entry->args_size, legacy_infos[i].args_size);
    EXPECT_EQ(tasks[i]->args_table_entry->host_offset, legacy_infos[i].host_offset);
    EXPECT_EQ(ordered_arg_symbols, legacy_infos[i].ordered_arg_symbols);
    ASSERT_TRUE(tasks[i]->aicpu_args.has_value());
    ASSERT_TRUE(tasks[i]->aicpu_ext_info.has_value());
    ASSERT_TRUE(legacy_infos[i].aicpu_args.has_value());
    ASSERT_TRUE(legacy_infos[i].aicpu_ext_info.has_value());
    EXPECT_EQ(tasks[i]->aicpu_args->args_size, legacy_infos[i].aicpu_args->args_size);
    EXPECT_EQ(tasks[i]->aicpu_args->args_buffer, legacy_infos[i].aicpu_args->args_buffer);
    EXPECT_EQ(tasks[i]->aicpu_ext_info->total_len, legacy_infos[i].aicpu_ext_info->total_len);
    EXPECT_EQ(tasks[i]->aicpu_ext_info->session_info_offset,
              legacy_infos[i].aicpu_ext_info->session_info_offset);
    EXPECT_EQ(tasks[i]->aicpu_ext_info->serialized_bytes,
              legacy_infos[i].aicpu_ext_info->serialized_bytes);
  }
}

TEST_F(Om2DocumentBuilderUt, RenderDistribution_UsesSemanticLaunchAndArgs_Aicore_Ok) {
  GeRootModelPtr ge_root_model = CreateGeRootModelWithAicoreOp2();
  ASSERT_NE(ge_root_model, nullptr);
  Om2Document doc;
  std::vector<TaskCodeHandlerPtr> task_generators;
  ASSERT_EQ(BuildDocument(ge_root_model, doc, &task_generators), SUCCESS);

  ASSERT_EQ(task_generators.size(), 1U);
  auto *kernel_generator = dynamic_cast<KernelTaskCodeHandler *>(task_generators[0].get());
  ASSERT_NE(kernel_generator, nullptr);
  const auto &kernel_task = kernel_generator->GetTaskSemantic();
  ASSERT_TRUE(kernel_task.args_table_entry.has_value());

  const auto &ge_model = ge_root_model->GetSubgraphInstanceNameToModel().begin()->second;
  ASSERT_NE(ge_model, nullptr);
  const auto &task_def = ge_model->GetModelTaskDefPtr()->task(0);
  const auto op_index = kernel_generator->ParseOpIndex(task_def);
  ASSERT_NE(op_index, kInvalidOpIndex);
  const auto op_desc = FindOpDescById(ge_model, op_index);
  ASSERT_NE(op_desc, nullptr);

  AstContext ast_ctx;
  AstBuildContext ast(ast_ctx);
  std::vector<BodyItem> items;
  std::unordered_map<std::string, uint32_t> legacy_func_handle_indices{
      {task_def.kernel().kernel_name(), kernel_task.launch.func_handle_index + 7U}};
  uint64_t legacy_args_table_index = kernel_task.args_table_entry->table_index + 5U;
  ASSERT_EQ(kernel_generator->RenderDistribution(items), SUCCESS);
  const auto nodes = ast.Body(items);
  std::stringstream output;
  EmitCodeFromNodes(nodes, output);
  const auto code = output.str();
  EXPECT_NE(code.find("args_table_.GetArgsInfo(" +
                          std::to_string(kernel_task.args_table_entry->table_index) + ")"),
            std::string::npos);
  EXPECT_EQ(code.find("args_table_.GetArgsInfo(" + std::to_string(legacy_args_table_index) + ")"), std::string::npos);
  EXPECT_NE(code.find("func_handles_[" + std::to_string(kernel_task.launch.func_handle_index) + "]"),
            std::string::npos);
  EXPECT_EQ(code.find("func_handles_[" + std::to_string(legacy_func_handle_indices.begin()->second) + "]"),
            std::string::npos);
}

TEST_F(Om2DocumentBuilderUt, RenderDistribution_UsesSemanticLaunchAndArgs_Aicpu_Ok) {
  GeRootModelPtr ge_root_model = CreateGeRootModelWithAicpuOp();
  ASSERT_NE(ge_root_model, nullptr);
  Om2Document doc;
  std::vector<TaskCodeHandlerPtr> task_generators;
  ASSERT_EQ(BuildDocument(ge_root_model, doc, &task_generators), SUCCESS);

  ASSERT_EQ(task_generators.size(), 2U);
  auto *kernel_generator = dynamic_cast<KernelTaskCodeHandler *>(task_generators[0].get());
  ASSERT_NE(kernel_generator, nullptr);
  const auto &kernel_task = kernel_generator->GetTaskSemantic();
  ASSERT_EQ(kernel_task.task_type, ModelTaskType::MODEL_TASK_KERNEL);
  ASSERT_EQ(kernel_task.kernel_type, ccKernelType::AI_CPU);
  ASSERT_TRUE(kernel_task.args_table_entry.has_value());

  const auto &ge_model = ge_root_model->GetSubgraphInstanceNameToModel().begin()->second;
  ASSERT_NE(ge_model, nullptr);
  const auto &task_def = ge_model->GetModelTaskDefPtr()->task(0);
  const auto op_index = kernel_generator->ParseOpIndex(task_def);
  ASSERT_NE(op_index, kInvalidOpIndex);
  const auto op_desc = FindOpDescById(ge_model, op_index);
  ASSERT_NE(op_desc, nullptr);

  AstContext ast_ctx;
  AstBuildContext ast(ast_ctx);
  std::vector<BodyItem> items;
  const std::string legacy_func_handle_key = op_desc->GetType() + task_def.kernel().kernel_name();
  std::unordered_map<std::string, uint32_t> legacy_func_handle_indices{
      {legacy_func_handle_key, kernel_task.launch.func_handle_index + 9U}};
  uint64_t legacy_args_table_index = kernel_task.args_table_entry->table_index + 6U;
  uint64_t legacy_aicpu_task_index = kernel_task.aicpu_task_index + 8U;
  ASSERT_EQ(kernel_generator->RenderDistribution(items), SUCCESS);
  const auto nodes = ast.Body(items);
  std::stringstream output;
  EmitCodeFromNodes(nodes, output);
  const auto code = output.str();
  EXPECT_NE(code.find("args_table_.GetArgsInfo(" +
                          std::to_string(kernel_task.args_table_entry->table_index) + ")"),
            std::string::npos);
  EXPECT_EQ(code.find("args_table_.GetArgsInfo(" + std::to_string(legacy_args_table_index) + ")"), std::string::npos);
  EXPECT_NE(code.find("func_handles_[" + std::to_string(kernel_task.launch.func_handle_index) + "]"),
            std::string::npos);
  EXPECT_EQ(code.find("func_handles_[" + std::to_string(legacy_func_handle_indices.begin()->second) + "]"),
            std::string::npos);
  EXPECT_NE(code.find("dev_ext_info_mem_ptrs_[" + std::to_string(kernel_task.aicpu_task_index) + "]"),
            std::string::npos);
  EXPECT_EQ(code.find("dev_ext_info_mem_ptrs_[" + std::to_string(legacy_aicpu_task_index) + "]"), std::string::npos);
}

TEST_F(Om2DocumentBuilderUt, AggregateArgsTable_Ok) {
  GeRootModelPtr ge_root_model = CreateGeRootModelWithAicpuOp();
  ASSERT_NE(ge_root_model, nullptr);
  Om2Document doc;
  std::vector<TaskCodeHandlerPtr> task_generators;
  ASSERT_EQ(BuildDocument(ge_root_model, doc, &task_generators), SUCCESS);

  std::vector<LegacyKernelLaunchAndArgsInfo> legacy_infos;
  ASSERT_EQ(BuildLegacyKernelLaunchAndArgsInfo(ge_root_model, legacy_infos), SUCCESS);

  ASSERT_EQ(doc.args_table.entries.size(), legacy_infos.size());
  uint64_t legacy_total_host_args_len = 0UL;
  for (size_t i = 0U; i < legacy_infos.size(); ++i) {
    EXPECT_EQ(doc.args_table.entries[i].table_index, i);
    EXPECT_EQ(doc.args_table.entries[i].args_size, legacy_infos[i].args_size);
    EXPECT_EQ(doc.args_table.entries[i].host_offset, legacy_infos[i].host_offset);
    legacy_total_host_args_len =
        std::max(legacy_total_host_args_len, legacy_infos[i].host_offset + legacy_infos[i].args_size);
  }
  EXPECT_EQ(doc.args_table.total_host_args_len, legacy_total_host_args_len);

  const auto legacy_host_args_offsets = BuildLegacyHostArgsOffsets(legacy_infos, doc.model_io.entries);
  ASSERT_EQ(doc.args_table.host_args_offsets.size(), legacy_host_args_offsets.size());
  for (size_t i = 0U; i < legacy_host_args_offsets.size(); ++i) {
    EXPECT_EQ(doc.args_table.host_args_offsets[i], legacy_host_args_offsets[i]);
  }
}

TEST_F(Om2DocumentBuilderUt, RenderDistribution_UsesSemanticSimpleTaskContribs_Ok) {
  GeRootModelPtr ge_root_model = CreateGeRootModelWithSimpleTasksAndStub();
  ASSERT_NE(ge_root_model, nullptr);
  Om2Document doc;
  std::vector<TaskCodeHandlerPtr> task_generators(5U);
  task_generators[0] = MakeShared<KernelTaskCodeHandler>(GetOm2DocumentBuilderUtAst());
  task_generators[1] = MakeShared<CustomFusionStartTaskCodeHandler>(GetOm2DocumentBuilderUtAst());
  task_generators[2] = MakeShared<CustomFusionEndTaskCodeHandler>(GetOm2DocumentBuilderUtAst());
  task_generators[3] = MakeShared<CustomEndGraphTaskCodeHandler>(GetOm2DocumentBuilderUtAst());
  task_generators[4] = MakeShared<MemcpyAsyncTaskCodeHandler>(GetOm2DocumentBuilderUtAst());
  ASSERT_EQ(BuildDocumentWithTaskGenerators(ge_root_model, task_generators, doc), SUCCESS);
  ASSERT_EQ(task_generators.size(), 5U);

  auto *fusion_start_generator = dynamic_cast<CustomFusionStartTaskCodeHandler *>(task_generators[1].get());
  auto *fusion_end_generator = dynamic_cast<CustomFusionEndTaskCodeHandler *>(task_generators[2].get());
  auto *end_graph_generator = dynamic_cast<CustomEndGraphTaskCodeHandler *>(task_generators[3].get());
  ASSERT_NE(fusion_start_generator, nullptr);
  ASSERT_NE(fusion_end_generator, nullptr);
  ASSERT_NE(end_graph_generator, nullptr);

  fusion_start_generator->SetSemanticStreamIdForTest(11U);
  fusion_end_generator->SetSemanticStreamIdForTest(12U);
  end_graph_generator->SetSemanticStreamIdForTest(13U);

  auto &task_defs = *ge_root_model->GetSubgraphInstanceNameToModel().begin()->second->GetModelTaskDefPtr();
  task_defs.mutable_task(1)->set_stream_id(101U);
  task_defs.mutable_task(2)->set_stream_id(102U);
  task_defs.mutable_task(3)->set_stream_id(103U);

  AstContext ast_ctx;
  AstBuildContext ast(ast_ctx);
  std::vector<BodyItem> items;
  ASSERT_EQ(fusion_start_generator->RenderDistribution(items), SUCCESS);
  ASSERT_EQ(fusion_end_generator->RenderDistribution(items), SUCCESS);
  ASSERT_EQ(end_graph_generator->RenderDistribution(items), SUCCESS);
  const auto nodes = ast.Body(items);

  std::stringstream output;
  EmitCodeFromNodes(nodes, output);
  const std::string code = output.str();
  EXPECT_NE(code.find("KernelFusionStartDistribute(stream_list_[11])"), std::string::npos);
  EXPECT_NE(code.find("KernelFusionEndDistribute(stream_list_[12])"), std::string::npos);
  EXPECT_NE(code.find("EndGraphTaskDistribute(model_handle_, stream_list_[13])"), std::string::npos);
  EXPECT_EQ(code.find("stream_list_[101]"), std::string::npos);
  EXPECT_EQ(code.find("stream_list_[102]"), std::string::npos);
  EXPECT_EQ(code.find("stream_list_[103]"), std::string::npos);
}
}  // namespace ge
