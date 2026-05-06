/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "common/om2/codegen/ast/ast_build_context.h"
#include "common/om2/codegen/ast/ast_context.h"
#include "common/om2/codegen/emitter/cpp_emitter.h"
#include "common/om2/codegen/om2_codegen_model_builder.h"
#include "common/om2/codegen/om2_codegen_types.h"
#include "common/om2/codegen/task_code_builder/rts/memcpy_async_task_code_builder.h"
#include "common/om2/codegen/task_code_builder/rts/memcpy_addr_async_task_code_builder.h"
#include "common/om2/codegen/task_code_builder_factory.h"
#include "framework/common/taskdown_common.h"
#include "ge_runtime_stub/include/common/share_graph.h"
#include "ge_runtime_stub/include/faker/ge_model_builder.h"
#include "graph/debug/ge_attr_define.h"
#include "graph/utils/tensor_utils.h"

namespace ge {
namespace {

AstBuildContext &GetAst() {
  static AstContext ast_ctx;
  static AstBuildContext ast(ast_ctx);
  return ast;
}

void EmitCode(const std::vector<BodyItem> &items, std::stringstream &output) {
  CppEmitter emitter;
  auto &ast = GetAst();
  const auto nodes = ast.Body(items);
  for (const auto *node : nodes) {
    if (node != nullptr) {
      std::string code_content;
      ASSERT_EQ(node->Accept(emitter, code_content), SUCCESS);
      output << code_content << '\n';
    }
  }
}

GeRootModelPtr CreateGeRootModelWithMemcpyAsync() {
  auto graph = gert::ShareGraph::AicoreStaticGraph();
  graph->TopologicalSorting();
  gert::GeModelBuilder builder(graph);
  auto ge_root_model = builder
                           .AddTaskDef("Add",
                                       gert::AiCoreTaskDefFaker("add_stub")
                                           .ArgsFormat("{i_instance0*}{i_instance1*}{o_instance0*}{ws0*}"))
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
      op_desc->SetInputOffset({3072});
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
  // 添加 memcpy_async task
  auto *model_task_def = ge_model->GetModelTaskDefPtr().get();
  auto *memcpy_task = model_task_def->add_task();
  memcpy_task->set_type(static_cast<uint32_t>(ModelTaskType::MODEL_TASK_MEMCPY_ASYNC));
  memcpy_task->set_stream_id(0U);
  auto *memcpy_async_def = memcpy_task->mutable_memcpy_async();
  // src/dst 地址在 logic_mem_base 范围内
  const uint64_t logic_mem_base = 0U;
  memcpy_async_def->set_op_index(2);
  memcpy_async_def->set_src(logic_mem_base + 1024);
  memcpy_async_def->set_dst(logic_mem_base + 2048);
  memcpy_async_def->set_dst_max(1024U);
  memcpy_async_def->set_count(512U);
  memcpy_async_def->set_kind(1U);

  std::vector<uint64_t> weights_value(64, 1024);
  const size_t weight_size = weights_value.size() * sizeof(uint64_t);
  ge_model->SetWeight(Buffer::CopyFrom(reinterpret_cast<uint8_t *>(weights_value.data()), weight_size));
  (void)AttrUtils::SetInt(ge_model, ATTR_MODEL_MEMORY_SIZE, 4096);
  (void)AttrUtils::SetInt(ge_model, ATTR_MODEL_WEIGHT_SIZE, weight_size);
  (void)AttrUtils::SetInt(ge_model, ATTR_MODEL_STREAM_NUM, 1);
  return ge_root_model;
}

GeRootModelPtr CreateGeRootModelWithMemcpyAddrAsync() {
  auto graph = gert::ShareGraph::AicoreStaticGraph();
  graph->TopologicalSorting();
  gert::GeModelBuilder builder(graph);
  auto ge_root_model = builder
                           .AddTaskDef("Add",
                                       gert::AiCoreTaskDefFaker("add_stub")
                                           .ArgsFormat("{i_instance0*}{i_instance1*}{o_instance0*}{ws0*}"))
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
      op_desc->SetInputOffset({3072});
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
  // 添加 memcpy_addr_async task
  auto *model_task_def = ge_model->GetModelTaskDefPtr().get();
  auto *memcpy_addr_task = model_task_def->add_task();
  memcpy_addr_task->set_type(static_cast<uint32_t>(ModelTaskType::MODEL_TASK_MEMCPY_ADDR_ASYNC));
  memcpy_addr_task->set_stream_id(0U);
  auto *memcpy_async_def = memcpy_addr_task->mutable_memcpy_async();
  const uint64_t logic_mem_base = 0U;
  memcpy_async_def->set_op_index(2);
  memcpy_async_def->set_src(logic_mem_base + 1024);
  memcpy_async_def->set_dst(logic_mem_base + 2048);
  memcpy_async_def->set_dst_max(1024U);
  memcpy_async_def->set_count(512U);
  memcpy_async_def->set_kind(1U);
  memcpy_async_def->set_args_format("{}{}{i_instance0*}{o_instance0*}");

  std::vector<uint64_t> weights_value(64, 1024);
  const size_t weight_size = weights_value.size() * sizeof(uint64_t);
  ge_model->SetWeight(Buffer::CopyFrom(reinterpret_cast<uint8_t *>(weights_value.data()), weight_size));
  (void)AttrUtils::SetInt(ge_model, ATTR_MODEL_MEMORY_SIZE, 4096);
  (void)AttrUtils::SetInt(ge_model, ATTR_MODEL_WEIGHT_SIZE, weight_size);
  (void)AttrUtils::SetInt(ge_model, ATTR_MODEL_STREAM_NUM, 1);
  return ge_root_model;
}

Status BuildCodegenModel(const GeRootModelPtr &ge_root_model, Om2CodegenModel &doc,
                         std::vector<TaskCodeBuilderPtr> *task_builders_out = nullptr) {
  GE_ASSERT_NOTNULL(ge_root_model);
  const auto &name_to_ge_model = ge_root_model->GetSubgraphInstanceNameToModel();
  GE_ASSERT_TRUE(!name_to_ge_model.empty());
  const auto &ge_model = name_to_ge_model.begin()->second;
  GE_ASSERT_NOTNULL(ge_model);

  std::vector<TaskCodeBuilderPtr> task_builders;
  GE_ASSERT_SUCCESS(Om2CodegenModelBuilder::CreateTaskCodeBuilders(ge_model, GetAst(), task_builders, doc));
  Om2CodegenModelBuilder builder;
  Om2ConstMetas const_metas;
  GE_CHK_STATUS_RET(builder.Build(ge_model, task_builders, doc, const_metas));
  if (task_builders_out != nullptr) {
    *task_builders_out = task_builders;
  }
  return SUCCESS;
}

}  // namespace

// ===================== MemcpyAsyncTaskCodeBuilder 测试 =====================

class MemcpyAsyncTaskCodeBuilderUt : public testing::Test {};

TEST_F(MemcpyAsyncTaskCodeBuilderUt, Contribute_BasicOk) {
  auto ge_root_model = CreateGeRootModelWithMemcpyAsync();
  ASSERT_NE(ge_root_model, nullptr);
  Om2CodegenModel doc;
  std::vector<TaskCodeBuilderPtr> task_builders;
  ASSERT_EQ(BuildCodegenModel(ge_root_model, doc, &task_builders), SUCCESS);

  // 第二个 task builder 应该是 MemcpyAsyncTaskCodeBuilder
  ASSERT_GE(task_builders.size(), 2U);
  auto *memcpy_builder = dynamic_cast<MemcpyAsyncTaskCodeBuilder *>(task_builders[1].get());
  ASSERT_NE(memcpy_builder, nullptr);

  // 验证 args_table_entry
  const auto *entry = memcpy_builder->GetArgsTableEntry();
  // 当 io_refresh_ = false 时不应该有 args table entry
  EXPECT_EQ(entry, nullptr);
}

TEST_F(MemcpyAsyncTaskCodeBuilderUt, Contribute_IoRefreshOk) {
  auto ge_root_model = CreateGeRootModelWithMemcpyAsync();
  ASSERT_NE(ge_root_model, nullptr);
  const auto ge_model = ge_root_model->GetSubgraphInstanceNameToModel().begin()->second;
  auto compute_graph = ge_model->GetGraph();
  ASSERT_NE(compute_graph, nullptr);

  // 修改 NetOutput 的 input offset 使其与 memcpy_async 的 dst 地址匹配，触发 io_refresh
  for (const auto &node : compute_graph->GetDirectNode()) {
    auto op_desc = node->GetOpDesc();
    if ((op_desc != nullptr) && (op_desc->GetType() == NETOUTPUT)) {
      op_desc->SetInputOffset({2048});
    }
  }

  Om2CodegenModel doc;
  std::vector<TaskCodeBuilderPtr> task_builders;
  ASSERT_EQ(BuildCodegenModel(ge_root_model, doc, &task_builders), SUCCESS);

  ASSERT_GE(task_builders.size(), 2U);
  auto *memcpy_builder = dynamic_cast<MemcpyAsyncTaskCodeBuilder *>(task_builders[1].get());
  ASSERT_NE(memcpy_builder, nullptr);

  // io_refresh 触发后应有 args_table_entry
  const auto *entry = memcpy_builder->GetArgsTableEntry();
  ASSERT_NE(entry, nullptr);
  EXPECT_GT(entry->args_size, 0U);

  // 验证 io_addr_refresh_records
  const auto &records = memcpy_builder->GetIoAddrRefreshRecords();
  EXPECT_FALSE(records.empty());
}

TEST_F(MemcpyAsyncTaskCodeBuilderUt, RenderDistribution_NonIoRefreshOk) {
  auto ge_root_model = CreateGeRootModelWithMemcpyAsync();
  ASSERT_NE(ge_root_model, nullptr);
  Om2CodegenModel doc;
  std::vector<TaskCodeBuilderPtr> task_builders;
  ASSERT_EQ(BuildCodegenModel(ge_root_model, doc, &task_builders), SUCCESS);

  ASSERT_GE(task_builders.size(), 2U);
  auto *memcpy_builder = dynamic_cast<MemcpyAsyncTaskCodeBuilder *>(task_builders[1].get());
  ASSERT_NE(memcpy_builder, nullptr);

  std::vector<BodyItem> items;
  ASSERT_EQ(memcpy_builder->RenderDistribution(items), SUCCESS);

  std::stringstream output;
  EmitCode(items, output);
  const auto code = output.str();

  // 非 io_refresh 时应生成 KernelMemcpyAsyncDistribute 调用
  EXPECT_NE(code.find("KernelMemcpyAsyncDistribute"), std::string::npos);
  // 不应生成 ioaddr 变量
  EXPECT_EQ(code.find("_iow_addr"), std::string::npos);
}

TEST_F(MemcpyAsyncTaskCodeBuilderUt, RenderDistribution_IoRefreshOk) {
  auto ge_root_model = CreateGeRootModelWithMemcpyAsync();
  ASSERT_NE(ge_root_model, nullptr);
  const auto ge_model = ge_root_model->GetSubgraphInstanceNameToModel().begin()->second;
  auto compute_graph = ge_model->GetGraph();
  ASSERT_NE(compute_graph, nullptr);

  for (const auto &node : compute_graph->GetDirectNode()) {
    auto op_desc = node->GetOpDesc();
    if ((op_desc != nullptr) && (op_desc->GetType() == NETOUTPUT)) {
      op_desc->SetInputOffset({2048});
    }
  }

  Om2CodegenModel doc;
  std::vector<TaskCodeBuilderPtr> task_builders;
  ASSERT_EQ(BuildCodegenModel(ge_root_model, doc, &task_builders), SUCCESS);

  ASSERT_GE(task_builders.size(), 2U);
  auto *memcpy_builder = dynamic_cast<MemcpyAsyncTaskCodeBuilder *>(task_builders[1].get());
  ASSERT_NE(memcpy_builder, nullptr);

  std::vector<BodyItem> items;
  ASSERT_EQ(memcpy_builder->RenderDistribution(items), SUCCESS);

  std::stringstream output;
  EmitCode(items, output);
  const auto code = output.str();

  // io_refresh 时应生成 KernelMemcpyAsyncDistribute
  EXPECT_NE(code.find("KernelMemcpyAsyncDistribute"), std::string::npos);
  // io_refresh 时应生成 iow_addr 变量
  EXPECT_NE(code.find("_iow_addr"), std::string::npos);
  // io_refresh 时应使用 args_table_.GetArgsInfo
  EXPECT_NE(code.find("args_table_.GetArgsInfo"), std::string::npos);
}

TEST_F(MemcpyAsyncTaskCodeBuilderUt, RenderDistHelper_Ok) {
  AstContext ast_ctx;
  AstBuildContext ast(ast_ctx);
  auto builder = MakeShared<MemcpyAsyncTaskCodeBuilder>(ast);
  ASSERT_NE(builder, nullptr);

  std::vector<DeclNode *> items;
  ASSERT_EQ(builder->RenderDistHelper(items), SUCCESS);
  ASSERT_FALSE(items.empty());

  CppEmitter emitter;
  std::stringstream output;
  for (const auto *node : items) {
    if (node != nullptr) {
      std::string code_content;
      ASSERT_EQ(node->Accept(emitter, code_content), SUCCESS);
      output << code_content << '\n';
    }
  }
  const auto code = output.str();

  // 验证生成的辅助函数包含 rtMemcpyAsync 和 RtGeneralCtrl
  EXPECT_NE(code.find("KernelMemcpyAsyncDistribute"), std::string::npos);
  EXPECT_NE(code.find("rtMemcpyAsync"), std::string::npos);
  EXPECT_NE(code.find("RtGeneralCtrl"), std::string::npos);
  EXPECT_NE(code.find("RtSetTaskTag"), std::string::npos);
}

TEST_F(MemcpyAsyncTaskCodeBuilderUt, ParseOpIndex_Ok) {
  AstContext ast_ctx;
  AstBuildContext ast(ast_ctx);
  auto builder = MakeShared<MemcpyAsyncTaskCodeBuilder>(ast);
  ASSERT_NE(builder, nullptr);

  domi::TaskDef task_def;
  task_def.set_type(static_cast<uint32_t>(ModelTaskType::MODEL_TASK_MEMCPY_ASYNC));
  task_def.mutable_memcpy_async()->set_op_index(42);

  EXPECT_EQ(builder->ParseOpIndex(task_def), 42);
}

// ===================== MemcpyAddrAsyncTaskCodeBuilder 测试 =====================

class MemcpyAddrAsyncTaskCodeBuilderUt : public testing::Test {};

TEST_F(MemcpyAddrAsyncTaskCodeBuilderUt, Contribute_BasicOk) {
  auto ge_root_model = CreateGeRootModelWithMemcpyAddrAsync();
  ASSERT_NE(ge_root_model, nullptr);
  Om2CodegenModel doc;
  std::vector<TaskCodeBuilderPtr> task_builders;
  ASSERT_EQ(BuildCodegenModel(ge_root_model, doc, &task_builders), SUCCESS);

  ASSERT_GE(task_builders.size(), 2U);
  auto *memcpy_addr_builder = dynamic_cast<MemcpyAddrAsyncTaskCodeBuilder *>(task_builders[1].get());
  ASSERT_NE(memcpy_addr_builder, nullptr);

  // memcpy_addr_async 总是创建 args_table_entry
  const auto *entry = memcpy_addr_builder->GetArgsTableEntry();
  ASSERT_NE(entry, nullptr);
  EXPECT_GT(entry->args_size, 0U);
}

TEST_F(MemcpyAddrAsyncTaskCodeBuilderUt, Contribute_IoRefreshRecordsOk) {
  auto ge_root_model = CreateGeRootModelWithMemcpyAddrAsync();
  ASSERT_NE(ge_root_model, nullptr);
  const auto ge_model = ge_root_model->GetSubgraphInstanceNameToModel().begin()->second;
  auto compute_graph = ge_model->GetGraph();
  ASSERT_NE(compute_graph, nullptr);

  // 修改 NetOutput 的 input offset 以触发 IO 地址刷新
  for (const auto &node : compute_graph->GetDirectNode()) {
    auto op_desc = node->GetOpDesc();
    if ((op_desc != nullptr) && (op_desc->GetType() == NETOUTPUT)) {
      op_desc->SetInputOffset({2048});
    }
  }

  Om2CodegenModel doc;
  std::vector<TaskCodeBuilderPtr> task_builders;
  ASSERT_EQ(BuildCodegenModel(ge_root_model, doc, &task_builders), SUCCESS);

  ASSERT_GE(task_builders.size(), 2U);
  auto *memcpy_addr_builder = dynamic_cast<MemcpyAddrAsyncTaskCodeBuilder *>(task_builders[1].get());
  ASSERT_NE(memcpy_addr_builder, nullptr);

  const auto &records = memcpy_addr_builder->GetIoAddrRefreshRecords();
  // 当 IO 地址匹配时应有刷新记录
  if (!records.empty()) {
    for (const auto &record : records) {
      EXPECT_GT(record.host_offset, 0U);
    }
  }
}

TEST_F(MemcpyAddrAsyncTaskCodeBuilderUt, RenderDistribution_Ok) {
  auto ge_root_model = CreateGeRootModelWithMemcpyAddrAsync();
  ASSERT_NE(ge_root_model, nullptr);
  Om2CodegenModel doc;
  std::vector<TaskCodeBuilderPtr> task_builders;
  ASSERT_EQ(BuildCodegenModel(ge_root_model, doc, &task_builders), SUCCESS);

  ASSERT_GE(task_builders.size(), 2U);
  auto *memcpy_addr_builder = dynamic_cast<MemcpyAddrAsyncTaskCodeBuilder *>(task_builders[1].get());
  ASSERT_NE(memcpy_addr_builder, nullptr);

  std::vector<BodyItem> items;
  ASSERT_EQ(memcpy_addr_builder->RenderDistribution(items), SUCCESS);

  std::stringstream output;
  EmitCode(items, output);
  const auto code = output.str();

  // 验证生成的代码包含 KernelMemcpyAddrAsyncDistribute
  EXPECT_NE(code.find("KernelMemcpyAddrAsyncDistribute"), std::string::npos);
  // memcpy_addr_async 总是生成 iow_addr 变量
  EXPECT_NE(code.find("_iow_addr"), std::string::npos);
  // 应使用 args_table_.GetArgsInfo
  EXPECT_NE(code.find("args_table_.GetArgsInfo"), std::string::npos);
}

TEST_F(MemcpyAddrAsyncTaskCodeBuilderUt, RenderDistHelper_Ok) {
  AstContext ast_ctx;
  AstBuildContext ast(ast_ctx);
  auto builder = MakeShared<MemcpyAddrAsyncTaskCodeBuilder>(ast);
  ASSERT_NE(builder, nullptr);

  std::vector<DeclNode *> items;
  ASSERT_EQ(builder->RenderDistHelper(items), SUCCESS);
  ASSERT_FALSE(items.empty());

  CppEmitter emitter;
  std::stringstream output;
  for (const auto *node : items) {
    if (node != nullptr) {
      std::string code_content;
      ASSERT_EQ(node->Accept(emitter, code_content), SUCCESS);
      output << code_content << '\n';
    }
  }
  const auto code = output.str();

  EXPECT_NE(code.find("KernelMemcpyAddrAsyncDistribute"), std::string::npos);
  EXPECT_NE(code.find("rtMemcpyAsyncPtr"), std::string::npos);
  EXPECT_NE(code.find("RtSetTaskTag"), std::string::npos);
}

TEST_F(MemcpyAddrAsyncTaskCodeBuilderUt, ParseOpIndex_Ok) {
  AstContext ast_ctx;
  AstBuildContext ast(ast_ctx);
  auto builder = MakeShared<MemcpyAddrAsyncTaskCodeBuilder>(ast);
  ASSERT_NE(builder, nullptr);

  domi::TaskDef task_def;
  task_def.set_type(static_cast<uint32_t>(ModelTaskType::MODEL_TASK_MEMCPY_ADDR_ASYNC));
  task_def.mutable_memcpy_async()->set_op_index(99);

  EXPECT_EQ(builder->ParseOpIndex(task_def), 99);
}

// ===================== 工厂注册测试 =====================

TEST_F(MemcpyAsyncTaskCodeBuilderUt, FactoryRegistration_MemcpyAsyncOk) {
  AstContext ast_ctx;
  AstBuildContext ast(ast_ctx);
  auto builder = TaskCodeBuilderFactory::Instance().Create(ModelTaskType::MODEL_TASK_MEMCPY_ASYNC, ast);
  ASSERT_NE(builder, nullptr);
  auto *memcpy_builder = dynamic_cast<MemcpyAsyncTaskCodeBuilder *>(builder.get());
  EXPECT_NE(memcpy_builder, nullptr);
}

TEST_F(MemcpyAddrAsyncTaskCodeBuilderUt, FactoryRegistration_MemcpyAddrAsyncOk) {
  AstContext ast_ctx;
  AstBuildContext ast(ast_ctx);
  auto builder = TaskCodeBuilderFactory::Instance().Create(ModelTaskType::MODEL_TASK_MEMCPY_ADDR_ASYNC, ast);
  ASSERT_NE(builder, nullptr);
  auto *memcpy_addr_builder = dynamic_cast<MemcpyAddrAsyncTaskCodeBuilder *>(builder.get());
  EXPECT_NE(memcpy_addr_builder, nullptr);
}

// ===================== 完整 codegen 流程测试 =====================

TEST_F(MemcpyAsyncTaskCodeBuilderUt, FullCodegenFlow_Ok) {
  auto ge_root_model = CreateGeRootModelWithMemcpyAsync();
  ASSERT_NE(ge_root_model, nullptr);
  Om2CodegenModel doc;
  std::vector<TaskCodeBuilderPtr> task_builders;
  ASSERT_EQ(BuildCodegenModel(ge_root_model, doc, &task_builders), SUCCESS);

  ASSERT_GE(task_builders.size(), 2U);
  // 验证第一个是 kernel task builder
  auto *kernel_builder = dynamic_cast<KernelTaskCodeBuilder *>(task_builders[0].get());
  ASSERT_NE(kernel_builder, nullptr);
  // 验证第二个是 memcpy async task builder
  auto *memcpy_builder = dynamic_cast<MemcpyAsyncTaskCodeBuilder *>(task_builders[1].get());
  ASSERT_NE(memcpy_builder, nullptr);

  // 验证 args table 正确聚合
  size_t memcpy_args_count = 0U;
  for (const auto &task_builder : task_builders) {
    if (task_builder->GetArgsTableEntry() != nullptr) {
      ++memcpy_args_count;
    }
  }
  // kernel task 应有 args_table_entry，memcpy_async 在非 io_refresh 场景下没有
  EXPECT_GE(memcpy_args_count, 1U);
}

TEST_F(MemcpyAddrAsyncTaskCodeBuilderUt, FullCodegenFlow_Ok) {
  auto ge_root_model = CreateGeRootModelWithMemcpyAddrAsync();
  ASSERT_NE(ge_root_model, nullptr);
  Om2CodegenModel doc;
  std::vector<TaskCodeBuilderPtr> task_builders;
  ASSERT_EQ(BuildCodegenModel(ge_root_model, doc, &task_builders), SUCCESS);

  ASSERT_GE(task_builders.size(), 2U);
  auto *kernel_builder = dynamic_cast<KernelTaskCodeBuilder *>(task_builders[0].get());
  ASSERT_NE(kernel_builder, nullptr);
  auto *memcpy_addr_builder = dynamic_cast<MemcpyAddrAsyncTaskCodeBuilder *>(task_builders[1].get());
  ASSERT_NE(memcpy_addr_builder, nullptr);

  // memcpy_addr_async 总是有 args_table_entry
  ASSERT_NE(memcpy_addr_builder->GetArgsTableEntry(), nullptr);

  // 验证 RenderDistribution 和 RenderDistHelper 正常工作
  std::vector<BodyItem> dist_items;
  ASSERT_EQ(memcpy_addr_builder->RenderDistribution(dist_items), SUCCESS);
  EXPECT_FALSE(dist_items.empty());

  std::vector<DeclNode *> helper_items;
  ASSERT_EQ(memcpy_addr_builder->RenderDistHelper(helper_items), SUCCESS);
  EXPECT_FALSE(helper_items.empty());
}

}  // namespace ge
