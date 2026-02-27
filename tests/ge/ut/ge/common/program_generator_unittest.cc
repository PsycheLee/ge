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
#include "common/om2/codegen/program_generator.h"
#include "common/om2/codegen/emitter/cpp_emitter.h"
#include "framework/common/taskdown_common.h"
#include "ge_runtime_stub/include/common/share_graph.h"
#include "ge_runtime_stub/include/faker/ge_model_builder.h"
#include "ge_runtime_stub/include/faker/aicore_taskdef_faker.h"
#include "graph/debug/ge_attr_define.h"

namespace ge {
namespace {
GeRootModelPtr CreateGeRootModel() {
  auto graph = gert::ShareGraph::AicoreStaticGraph();
  graph->TopologicalSorting();
  gert::GeModelBuilder builder(graph);
  auto ge_root_model = builder.FakeTbeBin({"Add"}).BuildGeRootModel();
  auto &compute_graph = ge_root_model->GetRootGraph();

  compute_graph->SetGraphUnknownFlag(false);
  for (const auto &node : compute_graph->GetDirectNode()) {
   auto op_desc = node->GetOpDesc();
   if ((op_desc != nullptr) && (op_desc->GetType() == DATA)) {
    op_desc->SetOutputOffset({1024});
   }
   if ((op_desc != nullptr) && (op_desc->GetType() == NETOUTPUT)) {
    op_desc->SetInputOffset({2048});
   }
  }

  const auto ge_model = ge_root_model->GetSubgraphInstanceNameToModel().begin()->second;
  std::vector<uint64_t> weights_value(64, 1024);
  const size_t weight_size = weights_value.size() * sizeof(uint64_t);
  ge_model->SetWeight(Buffer::CopyFrom(reinterpret_cast<uint8_t *>(weights_value.data()), weight_size));

  return ge_root_model;
}

void InitRuntimeParams(const GeModelPtr &ge_model, Om2RuntimeParam &runtime_param) {
  (void)AttrUtils::GetInt(ge_model, ATTR_MODEL_MEMORY_SIZE, runtime_param.mem_size);
  (void)AttrUtils::GetInt(ge_model, ATTR_MODEL_WEIGHT_SIZE, runtime_param.weight_size);
  (void)AttrUtils::GetInt(ge_model, ATTR_MODEL_STREAM_NUM, runtime_param.stream_num);
  (void)AttrUtils::GetInt(ge_model, ATTR_MODEL_NOTIFY_NUM, runtime_param.notify_num);
  (void)AttrUtils::GetInt(ge_model, ATTR_MODEL_EVENT_NUM, runtime_param.event_num);
  (void)AttrUtils::GetInt(ge_model, ATTR_MODEL_LABEL_NUM, runtime_param.label_num);
}

Status CreateTaskCodeGenerators(const ge::GeModelPtr &ge_model,
                                std::vector<TaskCodeGeneratorPtr> &task_code_generator_list) {
  const auto &model_task_def = ge_model->GetModelTaskDefPtr();
  const size_t task_size = static_cast<size_t>(model_task_def->task_size());
  task_code_generator_list.resize(task_size);
  for (size_t i = 0UL; i < task_size; ++i) {
    domi::TaskDef *const task_def = model_task_def->mutable_task(static_cast<int32_t>(i));
    auto task_type = static_cast<ModelTaskType>(task_def->type());
    auto &task_code_generator = task_code_generator_list.at(i);
    task_code_generator = TaskCodeGeneratorFactory::Instance().Create(task_type);
    GE_ASSERT_NOTNULL(task_code_generator, "Failed to create task code generator from type %d, task index %zu",
                      task_def->type(), i);
    GELOGD("[OM2] TaskCodeGenerator for type %d is successfully created.", task_type);
  }
  return SUCCESS;
}

Status KeepSingleKernelTaskForLoadAndRun(const GeModelPtr &ge_model) {
  const auto model_task_def = ge_model->GetModelTaskDefPtr();
  GE_ASSERT_NOTNULL(model_task_def);
  GE_ASSERT_TRUE(model_task_def->task_size() > 0, "Task list is empty");

  int32_t selected_index = -1;
  for (int32_t i = 0; i < model_task_def->task_size(); ++i) {
    const auto &task_def = model_task_def->task(i);
    const auto task_type = static_cast<ModelTaskType>(task_def.type());
    uint32_t kernel_type = 0U;
    if (task_type == ModelTaskType::MODEL_TASK_ALL_KERNEL ||
        task_type == ModelTaskType::MODEL_TASK_VECTOR_ALL_KERNEL) {
      kernel_type = task_def.kernel_with_handle().context().kernel_type();
    } else {
      kernel_type = task_def.kernel().context().kernel_type();
    }
    if (static_cast<ge::ccKernelType>(kernel_type) != ge::ccKernelType::AI_CPU) {
      selected_index = i;
      break;
    }
  }
  GE_ASSERT_TRUE(selected_index >= 0, "No non-AICPU kernel task found");

  const auto selected_task = model_task_def->task(selected_index);
  model_task_def->clear_task();
  auto *task_def = model_task_def->add_task();
  GE_ASSERT_NOTNULL(task_def);
  *task_def = selected_task;

  const auto task_type = static_cast<ModelTaskType>(task_def->type());
  if (task_type == ModelTaskType::MODEL_TASK_ALL_KERNEL ||
      task_type == ModelTaskType::MODEL_TASK_VECTOR_ALL_KERNEL) {
    task_def->mutable_kernel_with_handle()->mutable_context()->set_args_format("{i0}{i1}{o0}");
  } else {
    task_def->mutable_kernel()->mutable_context()->set_args_format("{i0}{i1}{o0}");
  }
  return SUCCESS;
}

void EmitCodeFromNodes(const std::vector<AstNode *> &nodes, std::stringstream &output) {
  CppEmitter emitter;
  for (const auto *node : nodes) {
    if (node != nullptr) {
      std::string code_content;
      ASSERT_EQ(node->Accept(emitter, code_content), SUCCESS);
      output << code_content;
    }
  }
}

Status BuildOm2CodegenContext(Om2CodegenContext &context, bool single_kernel_task = false) {
  auto ge_root_model = CreateGeRootModel();
  const auto &name_to_ge_model = ge_root_model->GetSubgraphInstanceNameToModel();
  GE_ASSERT_TRUE(!name_to_ge_model.empty(), "[OM2] No subgraphs found in ge_root_model");
  auto &ge_model = name_to_ge_model.begin()->second;
  if (single_kernel_task) {
    GE_ASSERT_SUCCESS(KeepSingleKernelTaskForLoadAndRun(ge_model));
  }
  context.ge_model = ge_model;
  InitRuntimeParams(ge_model, context.runtime_param);
  context.runtime_ws_dir = "/tmp/runtime/";
  GE_ASSERT_SUCCESS(CreateTaskCodeGenerators(ge_model, context.task_code_generator_list));
  return SUCCESS;
}
}  // namespace

class ProgramGeneratorUt : public testing::Test {
 public:
  void SetUp() override {}
  void TearDown() override {}
};

TEST_F(ProgramGeneratorUt, GenerateCMakeLists_Ok) {
  Om2CodegenContext context;
  ASSERT_EQ(BuildOm2CodegenContext(context), SUCCESS);

  Program program;
  ASSERT_EQ(GenerateCMakeLists(context, program), SUCCESS);

  auto &cmakelists_nodes = program[static_cast<size_t>(GeneratedFileIndex::kCMakeListsFile)];
  ASSERT_FALSE(cmakelists_nodes.empty());

  std::stringstream output;
  EmitCodeFromNodes(cmakelists_nodes, output);

    const std::string expected = R"(cmake_minimum_required(VERSION 3.10)
project(g1_om2 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if (NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(CANN_ROOT "$ENV{ASCEND_HOME_PATH}")

include_directories(
  ${CANN_ROOT}/include
  ${CANN_ROOT}/pkg_inc
  ${CANN_ROOT}/pkg_inc/runtime
  ${CANN_ROOT}/pkg_inc/runtime/runtime
  ${CANN_ROOT}/pkg_inc/profiling
  ${CMAKE_CURRENT_SOURCE_DIR}/include
)

set(SRC_FILES
  g1_resources.cpp
  g1_kernel_reg.cpp
  g1_load_and_run.cpp
  g1_args_manager.cpp
)

add_library(g1_om2 SHARED ${SRC_FILES})

target_link_directories(g1_om2 PRIVATE
  ${CANN_ROOT}/lib64
)

target_link_libraries(g1_om2 PRIVATE
  ascendcl
  runtime
)

target_link_options(g1_om2 PRIVATE
  -Wl,--no-as-needed
))";
  ASSERT_EQ(output.str(), expected);
}

TEST_F(ProgramGeneratorUt, GenerateLoadAndRunSource_Ok) {
  Om2CodegenContext context;
  ASSERT_EQ(BuildOm2CodegenContext(context, true), SUCCESS);

  Program program;
  ASSERT_EQ(GenerateKernelRegSource(context, program), SUCCESS);
  ASSERT_EQ(GenerateLoadAndRunSource(context, program), SUCCESS);

  auto &load_and_run_nodes = program[static_cast<size_t>(GeneratedFileIndex::kLoadingAndRunningFile)];
  ASSERT_FALSE(load_and_run_nodes.empty());

  std::stringstream output;
  EmitCodeFromNodes(load_and_run_nodes, output);
  const std::string generated_code = output.str();

  ASSERT_NE(generated_code.find("aclError Om2Model::Load()"), std::string::npos);
  ASSERT_NE(generated_code.find("aclError Om2Model::RunAsync("), std::string::npos);
  ASSERT_NE(generated_code.find("aclError KernelTaskDistribute("), std::string::npos);
  ASSERT_NE(generated_code.find("aclmdlRIBuildTask"), std::string::npos);
}


} // namespace ge
