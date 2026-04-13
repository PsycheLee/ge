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

#include <fstream>
#include <map>
#include <memory>
#include <sstream>

#include "common/om2/codegen/ast/ast_context.h"
#include "common/om2/codegen/ast/ast_build_context.h"
#include "common/om2/codegen/emitter/cpp_emitter.h"
#include "common/om2/codegen/om2_codegen_model_builder.h"
#include "common/om2/codegen/om2_code_printer.h"
#include "common/om2/codegen/program_generator.h"
#include "common/env_path.h"
#include "framework/common/taskdown_common.h"
#include "ge_runtime_stub/include/common/share_graph.h"
#include "ge_runtime_stub/include/faker/ge_model_builder.h"
#include "aicpu_engine_struct.h"
#include "aicpu_task_struct.h"
#include "engine/aicpu/kernel/aicpu_ext_info_handle.h"
#include "graph/debug/ge_attr_define.h"
#include "graph/utils/tensor_utils.h"

namespace ge {
namespace {

GeModelPtr CreateGeModelWithControlTasks() {
  auto graph = gert::ShareGraph::WhileGraph3();
  graph->TopologicalSorting();
  graph->SetGraphUnknownFlag(false);
  for (const auto &subgraph : graph->GetAllSubgraphs()) {
    if (subgraph != nullptr) {
      subgraph->SetGraphUnknownFlag(false);
    }
  }
  gert::GeModelBuilder builder(graph);
  auto ge_root_model = builder.BuildGeRootModel();
  GE_ASSERT_TRUE(ge_root_model != nullptr, "[UT] ge_root_model is null");
  auto ge_model = MakeShared<GeModel>();
  ge_model->SetGraph(graph);
  GE_ASSERT_TRUE(ge_model != nullptr, "[UT] ge_model is null");
  auto compute_graph = ge_model->GetGraph();
  GE_ASSERT_TRUE(compute_graph != nullptr, "[UT] compute_graph is null");
  compute_graph->SetGraphUnknownFlag(false);
  for (const auto &subgraph : compute_graph->GetAllSubgraphs()) {
    if (subgraph != nullptr) {
      subgraph->SetGraphUnknownFlag(false);
    }
  }

  const auto model_def = MakeShared<domi::ModelTaskDef>();
  ge_model->SetModelTaskDef(model_def);
  const auto cond_graph = graph->GetSubgraph("cond_instance");
  const auto body_graph = graph->GetSubgraph("body_instance");
  GE_ASSERT_TRUE((cond_graph != nullptr) && (body_graph != nullptr), "[UT] while subgraph is null");

  {
    const auto op_desc = cond_graph->FindNode("LabelSet_0")->GetOpDesc();
    domi::TaskDef *task_def = model_def->add_task();
    task_def->set_type(static_cast<uint32_t>(ModelTaskType::MODEL_TASK_LABEL_SET));
    task_def->set_stream_id(op_desc->GetStreamId());
    task_def->mutable_label_set()->set_op_index(op_desc->GetId());
  }
  {
    const auto op_desc = cond_graph->FindNode("Stream_0")->GetOpDesc();
    GE_ASSERT_TRUE(AttrUtils::SetListInt(op_desc, ATTR_NAME_ACTIVE_STREAM_LIST, {2}),
                   "[UT] set active stream list failed");
    domi::TaskDef *task_def = model_def->add_task();
    task_def->set_type(static_cast<uint32_t>(ModelTaskType::MODEL_TASK_STREAM_ACTIVE));
    task_def->set_stream_id(op_desc->GetStreamId());
    auto *stream_active_def = task_def->mutable_stream_active();
    stream_active_def->set_op_index(op_desc->GetId());
    stream_active_def->set_active_stream_id(2U);
  }
  {
    const auto op_desc = cond_graph->FindNode("SwitchByIndex")->GetOpDesc();
    const auto input_op_desc = cond_graph->FindNode("LessThan_5")->GetOpDesc();
    GeTensorDesc tensor(GeShape({1, 4, 4, 8}), FORMAT_NCHW, DT_FLOAT);
    TensorUtils::SetSize(tensor, 512);
    if (input_op_desc->GetOutputsSize() == 0U) {
      (void)input_op_desc->AddOutputDesc(tensor);
    }
    if (op_desc->GetInputsSize() == 0U) {
      (void)op_desc->AddInputDesc(tensor);
    }
    op_desc->SetInputOffset({1024});

    domi::TaskDef *task_def = model_def->add_task();
    task_def->set_type(static_cast<uint32_t>(ModelTaskType::MODEL_TASK_STREAM_LABEL_SWITCH_BY_INDEX));
    task_def->set_stream_id(op_desc->GetStreamId());
    auto *switch_task_def = task_def->mutable_label_switch_by_index();
    switch_task_def->set_op_index(op_desc->GetId());
    switch_task_def->set_label_max(2);
  }
  {
    const auto op_desc = body_graph->FindNode("LabelSet_1")->GetOpDesc();
    domi::TaskDef *task_def = model_def->add_task();
    task_def->set_type(static_cast<uint32_t>(ModelTaskType::MODEL_TASK_LABEL_SET));
    task_def->set_stream_id(op_desc->GetStreamId());
    task_def->mutable_label_set()->set_op_index(op_desc->GetId());
  }
  {
    const auto op_desc = body_graph->FindNode("Stream_1")->GetOpDesc();
    GE_ASSERT_TRUE(AttrUtils::SetListInt(op_desc, ATTR_NAME_ACTIVE_STREAM_LIST, {2}),
                   "[UT] set active stream list failed");
    domi::TaskDef *task_def = model_def->add_task();
    task_def->set_type(static_cast<uint32_t>(ModelTaskType::MODEL_TASK_STREAM_ACTIVE));
    task_def->set_stream_id(op_desc->GetStreamId());
    auto *stream_active_def = task_def->mutable_stream_active();
    stream_active_def->set_op_index(op_desc->GetId());
    stream_active_def->set_active_stream_id(2U);
  }
  {
    const auto op_desc = body_graph->FindNode("LabelGoto")->GetOpDesc();

    domi::TaskDef *task_def = model_def->add_task();
    task_def->set_type(static_cast<uint32_t>(ModelTaskType::MODEL_TASK_STREAM_LABEL_GOTO));
    task_def->set_stream_id(op_desc->GetStreamId());
    task_def->mutable_label_goto_ex()->set_op_index(op_desc->GetId());
  }
  {
    const auto op_desc = body_graph->FindNode("LabelSet_2")->GetOpDesc();
    domi::TaskDef *task_def = model_def->add_task();
    task_def->set_type(static_cast<uint32_t>(ModelTaskType::MODEL_TASK_LABEL_SET));
    task_def->set_stream_id(op_desc->GetStreamId());
    task_def->mutable_label_set()->set_op_index(op_desc->GetId());
  }
  {
    const auto op_desc = graph->FindNode("NetOutput")->GetOpDesc();
    domi::TaskDef *task_def = model_def->add_task();
    task_def->set_type(static_cast<uint32_t>(ModelTaskType::MODEL_TASK_EVENT_RECORD));
    task_def->set_stream_id(op_desc->GetStreamId());
    task_def->set_event_id(0U);
    task_def->mutable_event_ex()->set_op_index(op_desc->GetId());
  }
  {
    const auto op_desc = graph->FindNode("While")->GetOpDesc();
    domi::TaskDef *task_def = model_def->add_task();
    task_def->set_type(static_cast<uint32_t>(ModelTaskType::MODEL_TASK_EVENT_WAIT));
    task_def->set_stream_id(op_desc->GetStreamId());
    task_def->set_event_id(0U);
    task_def->mutable_event_ex()->set_op_index(op_desc->GetId());
  }
  {
    const auto op_desc = graph->FindNode("input")->GetOpDesc();
    domi::TaskDef *task_def = model_def->add_task();
    task_def->set_id(static_cast<uint32_t>(op_desc->GetId()));
    task_def->set_type(static_cast<uint32_t>(ModelTaskType::MODEL_TASK_NOTIFY_RECORD));
    task_def->set_stream_id(op_desc->GetStreamId());
    task_def->set_notify_id(0U);
  }
  {
    const auto op_desc = graph->FindNode("While")->GetOpDesc();
    domi::TaskDef *task_def = model_def->add_task();
    task_def->set_id(static_cast<uint32_t>(op_desc->GetId()));
    task_def->set_type(static_cast<uint32_t>(ModelTaskType::MODEL_TASK_NOTIFY_WAIT));
    task_def->set_stream_id(op_desc->GetStreamId());
    task_def->set_notify_id(0U);
  }

  int64_t max_stream_id = 0;
  for (const auto &node : graph->GetAllNodes()) {
    if ((node != nullptr) && (node->GetOpDesc() != nullptr)) {
      max_stream_id = std::max(max_stream_id, static_cast<int64_t>(node->GetOpDesc()->GetStreamId()));
    }
  }
  (void)AttrUtils::SetInt(ge_model, ATTR_MODEL_MEMORY_SIZE, 2048);
  (void)AttrUtils::SetInt(ge_model, ATTR_MODEL_WEIGHT_SIZE, 0);
  (void)AttrUtils::SetInt(ge_model, ATTR_MODEL_STREAM_NUM, std::max<int64_t>(max_stream_id + 1, 3));
  (void)AttrUtils::SetInt(ge_model, ATTR_MODEL_NOTIFY_NUM, 1);
  (void)AttrUtils::SetInt(ge_model, ATTR_MODEL_EVENT_NUM, 1);
  (void)AttrUtils::SetInt(ge_model, ATTR_MODEL_LABEL_NUM, 3);

  for (const auto &node : compute_graph->GetDirectNode()) {
    if ((node == nullptr) || (node->GetOpDesc() == nullptr)) {
      continue;
    }
    auto op_desc = node->GetOpDesc();
    if (op_desc->GetType() == DATA) {
      op_desc->SetOutputOffset({1024});
    } else if (op_desc->GetType() == NETOUTPUT) {
      op_desc->SetInputOffset({1024});
    } else {
      op_desc->SetInputOffset(std::vector<int64_t>(op_desc->GetInputsSize(), 1024));
      op_desc->SetOutputOffset(std::vector<int64_t>(op_desc->GetOutputsSize(), 1024));
    }
  }
  return ge_model;
}

void EmitCodeFromNodes(const std::vector<AstNode *> &nodes, std::stringstream &output) {
  CppEmitter emitter;
  for (const auto *node : nodes) {
    if (node != nullptr) {
      std::string code_content;
      ASSERT_EQ(node->Accept(emitter, code_content), SUCCESS);
      output << code_content << '\n';
    }
  }
}

const std::map<GeneratedFileIndex, std::string> kGeneratedFileNames = {
    {GeneratedFileIndex::kKernelRegistryFile, "g1_kernel_reg.cpp"},
    {GeneratedFileIndex::kResourcesFile, "g1_resources.cpp"},
    {GeneratedFileIndex::kArgsManagerFile, "g1_args_manager.cpp"},
    {GeneratedFileIndex::kLoadingAndRunningFile, "g1_load_and_run.cpp"},
    {GeneratedFileIndex::kInterfaceHeaderFile, "g1_interface.h"},
    {GeneratedFileIndex::kCMakeListsFile, "Makefile"},
};

Status ReadGeneratedFile(const std::string &base_dir, const GeneratedFileIndex file_index, std::string &output) {
  const auto iter = kGeneratedFileNames.find(file_index);
  GE_ASSERT_TRUE(iter != kGeneratedFileNames.end(), "[OM2] unknown generated file index: %zu",
                 static_cast<size_t>(file_index));
  std::ifstream file(base_dir + "/" + iter->second, std::ios::binary);
  GE_ASSERT_TRUE(file.good(), "[OM2] failed to open generated file: %s", iter->second.c_str());
  std::ostringstream oss;
  oss << file.rdbuf();
  output = oss.str();
  return SUCCESS;
}

OpDescPtr CreateOpDesc(const std::string &name, const std::string &type, const int64_t id, const uint32_t stream_id,
                       const size_t input_num = 0U, const size_t output_num = 0U) {
  auto op_desc = std::make_shared<OpDesc>(name, type);
  GE_ASSERT_TRUE(op_desc != nullptr, "[UT] op_desc is null");
  op_desc->SetId(id);
  op_desc->SetStreamId(stream_id);
  for (size_t i = 0U; i < input_num; ++i) {
    GeTensorDesc tensor(GeShape({1}), FORMAT_ND, DT_INT64);
    TensorUtils::SetSize(tensor, sizeof(int64_t));
    (void)op_desc->AddInputDesc(tensor);
  }
  for (size_t i = 0U; i < output_num; ++i) {
    GeTensorDesc tensor(GeShape({1}), FORMAT_ND, DT_INT64);
    TensorUtils::SetSize(tensor, sizeof(int64_t));
    (void)op_desc->AddOutputDesc(tensor);
  }
  return op_desc;
}

#if 0
struct GeneratorTestEnv {
  AstContext ast_ctx;
  std::vector<AstNode *> nodes;
  std::unordered_map<std::string, uint32_t> func_handle_indices;
  std::unordered_map<int64_t, OpInputEdges> op_id_to_input_edges;
  std::unordered_map<int64_t, std::string> weight_offset_to_varname;
  ArgsInfo args_info;
  uint64_t args_table_index = 0U;
  std::unordered_map<uint32_t, uint32_t> op_index_to_count_map;
};

TaskInitContext CreateTaskInitContext(GeneratorTestEnv &env, const OpDescPtr &op_desc, const domi::TaskDef &task_def,
                                      const Om2RuntimeParam &runtime_param) {
  return TaskInitContext{env.ast_ctx, env.nodes, op_desc, task_def, runtime_param};
}

TaskDistributionContext CreateTaskDistributionContext(GeneratorTestEnv &env, const OpDescPtr &op_desc,
                                                      const domi::TaskDef &task_def, const int64_t op_index,
                                                      const Om2RuntimeParam &runtime_param,
                                                      const std::set<int64_t> &model_io_offsets = {}) {
  return TaskDistributionContext{env.ast_ctx,
                                 env.nodes,
                                 op_desc,
                                 task_def,
                                 op_index,
                                 env.func_handle_indices,
                                 env.op_id_to_input_edges,
                                 env.weight_offset_to_varname,
                                 runtime_param,
                                 0U,
                                 env.args_info,
                                 env.args_table_index,
                                 model_io_offsets,
                                 env.op_index_to_count_map};
}

TaskDistributionImplContext CreateTaskDistributionImplContext(GeneratorTestEnv &env) {
  return TaskDistributionImplContext{env.ast_ctx, env.nodes};
}

void SetInputEdges(GeneratorTestEnv &env, const int64_t current_op_id, const std::vector<int64_t> &input_op_ids,
                   const std::vector<int32_t> &input_anchor_indices, const size_t output_size) {
  env.op_id_to_input_edges[current_op_id] = {input_op_ids, input_anchor_indices, std::vector<std::string>(output_size)};
}

void SetSourceOutputEdges(GeneratorTestEnv &env, const int64_t op_id, const size_t output_size) {
  env.op_id_to_input_edges[op_id] = {{}, {}, std::vector<std::string>(output_size)};
}

using AicpuShapeAndType = aicpu::FWKAdapter::ShapeAndType;
using AicpuExtInfo = aicpu::FWKAdapter::ExtInfo;
using AicpuSessionInfo = SessionInfo;

struct AicpuTaskArgs {
  aicpu::AicpuParamHead head;
  uint64_t io_addrp[6];
} __attribute__((packed));

void AppendShape(aicpu::FWKAdapter::FWKTaskExtInfoType type, size_t shape_num, std::string &out) {
  size_t len = sizeof(AicpuShapeAndType) * shape_num + sizeof(AicpuExtInfo);
  std::vector<char> vec(len, 0);
  auto *aicpu_ext_info = reinterpret_cast<AicpuExtInfo *>(vec.data());
  aicpu_ext_info->infoType = type;
  aicpu_ext_info->infoLen = sizeof(AicpuShapeAndType) * shape_num;
  std::vector<AicpuShapeAndType> shape_and_types(shape_num);
  for (size_t i = 0U; i < shape_num; ++i) {
    shape_and_types[i].dims[0] = 5;
  }
  ASSERT_EQ(memcpy_s(aicpu_ext_info->infoMsg, sizeof(AicpuShapeAndType) * shape_num,
                     shape_and_types.data(), sizeof(AicpuShapeAndType) * shape_num), EOK);
  out.append(vec.data(), len);
}

void AppendSessionInfo(std::string &out) {
  size_t len = sizeof(AicpuSessionInfo) + sizeof(AicpuExtInfo);
  std::vector<char> vec(len, 0);
  auto *aicpu_ext_info = reinterpret_cast<AicpuExtInfo *>(vec.data());
  aicpu_ext_info->infoType = aicpu::FWKAdapter::FWK_ADPT_EXT_SESSION_INFO;
  aicpu_ext_info->infoLen = sizeof(AicpuSessionInfo);
  *PtrToPtr<char, AicpuSessionInfo>(aicpu_ext_info->infoMsg) = AicpuSessionInfo {};
  out.append(vec.data(), len);
}

void AppendBitMap(std::string &out) {
  size_t len = sizeof(uint64_t) + sizeof(AicpuExtInfo);
  std::vector<char> vec(len, 0);
  auto *aicpu_ext_info = reinterpret_cast<AicpuExtInfo *>(vec.data());
  aicpu_ext_info->infoType = aicpu::FWKAdapter::FWK_ADPT_EXT_BITMAP;
  aicpu_ext_info->infoLen = sizeof(uint64_t);
  *PtrToPtr<char, uint64_t>(aicpu_ext_info->infoMsg) = 1U;
  out.append(vec.data(), len);
}

void AppendUpdateAddr(std::string &out) {
  size_t len = sizeof(uint32_t) + sizeof(AicpuExtInfo);
  std::vector<char> vec(len, 0);
  auto *aicpu_ext_info = reinterpret_cast<AicpuExtInfo *>(vec.data());
  aicpu_ext_info->infoType = aicpu::FWKAdapter::FWK_ADPT_EXT_UPDATE_ADDR;
  aicpu_ext_info->infoLen = sizeof(uint32_t);
  *PtrToPtr<char, uint32_t>(aicpu_ext_info->infoMsg) = 1U;
  out.append(vec.data(), len);
}

void AppendTopicType(std::string &out) {
  size_t len = sizeof(int32_t) + sizeof(AicpuExtInfo);
  std::vector<char> vec(len, 0);
  auto *aicpu_ext_info = reinterpret_cast<AicpuExtInfo *>(vec.data());
  aicpu_ext_info->infoType = aicpu::FWKAdapter::FWK_ADPT_EXT_TOPIC_TYPE;
  aicpu_ext_info->infoLen = sizeof(int32_t);
  *PtrToPtr<char, int32_t>(aicpu_ext_info->infoMsg) = 1;
  out.append(vec.data(), len);
}

std::string GetFakeAicpuExtInfo() {
  std::string ext_info;
  AppendShape(aicpu::FWKAdapter::FWK_ADPT_EXT_INPUT_SHAPE, 1U, ext_info);
  AppendShape(aicpu::FWKAdapter::FWK_ADPT_EXT_OUTPUT_SHAPE, 1U, ext_info);
  AppendSessionInfo(ext_info);
  AppendBitMap(ext_info);
  AppendUpdateAddr(ext_info);
  AppendTopicType(ext_info);
  return ext_info;
}
#endif

class ControlTaskCodeGeneratorUt : public testing::Test {
 public:
  void SetUp() override {}
  void TearDown() override {}
};

TEST_F(ControlTaskCodeGeneratorUt, GenerateControlTaskFiles_Ok) {
  std::cout << "=== CONTROL_STAGE: create_model ===" << std::endl;
  const auto ge_model = CreateGeModelWithControlTasks();
  ASSERT_NE(ge_model, nullptr);
  AstContext ast_ctx;
  AstBuildContext ast(ast_ctx);
  std::vector<TaskCodeBuilderPtr> task_code_builders;
  Om2CodegenModel codegen_model;
  std::cout << "=== CONTROL_STAGE: create_task_handlers ===" << std::endl;
  ASSERT_EQ(Om2CodegenModelBuilder::CreateTaskCodeBuilders(ge_model, ast, task_code_builders, codegen_model), SUCCESS);

  Om2ConstMetas const_metas;
  Om2CodegenModelBuilder builder;
  std::cout << "=== CONTROL_STAGE: build_codegen_model ===" << std::endl;
  ASSERT_EQ(builder.Build(ge_model, task_code_builders, codegen_model, const_metas), SUCCESS);

  ProgramGenerator generator(ast, task_code_builders, codegen_model);
  std::cout << "=== CONTROL_STAGE: generate_program ===" << std::endl;
  const std::string work_dir = EnvPath().GetOrCreateCaseTmpPath("ControlTaskCodeGeneratorUt");
  Om2CodePrinter code_printer("g1", work_dir + "/");
  ASSERT_EQ(generator.GenerateProgram(code_printer), SUCCESS);
  ASSERT_EQ(code_printer.WriteFiles(work_dir), SUCCESS);

  std::cout << "=== CONTROL_STAGE: emit_interface ===" << std::endl;
  std::string header_file;
  ASSERT_EQ(ReadGeneratedFile(work_dir, GeneratedFileIndex::kInterfaceHeaderFile, header_file), SUCCESS);
  ASSERT_FALSE(header_file.empty());
  std::cout << "=== CONTROL_INTERFACE_BEGIN ===\n" << header_file
            << "=== CONTROL_INTERFACE_END ===\n";

  std::cout << "=== CONTROL_STAGE: emit_resources ===" << std::endl;
  std::string resources_file;
  ASSERT_EQ(ReadGeneratedFile(work_dir, GeneratedFileIndex::kResourcesFile, resources_file), SUCCESS);
  ASSERT_FALSE(resources_file.empty());
  std::cout << "=== CONTROL_RESOURCES_BEGIN ===\n" << resources_file
            << "=== CONTROL_RESOURCES_END ===\n";

  std::cout << "=== CONTROL_STAGE: emit_load_and_run ===" << std::endl;
  std::string load_file;
  ASSERT_EQ(ReadGeneratedFile(work_dir, GeneratedFileIndex::kLoadingAndRunningFile, load_file), SUCCESS);
  ASSERT_FALSE(load_file.empty());
  std::cout << "=== CONTROL_LOAD_AND_RUN_BEGIN ===\n" << load_file
            << "=== CONTROL_LOAD_AND_RUN_END ===\n";

  EXPECT_NE(load_file.find("KernelLabelSwitchByIndexDistribute"), std::string::npos);
  EXPECT_NE(load_file.find("OM2_CHK_STATUS(KernelLabelSwitchByIndexDistribute("),
            std::string::npos);
  EXPECT_NE(load_file.find("OM2_CHK_STATUS(aclrtSwitchLabelByIndex(ptr, max_value, label_list, stream))"),
            std::string::npos);
  EXPECT_NE(load_file.find("OM2_CHK_STATUS(aclrtSwitchLabelByIndex(ptr, maxValue, labelList, stream))"),
            std::string::npos);
  EXPECT_NE(load_file.find("KernelLabelGotoExDistribute"), std::string::npos);
  EXPECT_NE(load_file.find("OM2_CHK_STATUS(KernelLabelGotoExDistribute("), std::string::npos);
  EXPECT_NE(load_file.find("MallocDynamicMemory"), std::string::npos);
  EXPECT_NE(load_file.find("constexpr uint32_t RT_MEMORY_TS = 0x40U"), std::string::npos);
  EXPECT_NE(load_file.find("label_goto_ex_index_values_.push_back"), std::string::npos);
  EXPECT_NE(load_file.find("OM2_CHK_STATUS(aclrtMemcpy"), std::string::npos);

  const std::string expected_header = R"(#include <iostream>
#include <cstddef>
#include <ctime>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <vector>
#include <map>
#include <unordered_map>
#include <functional>
#include <cstdint>
#include <type_traits>
#include <array>
#include "securec.h"
#include "acl/acl.h"
#include "acl/acl_base.h"
#include "exe_graph/runtime/tensor.h"
#include "rt.h"

#define OM2_CHK_STATUS(expr, ...)            \
do {                                       \
  const aclError _chk_status = (expr);     \
  if (_chk_status != ACL_SUCCESS) {        \
    return _chk_status;                    \
  }                                        \
} while (false)

#define OM2_CHK_NOTNULL(ptr, ...)            \
do {                                       \
  if ((ptr) == nullptr) {                  \
    return ACL_ERROR_FAILURE;              \
  }                                        \
} while (false)

#define OM2_CHK_TRUE(expr, ...)              \
do {                                       \
  if (!(expr)) {                           \
    return ACL_ERROR_FAILURE;              \
  }                                        \
} while (false)

#define OM2_CHK_RT(expr, ...)               \
do {                                       \
  const rtError_t _rt_err = (expr);        \
  if (_rt_err != RT_ERROR_NONE) {          \
    return ACL_ERROR_FAILURE;              \
  }                                        \
} while (false)

#define GET_ADDR(mem_ptr, offset)   \
(reinterpret_cast<void *>(                 \
  reinterpret_cast<uintptr_t>(mem_ptr) +   \
  static_cast<uintptr_t>(offset)))

#define OM2_MAKE_GUARD(var, callback) const ::om2::ScopeGuard const_guard_##var(callback)

template<typename T>
inline T *PtrAdd(T *const ptr, const size_t max_buf_len, const size_t idx) {
  if ((ptr != nullptr) && (idx < max_buf_len)) {
    return reinterpret_cast<T *>(ptr + idx);
  }
  return nullptr;
}
template<typename TI, typename TO>
inline TO *PtrToPtr(TI *const ptr) {
  return reinterpret_cast<TO *>(ptr);
}
inline uint64_t PtrToValue(const void *const ptr) {
  return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ptr));
}
inline void *ValueToPtr(const uint64_t value) {
  return reinterpret_cast<void *>(static_cast<uintptr_t>(value));
}

template<typename... Args>
inline std::vector<uint64_t> FlattenHostArgs(Args&&... args) {
  std::vector<uint64_t> buf;
  auto append_arg = [&](auto&& arg) {
    using T = std::decay_t<decltype(arg)>;
    if constexpr (std::is_pointer_v<T>) {
      buf.push_back(reinterpret_cast<uint64_t>(arg));
    } else if constexpr (std::is_same_v<T, std::vector<int64_t>>) {
      for (auto d : arg) buf.push_back(static_cast<uint64_t>(d));
    } else if constexpr (std::is_integral_v<T>) {
      buf.push_back(static_cast<uint64_t>(arg));
    } else {
      static_assert(sizeof(T) == 0, "Unsupported type in FlattenHostArgs");
    }
  };
  (append_arg(std::forward<Args>(args)), ...);
  return buf;
}

namespace om2 {
constexpr int32_t INPUT_NUM = 1;
constexpr int32_t OUTPUT_NUM = 1;
typedef void *Om2ModelHandle;

struct BinDataInfo {
  const void *data;
  size_t size;
};

struct AicpuParamHead {
  uint32_t length;
  uint32_t ioAddrNum;
  uint32_t extInfoLength;
  uint64_t extInfoAddr;
};

struct AicpuSessionInfo {
  uint64_t sessionId;
  uint64_t kernelId;
  bool sessFlag;
};

struct ArgsInfo {
  void *host_addr;
  void *dev_addr;
  size_t size;
};

class ScopeGuard {
  public:
    ScopeGuard(const ScopeGuard &) = delete;
    ScopeGuard &operator=(const ScopeGuard &) = delete;

    explicit ScopeGuard(const std::function<void()> &on_exit_scope)
        : on_exit_scope_(on_exit_scope) {}

    ~ScopeGuard() {
      if (on_exit_scope_) {
        try {
          on_exit_scope_();
        } catch (std::bad_function_call &) {
        } catch (...) {
        }
      }
    }

  private:
    std::function<void()> on_exit_scope_;
};

class Om2ArgsTable {
  public:
    Om2ArgsTable() = default;
    ~Om2ArgsTable();
    aclError Init();
    ArgsInfo * GetArgsInfo(size_t index);
    void * GetDevArgAddr(size_t offset);
    void * GetHostArgAddr(size_t offset);
    aclError UpdateHostArgs(size_t index, const uintptr_t addr);
    aclError CopyArgsToDevice();
  private:
    int64_t args_size_;
    std::vector<ArgsInfo> args_info_;
    std::vector<uint8_t> host_args_;
    void *dev_args_;
    std::vector<std::vector<void *>> iow_args_addrs_;
};

class Om2Model {
  public:
    Om2Model(const char **bin_files, const void **bin_data, size_t *bin_size, size_t bin_num, void **constants, void *work_ptr, uint64_t *session_id);
    ~Om2Model();
    aclError InitResources();
    aclError RegisterKernels();
    aclError Load();
    aclError Run(size_t input_count, void **input_data, size_t output_count, void **output_data);
    aclError RunAsync(aclrtStream &exe_stream, size_t input_count, void **input_data, size_t output_count, void **output_data);
    aclError ReleaseResources();
  private:
    void **constants_;
    aclmdlRI model_handle_;
    std::vector<aclrtStream> stream_list_;
    std::vector<aclrtNotify> notify_list_;
    std::vector<aclrtEvent> event_list_;
    std::vector<aclrtLabel> label_list_;
    aclrtLabelList aclrt_label_list_;
    std::vector<aclrtLabel> label_used_;
    aclError CreateLabelListForLabelSwitch(uint32_t op_index, std::vector<uint32_t> label_list_indexs);
    std::map<uint32_t, aclrtLabelList> label_switch_label_list_;
    aclError CreateLabelListForLabelGotoEx(uint32_t op_index, uint32_t label_index);
    std::vector<void *> label_goto_ex_index_values_;
    std::map<uint32_t, std::pair<void *, uint32_t>> label_goto_args_;
    std::map<uint32_t, aclrtLabelList> label_goto_ex_label_list_;
    void *total_dev_mem_ptr_;
    bool is_stream_list_bind_;
    std::unordered_map<std::string, BinDataInfo> bin_info_map_;
    Om2ArgsTable args_table_;
    uint64_t *session_id_;
    uint64_t kernel_id_;
    std::vector<void *> dev_ext_info_mem_ptrs_;
};
} // namespace om2
#ifdef __cplusplus
extern "C" {
#endif

aclError Om2ModelCreate(om2::Om2ModelHandle *model_handle, const char **bin_files, const void **bin_data, size_t *bin_size, int bin_num, void **constants, void *work_ptr, uint64_t *session_id);

aclError Om2ModelRunAsync(om2::Om2ModelHandle *model_handle, aclrtStream stream, int input_count, void **input_data, int output_count, void **output_data);

aclError Om2ModelRun(om2::Om2ModelHandle *model_handle, int input_count, void **input_data, int output_count, void **output_data);

aclError Om2ModelDestroy(om2::Om2ModelHandle *model_handle);

#ifdef __cplusplus
}
#endif
)";
  const std::string expected_resources = R"(#include "_interface.h"

namespace om2 {
Om2Model::Om2Model(const char **bin_files, const void **bin_data, size_t *bin_size, size_t bin_num, void **constants, void *work_ptr, uint64_t *session_id)
  : constants_(constants), total_dev_mem_ptr_(work_ptr), session_id_(session_id), kernel_id_(0) {
  for (size_t i = 0; (i < bin_num); ++i) {
    bin_info_map_[std::string(bin_files[i])] = {bin_data[i], bin_size[i]};
  }
  stream_list_.resize(3);
  notify_list_.resize(1);
  event_list_.resize(1);
  label_list_.resize(3);
}

Om2Model::~Om2Model() {
  (void)ReleaseResources();
}

aclError Om2Model::InitResources() {
  // 1. 创建 model
  OM2_CHK_STATUS(aclmdlRIBuildBegin(&model_handle_, 0));

  // 2. 创建其他资源
  // 创建下沉Stream并绑定模型
  uint32_t stream0_flag = ACL_STREAM_PERSISTENT;
  OM2_CHK_STATUS(aclrtCreateStreamWithConfig(&stream_list_[0], 0, stream0_flag));
  OM2_CHK_STATUS(aclmdlRIBindStream(model_handle_, stream_list_[0], ACL_MODEL_STREAM_FLAG_HEAD));
  uint32_t stream1_flag = ACL_STREAM_PERSISTENT;
  OM2_CHK_STATUS(aclrtCreateStreamWithConfig(&stream_list_[1], 0, stream1_flag));
  OM2_CHK_STATUS(aclmdlRIBindStream(model_handle_, stream_list_[1], ACL_MODEL_STREAM_FLAG_HEAD));
  uint32_t stream2_flag = ACL_STREAM_PERSISTENT;
  OM2_CHK_STATUS(aclrtCreateStreamWithConfig(&stream_list_[2], 0, stream2_flag));
  OM2_CHK_STATUS(aclmdlRIBindStream(model_handle_, stream_list_[2], ACL_MODEL_STREAM_FLAG_HEAD));
  is_stream_list_bind_ = true;
  // 创建Notify
  for (size_t i = 0; (i < 1); ++i) {
    OM2_CHK_STATUS(aclrtCreateNotify(&notify_list_[i], ACL_NOTIFY_DEVICE_USE_ONLY));
  }
  // 创建Event
  for (size_t i = 0; (i < 1); ++i) {
    OM2_CHK_STATUS(aclrtCreateEventWithFlag(&event_list_[i], ACL_EVENT_SYNC | ACL_EVENT_CAPTURE_STREAM_PROGRESS | ACL_EVENT_TIME_LINE));
  }
  // 创建Label
  for (size_t i = 0; (i < 3); ++i) {
    OM2_CHK_STATUS(aclrtCreateLabel(&label_list_[i]));
  }
  OM2_CHK_STATUS(CreateLabelListForLabelSwitch(6, {1, 2}));
  OM2_CHK_STATUS(CreateLabelListForLabelGotoEx(11, 0));
  args_table_.Init();
  return ACL_SUCCESS;
}

aclError Om2Model::ReleaseResources() {
  for (auto label : label_list_) {
    if ((label != nullptr)) {
      OM2_CHK_STATUS(aclrtDestroyLabel(label));
    }
  }
  for (auto event : event_list_) {
    OM2_CHK_STATUS(aclrtDestroyEvent(event));
  }
  for (auto notify : notify_list_) {
    OM2_CHK_STATUS(aclrtDestroyNotify(notify));
  }
  if (is_stream_list_bind_) {
    for (auto stream : stream_list_) {
      OM2_CHK_STATUS(aclmdlRIUnbindStream(model_handle_, stream));
    }
  }
  for (auto stream : stream_list_) {
    OM2_CHK_STATUS(aclrtDestroyStream(stream));
  }
  for (auto &label : label_switch_label_list_) {
    if ((label.second != nullptr)) {
      OM2_CHK_STATUS(aclrtDestroyLabelList(label.second));
    }
  }
  for (auto &label_goto_ex_index_value : label_goto_ex_index_values_) {
    OM2_CHK_STATUS(aclrtFree(label_goto_ex_index_value));
  }
  for (auto &label_goto_arg : label_goto_args_) {
    void *arg_addr = label_goto_arg.second.first;
    if ((arg_addr != nullptr)) {
      OM2_CHK_STATUS(aclrtDestroyLabelList(arg_addr));
    }
  }
  label_goto_args_.clear();
  OM2_CHK_STATUS(aclmdlRIDestroy(model_handle_));
  for (int i = 0; (i < dev_ext_info_mem_ptrs_.size()); i++) {
    if ((dev_ext_info_mem_ptrs_[i] != nullptr)) {
      OM2_CHK_STATUS(aclrtFree(dev_ext_info_mem_ptrs_[i]));
    }
  }
  return ACL_SUCCESS;
}

aclError Om2Model::CreateLabelListForLabelSwitch(uint32_t op_index, std::vector<uint32_t> label_list_indexs)
{
  label_switch_label_list_[op_index] = nullptr;
  uint32_t label_used_size = label_list_indexs.size();
  label_used_.resize(label_used_size, nullptr);
  for (uint32_t i = 0; i < label_used_size; i++) {
    label_used_[i] = label_list_[label_list_indexs[i]];
  }
  OM2_CHK_STATUS(aclrtCreateLabelList(label_used_.data(), label_used_.size(), &(label_switch_label_list_[op_index])));
  return ACL_SUCCESS;
}

aclError Om2Model::CreateLabelListForLabelGotoEx(uint32_t op_index, uint32_t label_index)
{
  label_goto_ex_label_list_[op_index] = nullptr;
  const auto it = label_goto_args_.find(label_index);
  if (it != label_goto_args_.cend()) {
    label_goto_ex_label_list_[op_index] = it->second.first;
  } else {
    label_used_.resize(1, nullptr);
    label_used_[0] = label_list_[static_cast<size_t>(label_index)];
    OM2_CHK_STATUS(aclrtCreateLabelList(label_used_.data(), label_used_.size(), &(label_goto_ex_label_list_[op_index])));
    label_goto_args_[label_index] = {label_goto_ex_label_list_[op_index], static_cast<uint32_t>(sizeof(rtLabelDevInfo))};
  }
  return ACL_SUCCESS;
}
} // namespace om2
)";
  ASSERT_EQ(header_file, expected_header);
  ASSERT_EQ(resources_file, expected_resources);
}

#if 0
TEST_F(ControlTaskCodeGeneratorUt, GenerateControlTaskGeneratorCode_Ok) {
  GeneratorTestEnv env;
  const Om2RuntimeParam runtime_param{.mem_size = 4096U, .stream_num = 3U, .notify_num = 1U, .event_num = 1U,
                                      .label_num = 3U};
  const auto label_set_op = CreateOpDesc("LabelSet_0", "LabelSet", 10, 0);
  ASSERT_TRUE(AttrUtils::SetInt(label_set_op, ATTR_NAME_LABEL_SWITCH_INDEX, 0));
  domi::TaskDef label_set_task;
  label_set_task.set_type(static_cast<uint32_t>(ModelTaskType::MODEL_TASK_LABEL_SET));
  label_set_task.set_stream_id(0U);
  label_set_task.mutable_label_set()->set_op_index(10U);

  const auto stream_active_op = CreateOpDesc("Stream_0", "StreamActive", 11, 0);
  ASSERT_TRUE(AttrUtils::SetListInt(stream_active_op, ATTR_NAME_ACTIVE_STREAM_LIST, {2}));
  domi::TaskDef stream_active_task;
  stream_active_task.set_type(static_cast<uint32_t>(ModelTaskType::MODEL_TASK_STREAM_ACTIVE));
  stream_active_task.set_stream_id(0U);
  stream_active_task.mutable_stream_active()->set_op_index(11U);

  const auto label_switch_op = CreateOpDesc("SwitchByIndex", "LabelSwitchByIndex", 21, 0, 1, 1);
  label_switch_op->SetInputOffset({1024});
  ASSERT_TRUE(AttrUtils::SetListInt(label_switch_op, ATTR_NAME_LABEL_SWITCH_LIST, {1, 2}));
  SetSourceOutputEdges(env, 20, 1U);
  SetInputEdges(env, 21, {20}, {0}, 1U);
  domi::TaskDef label_switch_task;
  label_switch_task.set_type(static_cast<uint32_t>(ModelTaskType::MODEL_TASK_STREAM_LABEL_SWITCH_BY_INDEX));
  label_switch_task.set_stream_id(0U);
  auto *label_switch_def = label_switch_task.mutable_label_switch_by_index();
  label_switch_def->set_op_index(21U);
  label_switch_def->set_label_max(2U);

  const auto label_goto_op = CreateOpDesc("LabelGoto", "LabelGotoEx", 22, 0);
  ASSERT_TRUE(AttrUtils::SetInt(label_goto_op, ATTR_NAME_LABEL_SWITCH_INDEX, 0));
  domi::TaskDef label_goto_task;
  label_goto_task.set_type(static_cast<uint32_t>(ModelTaskType::MODEL_TASK_STREAM_LABEL_GOTO));
  label_goto_task.set_stream_id(0U);
  label_goto_task.mutable_label_goto_ex()->set_op_index(22U);

  const auto event_record_op = CreateOpDesc("NetOutput", "NetOutput", 30, 0);
  domi::TaskDef event_record_task;
  event_record_task.set_type(static_cast<uint32_t>(ModelTaskType::MODEL_TASK_EVENT_RECORD));
  event_record_task.set_stream_id(0U);
  event_record_task.set_event_id(0U);
  event_record_task.mutable_event_ex()->set_op_index(30U);

  const auto event_wait_op = CreateOpDesc("While", "While", 31, 0);
  domi::TaskDef event_wait_task;
  event_wait_task.set_type(static_cast<uint32_t>(ModelTaskType::MODEL_TASK_EVENT_WAIT));
  event_wait_task.set_stream_id(0U);
  event_wait_task.set_event_id(0U);
  event_wait_task.mutable_event_ex()->set_op_index(31U);

  const auto notify_record_op = CreateOpDesc("input", "Data", 32, 0);
  domi::TaskDef notify_record_task;
  notify_record_task.set_type(static_cast<uint32_t>(ModelTaskType::MODEL_TASK_NOTIFY_RECORD));
  notify_record_task.set_stream_id(0U);
  notify_record_task.set_notify_id(0U);
  notify_record_task.set_id(32U);

  const auto notify_wait_op = CreateOpDesc("While", "While", 33, 0);
  domi::TaskDef notify_wait_task;
  notify_wait_task.set_type(static_cast<uint32_t>(ModelTaskType::MODEL_TASK_NOTIFY_WAIT));
  notify_wait_task.set_stream_id(0U);
  notify_wait_task.set_notify_id(0U);
  notify_wait_task.set_id(33U);

  auto label_set_generator = std::make_shared<LabelSetTaskCodeGenerator>();
  auto stream_active_generator = std::make_shared<StreamActiveTaskCodeGenerator>();
  auto label_switch_generator = std::make_shared<LabelSwitchByIndexTaskCodeGenerator>();
  auto label_goto_generator = std::make_shared<LabelGotoExTaskCodeGenerator>();
  auto event_record_generator = std::make_shared<EventRecordTaskCodeGenerator>();
  auto event_wait_generator = std::make_shared<EventWaitTaskCodeGenerator>();
  auto notify_record_generator = std::make_shared<NotifyRecordTaskCodeGenerator>();
  auto notify_wait_generator = std::make_shared<NotifyWaitTaskCodeGenerator>();

  auto label_switch_init_ctx = CreateTaskInitContext(env, label_switch_op, label_switch_task, runtime_param);
  ASSERT_EQ(label_switch_generator->GenTaskInitCode(label_switch_init_ctx), SUCCESS);
  auto label_goto_init_ctx = CreateTaskInitContext(env, label_goto_op, label_goto_task, runtime_param);
  ASSERT_EQ(label_goto_generator->GenTaskInitCode(label_goto_init_ctx), SUCCESS);

  auto label_set_ctx = CreateTaskDistributionContext(env, label_set_op, label_set_task, 10, runtime_param);
  ASSERT_EQ(label_set_generator->GenTaskDistributionCode(label_set_ctx), SUCCESS);
  auto stream_active_ctx = CreateTaskDistributionContext(env, stream_active_op, stream_active_task, 11, runtime_param);
  ASSERT_EQ(stream_active_generator->GenTaskDistributionCode(stream_active_ctx), SUCCESS);
  auto label_switch_ctx = CreateTaskDistributionContext(env, label_switch_op, label_switch_task, 21, runtime_param);
  ASSERT_EQ(label_switch_generator->GenTaskDistributionCode(label_switch_ctx), SUCCESS);
  auto label_goto_ctx = CreateTaskDistributionContext(env, label_goto_op, label_goto_task, 22, runtime_param);
  ASSERT_EQ(label_goto_generator->GenTaskDistributionCode(label_goto_ctx), SUCCESS);
  auto event_record_ctx = CreateTaskDistributionContext(env, event_record_op, event_record_task, 30, runtime_param);
  ASSERT_EQ(event_record_generator->GenTaskDistributionCode(event_record_ctx), SUCCESS);
  auto event_wait_ctx = CreateTaskDistributionContext(env, event_wait_op, event_wait_task, 31, runtime_param);
  ASSERT_EQ(event_wait_generator->GenTaskDistributionCode(event_wait_ctx), SUCCESS);
  auto notify_record_ctx = CreateTaskDistributionContext(env, notify_record_op, notify_record_task, 32, runtime_param);
  ASSERT_EQ(notify_record_generator->GenTaskDistributionCode(notify_record_ctx), SUCCESS);
  auto notify_wait_ctx = CreateTaskDistributionContext(env, notify_wait_op, notify_wait_task, 33, runtime_param);
  ASSERT_EQ(notify_wait_generator->GenTaskDistributionCode(notify_wait_ctx), SUCCESS);

  auto impl_ctx = CreateTaskDistributionImplContext(env);
  ASSERT_EQ(label_set_generator->GenDistributionImplCode(impl_ctx), SUCCESS);
  ASSERT_EQ(stream_active_generator->GenDistributionImplCode(impl_ctx), SUCCESS);
  ASSERT_EQ(label_switch_generator->GenDistributionImplCode(impl_ctx), SUCCESS);
  ASSERT_EQ(label_goto_generator->GenDistributionImplCode(impl_ctx), SUCCESS);
  ASSERT_EQ(event_record_generator->GenDistributionImplCode(impl_ctx), SUCCESS);
  ASSERT_EQ(event_wait_generator->GenDistributionImplCode(impl_ctx), SUCCESS);
  ASSERT_EQ(notify_record_generator->GenDistributionImplCode(impl_ctx), SUCCESS);
  ASSERT_EQ(notify_wait_generator->GenDistributionImplCode(impl_ctx), SUCCESS);

  std::stringstream output;
  EmitCodeFromNodes(env.nodes, output);
  const std::string expected = R"(  OM2_CHK_STATUS(CreateLabelListForLabelSwitch(21, {1, 2}));
  OM2_CHK_STATUS(CreateLabelListForLabelGotoEx(22, 0));
  // ============================= LabelSet_0 ===============================
  OM2_CHK_STATUS(KernelLabelSetDistribute(label_list_[0], stream_list_[0]));
  // ============================= Stream_0 ===============================
  OM2_CHK_STATUS(KernelStreamActiveDistribute("Stream_0", stream_list_[2], stream_list_[0]));
  // ============================= SwitchByIndex ===============================
  auto op21_input0 = GET_ADDR(total_dev_mem_ptr_, 1024);
  OM2_CHK_STATUS(KernelLabelSwitchByIndexDistribute(op21_input0, 2, label_switch_label_list_[21], stream_list_[0]));
  // ============================= LabelGoto ===============================
  void *op22_index_value{nullptr};
  OM2_CHK_STATUS(MallocDynamicMemory(op22_index_value, sizeof(uint64_t), 64));
  OM2_CHK_STATUS(aclrtMemcpy(op22_index_value, sizeof(uint64_t), &label_goto_branch_index, sizeof(uint64_t), ACL_MEMCPY_HOST_TO_DEVICE));
  label_goto_ex_index_values_.push_back(op22_index_value);
  OM2_CHK_STATUS(KernelLabelGotoExDistribute(op22_index_value, 1, label_goto_ex_label_list_[22], stream_list_[0]));
  // ============================= NetOutput ===============================
  OM2_CHK_STATUS(KernelEventRecordDistribute("NetOutput", event_list_[0], stream_list_[0]));
  // ============================= While ===============================
  OM2_CHK_STATUS(KernelEventWaitDistribute("While", event_list_[0], stream_list_[0]));
  // ============================= input ===============================
  OM2_CHK_STATUS(KernelNotifyRecordDistribute("input", notify_list_[0], stream_list_[0]));
  // ============================= While ===============================
  OM2_CHK_STATUS(KernelNotifyWaitDistribute("While", notify_list_[0], stream_list_[0]));
aclError KernelLabelSetDistribute(aclrtLabel label, aclrtStream stream) {
  OM2_CHK_STATUS(aclrtSetLabel(label, stream));
  return ACL_SUCCESS;
}

aclError KernelStreamActiveDistribute(const char_t *const op_name, aclrtStream active_stream, aclrtStream stream) {
  OM2_CHK_RT(rtSetTaskTag(op_name));
  OM2_CHK_STATUS(aclrtActiveStream(active_stream, stream));
  return ACL_SUCCESS;
}

aclError KernelLabelSwitchByIndexDistribute(void *ptr, uint32_t maxValue, aclrtLabelList labelList, aclrtStream stream) {
  OM2_CHK_STATUS(aclrtSwitchLabelByIndex(ptr, maxValue, labelList, stream));
  return ACL_SUCCESS;
}


#define RT_MEMORY_TS (0x40U)
#define GE_MODULE_NAME_U16 static_cast<uint16_t>(45)
aclError MallocDynamicMemory(void *&dev_ptr, const size_t size, const uint32_t mem_type) {
  const auto block_size = (mem_type == RT_MEMORY_TS) ? (4U * 1024U) : (2U * 1024U * 1024U);
  const auto aligned_size = (size + 512 - 1U) / 512 * 512;
  const auto final_block_size = (aligned_size + block_size - 1U) / block_size * block_size;
  const auto rt_ret = rtMalloc(&dev_ptr, final_block_size, mem_type, GE_MODULE_NAME_U16);
  if ((rt_ret != RT_ERROR_NONE) || (dev_ptr == nullptr)) {
    return ACL_ERROR_FAILURE;
  }
  OM2_CHK_TRUE(rtMemset(dev_ptr, block_size, 0U, block_size) == RT_ERROR_NONE);
  return ACL_SUCCESS;
}

aclError KernelLabelGotoExDistribute(void *ptr, uint32_t maxValue, aclrtLabelList labelList, aclrtStream stream) {
  OM2_CHK_STATUS(aclrtSwitchLabelByIndex(ptr, maxValue, labelList, stream));
  return ACL_SUCCESS;
}

aclError KernelEventRecordDistribute(const char_t *const op_name, aclrtEvent event, aclrtStream stream) {
  OM2_CHK_RT(rtSetTaskTag(op_name));
  OM2_CHK_STATUS(aclrtRecordEvent(event, stream));
  return ACL_SUCCESS;
}

aclError KernelEventWaitDistribute(const char_t *const op_name, aclrtEvent event, aclrtStream stream) {
  OM2_CHK_RT(rtSetTaskTag(op_name));
  OM2_CHK_RT(aclrtStreamWaitEvent(stream, event));
  OM2_CHK_RT(rtSetTaskTag(op_name));
  OM2_CHK_STATUS(aclrtResetEvent(event, stream));
  return ACL_SUCCESS;
}

aclError KernelNotifyRecordDistribute(const char_t *const op_name, aclrtNotify notify, aclrtStream stream) {
  OM2_CHK_RT(rtSetTaskTag(op_name));
  OM2_CHK_STATUS(aclrtRecordNotify(notify, stream));
  return ACL_SUCCESS;
}

aclError KernelNotifyWaitDistribute(const char_t *const op_name, aclrtNotify notify, aclrtStream stream) {
  OM2_CHK_RT(rtSetTaskTag(op_name));
  OM2_CHK_STATUS(aclrtWaitAndResetNotify(notify, stream, UINT32_MAX));
  return ACL_SUCCESS;
}
)";
  ASSERT_EQ(output.str(), expected + "\n");
}

TEST_F(ControlTaskCodeGeneratorUt, GenerateMixedRtsTaskGeneratorCode_Ok) {
  GeneratorTestEnv env;
  const Om2RuntimeParam runtime_param{.mem_size = 4096U, .stream_num = 3U, .logic_mem_base = 0U};

  const auto stream_switch_op = CreateOpDesc("StreamSwitch", "StreamSwitch", 40, 1, 2, 1);
  stream_switch_op->SetInputOffset({128, 256});
  ASSERT_TRUE(AttrUtils::SetInt(stream_switch_op, ATTR_NAME_STREAM_SWITCH_COND, static_cast<int64_t>(RT_EQUAL)));
  ASSERT_TRUE(AttrUtils::SetInt(stream_switch_op, ATTR_NAME_SWITCH_DATA_TYPE, static_cast<int64_t>(RT_SWITCH_INT64)));
  ASSERT_TRUE(AttrUtils::SetListInt(stream_switch_op, ATTR_NAME_ACTIVE_STREAM_LIST, {2}));
  SetSourceOutputEdges(env, 1, 1U);
  SetSourceOutputEdges(env, 2, 1U);
  SetInputEdges(env, 40, {1, 2}, {0, 0}, 1U);
  domi::TaskDef stream_switch_task;
  stream_switch_task.set_type(static_cast<uint32_t>(ModelTaskType::MODEL_TASK_STREAM_SWITCH));
  stream_switch_task.set_stream_id(1U);
  stream_switch_task.mutable_stream_switch()->set_op_index(40U);

  const auto memcpy_async_op = CreateOpDesc("MemcpyAsync", "MemcpyAsync", 50, 2, 1, 1);
  SetSourceOutputEdges(env, 3, 1U);
  SetInputEdges(env, 50, {3}, {0}, 1U);
  domi::TaskDef memcpy_async_task;
  memcpy_async_task.set_type(static_cast<uint32_t>(ModelTaskType::MODEL_TASK_MEMCPY_ASYNC));
  memcpy_async_task.set_stream_id(2U);
  auto *memcpy_async_def = memcpy_async_task.mutable_memcpy_async();
  memcpy_async_def->set_op_index(50U);
  memcpy_async_def->set_src(384U);
  memcpy_async_def->set_dst(640U);
  memcpy_async_def->set_dst_max(64U);
  memcpy_async_def->set_count(32U);
  memcpy_async_def->set_kind(static_cast<uint32_t>(RT_MEMCPY_HOST_TO_DEVICE));

  auto stream_switch_generator = std::make_shared<StreamSwitchTaskCodeGenerator>();
  auto memcpy_async_generator = std::make_shared<MemcpyAsyncTaskCodeGenerator>();

  auto stream_switch_ctx =
      CreateTaskDistributionContext(env, stream_switch_op, stream_switch_task, 40, runtime_param);
  ASSERT_EQ(stream_switch_generator->GenTaskDistributionCode(stream_switch_ctx), SUCCESS);
  auto memcpy_async_ctx = CreateTaskDistributionContext(env, memcpy_async_op, memcpy_async_task, 50, runtime_param);
  ASSERT_EQ(memcpy_async_generator->GenTaskDistributionCode(memcpy_async_ctx), SUCCESS);

  auto impl_ctx = CreateTaskDistributionImplContext(env);
  ASSERT_EQ(stream_switch_generator->GenDistributionImplCode(impl_ctx), SUCCESS);
  ASSERT_EQ(memcpy_async_generator->GenDistributionImplCode(impl_ctx), SUCCESS);

  std::stringstream output;
  EmitCodeFromNodes(env.nodes, output);
  const std::string expected = R"(  // ============================= StreamSwitch ===============================
  OM2_CHK_STATUS(KernelStreamSwitchDistribute("StreamSwitch", op40_input0, static_cast<rtCondition_t>(0), op40_input1, stream_list_[2], stream_list_[1], static_cast<rtSwitchDataType_t>(1)));
  // ============================= MemcpyAsync ===============================
  auto op50_input0 = GET_ADDR(total_dev_mem_ptr_, 384);
  auto op50_output0 = GET_ADDR(total_dev_mem_ptr_, 640);
  const char *op50_name = "MemcpyAsync";
  OM2_CHK_STATUS(KernelMemcpyAsyncDistribute(op50_name, op50_output0, 64, op50_input0, 32, static_cast<rtMemcpyKind_t>(1), stream_list_[2], 0));
aclError KernelStreamSwitchDistribute(const char_t *const op_name, void *input_ptr,
    rtCondition_t cond, void *value_ptr, aclrtStream true_stream, aclrtStream stream, rtSwitchDataType_t data_type) {
  OM2_CHK_RT(rtSetTaskTag(op_name));
  OM2_CHK_RT(rtStreamSwitchEx(input_ptr, cond, value_ptr, true_stream, stream, data_type));
  return ACL_SUCCESS;
}


constexpr size_t memcpy_async_size = 7U;
aclError KernelMemcpyAsyncDistribute(const char_t *const op_name, void *dst, uint64_t destMax, void *src,
    uint64_t count, const rtMemcpyKind_t kind, aclrtStream &stream, const uint32_t qosCfg) {
  OM2_CHK_RT(rtSetTaskTag(op_name));
  std::array<uintptr_t, memcpy_async_size> inputs = {reinterpret_cast<uintptr_t>(dst),
                                                     static_cast<uintptr_t>(destMax),
                                                     reinterpret_cast<uintptr_t>(src),
                                                     static_cast<uintptr_t>(count),
                                                     static_cast<uintptr_t>(kind),
                                                     reinterpret_cast<uintptr_t>(stream),
                                                     static_cast<uintptr_t>(qosCfg)};
  OM2_CHK_RT(rtGeneralCtrl(&(inputs[0U]), static_cast<uint32_t>(memcpy_async_size), 0));
  return ACL_SUCCESS;
}
)";
  ASSERT_EQ(output.str(), expected + "\n");
}

TEST_F(ControlTaskCodeGeneratorUt, GenerateAicpuArgsOffsetMap_Ok) {
  GeneratorTestEnv env;
  const Om2RuntimeParam runtime_param{.mem_size = 4096U};

  const auto src_op = CreateOpDesc("Data", "Data", 60, 0, 0, 1);
  src_op->SetOutputOffset({128});
  SetSourceOutputEdges(env, 60, 1U);

  const auto aicpu_op = CreateOpDesc("AicpuAdd", "Add", 61, 0, 1, 1);
  aicpu_op->SetInputOffset({128});
  aicpu_op->SetOutputOffset({256});
  SetInputEdges(env, 61, {60}, {0}, 1U);

  domi::TaskDef aicpu_task;
  aicpu_task.set_type(static_cast<uint32_t>(ModelTaskType::MODEL_TASK_KERNEL));
  aicpu_task.set_stream_id(0U);
  auto *kernel_def = aicpu_task.mutable_kernel();
  kernel_def->set_kernel_name("aicpu_stub");
  kernel_def->mutable_context()->set_kernel_type(static_cast<uint32_t>(ccKernelType::AI_CPU));
  kernel_def->mutable_context()->set_op_index(61U);
  AicpuTaskArgs args = {};
  args.head.length = sizeof(args);
  args.head.ioAddrNum = 2U;
  kernel_def->set_args(reinterpret_cast<const char *>(&args), args.head.length);
  kernel_def->set_args_size(args.head.length);
  const auto ext_info = GetFakeAicpuExtInfo();
  kernel_def->set_kernel_ext_info(ext_info.data(), ext_info.size());
  kernel_def->set_kernel_ext_info_size(ext_info.size());
  env.func_handle_indices["Addaicpu_stub"] = 0U;

  auto ctx = CreateTaskDistributionContext(env, aicpu_op, aicpu_task, 61, runtime_param, {128, 256});
  KernelTaskCodeGenerator generator;
  ASSERT_EQ(generator.GenTaskDistributionCode(ctx), SUCCESS);

  ASSERT_EQ(env.args_info.args_sizes.size(), 1U);
  EXPECT_EQ(env.args_info.args_sizes[0], sizeof(AicpuTaskArgs));
  ASSERT_EQ(env.args_info.args_offset.size(), 1U);
  EXPECT_EQ(env.args_info.args_offset[0], 0U);
  EXPECT_EQ(env.args_info.host_args_len, 72U);

  std::vector<std::pair<uint64_t, uint64_t>> offsets(env.args_info.io_addr_offset_map.begin(),
                                                     env.args_info.io_addr_offset_map.end());
  ASSERT_EQ(offsets.size(), 2U);
  EXPECT_EQ(offsets[0].first, 128U);
  EXPECT_EQ(offsets[0].second, 20U);
  EXPECT_EQ(offsets[1].first, 256U);
  EXPECT_EQ(offsets[1].second, 28U);
}
#endif

}  // namespace
}  // namespace ge
