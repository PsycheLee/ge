/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "om2_codegen.h"
#include <fstream>
#include <sstream>
#include "common/helper/om2/om2_utils.h"
#include "common/om2/codegen/om2_codegen_utils.h"
#include "common/compile_profiling/ge_call_wrapper.h"
#include "code_generator_factory.h"
#include "program_generator.h"
#include "om2_code_printer.h"
#include "common/om2/codegen/emitter/cpp_emitter.h"
#include "graph/debug/ge_attr_define.h"
#include "graph/utils/attr_utils.h"
#include "graph_metadef/graph/utils/file_utils.h"
#include "mmpa/mmpa_api.h"


namespace ge {
namespace {
constexpr int32_t kCppFileExtLen = 4;

void InitRuntimeParams(const GeModelPtr &ge_model, Om2RuntimeParam &runtime_param) {
  (void)AttrUtils::GetInt(ge_model, ATTR_MODEL_MEMORY_SIZE, runtime_param.mem_size);
  (void)AttrUtils::GetInt(ge_model, ATTR_MODEL_WEIGHT_SIZE, runtime_param.weight_size);
  (void)AttrUtils::GetInt(ge_model, ATTR_MODEL_STREAM_NUM, runtime_param.stream_num);
  (void)AttrUtils::GetInt(ge_model, ATTR_MODEL_NOTIFY_NUM, runtime_param.notify_num);
  (void)AttrUtils::GetInt(ge_model, ATTR_MODEL_EVENT_NUM, runtime_param.event_num);
  (void)AttrUtils::GetInt(ge_model, ATTR_MODEL_LABEL_NUM, runtime_param.label_num);
  GELOGI("[OM2] InitRuntimeParams: mem_size %lu, weight_size %lu, stream_num %u, notify_num %u, event_num %u, label_num %u",
         runtime_param.mem_size, runtime_param.weight_size, runtime_param.stream_num, runtime_param.notify_num,
         runtime_param.event_num, runtime_param.label_num);
}

bool CheckGraphNodes(const GeModelPtr &ge_model) {
  auto compute_graph = ge_model->GetGraph();
  GE_CHECK_NOTNULL(compute_graph);
  for (const auto &node : compute_graph->GetAllNodes()) {
    const auto &op_desc = node->GetOpDesc();
    GE_CHECK_NOTNULL(op_desc);
    if (Om2CodegenUtils::IsUnsupportedNodeType(op_desc->GetType())) {
      GELOGE(FAILED, "[OM2] Op %s has unsupported node type %s.", op_desc->GetNamePtr(), op_desc->GetType().c_str());
      return false;
    }
  }
  GELOGI("[OM2] Check graph nodes finish.");
  return true;
}

Status CreateTaskCodeGenerators(const ge::GeModelPtr &ge_model,
                                std::vector<TaskCodeGeneratorPtr> &task_code_generator_list) {
  const auto &model_task_def = ge_model->GetModelTaskDefPtr();
  const size_t task_size = static_cast<size_t>(model_task_def->task_size());
  task_code_generator_list.resize(task_size);
  for (size_t i = 0UL; i < task_size; ++i) {
    domi::TaskDef *const task_def = model_task_def->mutable_task(static_cast<int32_t>(i));
    auto task_type = static_cast<ModelTaskType>(task_def->type());
    // TODO: 适配所有task类型后去除，当前校验报错
    if (!Om2CodegenUtils::IsSupportedTask(task_type)) {
      GELOGE(FAILED, "[OM2] Unsupported task type %d, task def %s", static_cast<int32_t>(task_type),
             task_def->DebugString().c_str());
      return FAILED;
    }
    auto &task_code_generator = task_code_generator_list.at(i);
    task_code_generator = TaskCodeGeneratorFactory::Instance().Create(task_type);
    GE_ASSERT_NOTNULL(task_code_generator, "Failed to create task code generator from type %d, task index %zu",
                      task_def->type(), i);
    GELOGD("[OM2] TaskCodeGenerator for type %d is successfully created.", task_type);
  }
  return SUCCESS;
}

Status WriteProgramToFiles(const Program &program, const std::string &ws_dir, const std::string &model_name,
                              std::vector<std::string> &output_file_paths) {
  CppEmitter emitter;
  Om2CodePrinter code_printer(model_name, ws_dir);

  for (size_t i = 0U; i < static_cast<size_t>(GeneratedFileIndex::kEnd); i++) {
    if (program[i].empty()) {
      GELOGI("[OM2] Model %s program part %d has no content.", model_name.c_str(), i);
      continue;
    }
    for (const auto *node : program[i]) {
      if (node != nullptr) {
        std::string code_content;
        GE_ASSERT_SUCCESS(node->Accept(emitter, code_content), "[OM2] Program %zu code generation failed.", i);
        code_printer.AddLine(static_cast<GeneratedFileIndex>(i), code_content);
      }
    }
  }

  GE_ASSERT_SUCCESS(code_printer.WriteFiles(ws_dir));
  code_printer.GetOutputFilePaths(output_file_paths);
  GELOGI("[OM2] Model %s has finished the codegen process.", model_name.c_str());

  return SUCCESS;
}

}  // namespace

Om2Codegen::~Om2Codegen() {
  if (!is_code_compiled_ || mmAccess2(ws_dir_.c_str(), M_F_OK) != EN_OK) {
    return;
  }

  // 临时环境变量，调试用，正式方案清除
  const char *keep_ws = std::getenv("OM2_KEEP_WORKSPACE");
  if (keep_ws != nullptr && std::strcmp(keep_ws, "1") == 0) {
    GELOGI("[OM2] Keep workspace directory (OM2_KEEP_WORKSPACE=1): %s", ws_dir_.c_str());
    return;
  }

  Om2Utils::RmOm2WorkspaceDir(ws_dir_);
}

Status Om2Codegen::Om2CodegenAndCompile(const ge::GeModelPtr &ge_model, vector<std::string> &output_file_paths) {
  is_code_compiled_ = false;
  Om2CodegenContext context;
  context.ge_model = ge_model;
  GE_ASSERT_TRUE(CheckGraphNodes(ge_model));
  GE_ASSERT_SUCCESS(CreateTaskCodeGenerators(ge_model, context.task_code_generator_list));
  GE_ASSERT_SUCCESS(Om2Utils::CreateOm2WorkspaceDir(ws_dir_));
  context.runtime_ws_dir = ws_dir_ + "runtime/";
  GE_ASSERT_SUCCESS(ge::CreateDir(context.runtime_ws_dir), "Failed to create om2 work dir: [%s]",
                    context.runtime_ws_dir.c_str());
  InitRuntimeParams(ge_model, context.runtime_param);
  if (context.runtime_param.stream_num > 1) {
    GELOGE(FAILED, "Unsupport mutil-stream[%u] scenario.", context.runtime_param.stream_num);
    return FAILED;
  }

  Program program;
  GE_ASSERT_SUCCESS(GenerateKernelRegSource(context, program));
  GE_ASSERT_SUCCESS(GenerateInterfaceHeader(context, program));
  GE_ASSERT_SUCCESS(GenerateResourcesSource(context, program));
  GE_ASSERT_SUCCESS(GenerateLoadAndRunSource(context, program));
  GE_ASSERT_SUCCESS(GenerateCMakeLists(context, program));
  GE_ASSERT_SUCCESS(GenerateArgsManagerSource(context, program));

  std::vector<std::string> all_file_paths;
  GE_ASSERT_SUCCESS(WriteProgramToFiles(program, context.runtime_ws_dir, ge_model->GetName(), all_file_paths));

  std::vector<std::string> cpp_file_paths;
  for (const auto &path : all_file_paths) {
    if (!path.empty() && path.size() >= kCppFileExtLen &&
        path.compare(path.size() - kCppFileExtLen, kCppFileExtLen, ".cpp") == 0) {
      cpp_file_paths.push_back(path);
    }
  }

  const std::string so_file_path = context.runtime_ws_dir + "lib" + ge_model->GetName() + "_om2.so";
  GE_ASSERT_SUCCESS(Om2Utils::CompileGeneratedCppToSo(cpp_file_paths, so_file_path));
  is_code_compiled_ = true;
  GELOGI("[OM2] Model %s has finished generating source code files and compiling to the shared library.",
         ge_model->GetName().c_str());
  GE_ASSERT_TRUE(mmAccess2(so_file_path.c_str(), M_F_OK) == EN_OK);
  output_file_paths.insert(output_file_paths.end(), all_file_paths.begin(), all_file_paths.end());
  output_file_paths.push_back(so_file_path);
  return SUCCESS;
}
}  // namespace ge
