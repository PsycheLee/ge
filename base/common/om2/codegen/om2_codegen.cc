/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
* This file is a part of the CANN Open Software.
* Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
* Please refer to the License for details. You may not use this file except in compliance with the License.
* THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
* INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
* See LICENSE in the root of the software repository for the full text of the License.
* ===================================================================================================================*/

#include <fstream>
#include "om2_codegen.h"
#include "common/helper/om2/om2_utils.h"
#include "common/opskernel/ops_kernel_info_types.h"
#include "common/compile_profiling/ge_call_wrapper.h"
#include "code_generator_factory.h"
#include "task_code_generator/task_code_generator.h"
#include "file_generator/file_generator.h"
#include "graph/utils/op_type_utils.h"
#include "graph/debug/ge_attr_define.h"
#include "mmpa/mmpa_api.h"

namespace ge {
namespace {
constexpr int32_t kCppFileExtLen = 4;
void InitRuntimeParams(const GeModelPtr &ge_model, Om2RuntimeParam &runtime_param) {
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
   // TODO: 适配所有task类型后去除
   if (!Om2Utils::IsSupportedTask(task_type)) {
     continue;
   }
   auto &task_code_generator = task_code_generator_list.at(i);
   task_code_generator = CodeGeneratorFactory<ModelTaskType, TaskCodeGeneratorPtr>::Instance().Create(task_type);
   GE_ASSERT_NOTNULL(task_code_generator, "Failed to create task code generator from type %d, task index %zu",
                     task_def->type(), i);
 }
 return SUCCESS;
}

Status CreateFileCodeGenerators(std::vector<FileGeneratorPtr> &file_code_generator_list, Om2CodegenContext &context,
                               Om2CodePrinter &code_printer) {
 const size_t count = static_cast<size_t>(GeneratedFileIndex::kEnd);
 file_code_generator_list.resize(count);
 for (size_t i = 0; i < count; ++i) {
   auto file_type = static_cast<GeneratedFileIndex>(i);
   auto &file_code_generator = file_code_generator_list.at(i);
   file_code_generator = CodeGeneratorFactory<GeneratedFileIndex, FileGeneratorPtr>::Instance().Create(file_type);
   file_code_generator->Init(context, code_printer);
   GE_ASSERT_NOTNULL(file_code_generator, "Failed to create file code generator from type %zu", i);
 }
 return SUCCESS;
}
}  // namespace

Om2Codegen::~Om2Codegen() {
 if (is_code_compiled_ && mmAccess2(ws_dir_.c_str(), M_F_OK) == EN_OK) {
   Om2Utils::RmOm2WorkspaceDir(ws_dir_);
 }
}

Status Om2Codegen::Om2CodegenAndCompile(const ge::GeModelPtr &ge_model, vector<std::string> &output_file_paths) {
 is_code_compiled_ = false;
 Om2CodegenContext context;
 context.ge_model = ge_model;
 CreateTaskCodeGenerators(ge_model, context.task_code_generator_list);
 GE_ASSERT_SUCCESS(Om2Utils::CreateOm2WorkspaceDir(context.runtime_ws_dir, "runtime"));
 std::string ws_dir;
 GE_ASSERT_SUCCESS(Om2Utils::GetOm2WorkspaceDir(ws_dir, ""));
 ws_dir_ = ws_dir;
 Om2CodePrinter code_printer(ge_model->GetName(), context.runtime_ws_dir);
 InitRuntimeParams(ge_model, context.runtime_param);

 std::vector<FileGeneratorPtr> file_code_generators;
 CreateFileCodeGenerators(file_code_generators, context, code_printer);
 for (auto &gen : file_code_generators) {
   gen->Generate();
 }

 std::vector<std::string> cpp_file_paths;
 std::vector<std::string> all_file_paths;
 code_printer.GetOutputFilePaths(all_file_paths);
 for (const auto &path : all_file_paths) {
   if (!path.empty() && path.size() >= kCppFileExtLen &&
       path.compare(path.size() - kCppFileExtLen, kCppFileExtLen, ".cpp") == 0) {
     cpp_file_paths.push_back(path);
   }
 }
 code_printer.WriteFiles(context.runtime_ws_dir);
 const std::string so_file_path = context.runtime_ws_dir + "lib" + ge_model->GetName() + "_om2.so";
 GE_ASSERT_SUCCESS(Om2Utils::CompileGeneratedCppToSo(cpp_file_paths, so_file_path));
 is_code_compiled_ = true;
 GE_ASSERT_TRUE(mmAccess2(so_file_path.c_str(), M_F_OK) == EN_OK);
 output_file_paths.insert(output_file_paths.end(), all_file_paths.begin(), all_file_paths.end());
 output_file_paths.push_back(so_file_path);
 return SUCCESS;
}
}  // namespace ge
