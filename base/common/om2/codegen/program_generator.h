/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef AIR_CXX_BASE_COMMON_OM2_CODEGEN_PROGRAM_GENERATOR_H_
#define AIR_CXX_BASE_COMMON_OM2_CODEGEN_PROGRAM_GENERATOR_H_

#include <array>
#include <set>
#include <string>
#include <unordered_set>
#include <vector>
#include "om2_codegen.h"
#include "common/om2/codegen/handler/task_code_handler_factory.h"
#include "common/om2/codegen/om2_codegen_types.h"
#include "common/om2/codegen/handler/task_code_handler/task_code_handler.h"
#include "common/om2/codegen/ast/ast_build_context.h"
#include "framework/common/ge_inner_error_codes.h"

namespace ge {
#define EMIT_CODE(ss, code) (ss << code << '\n')

class ProgramGenerator {
 public:
  ProgramGenerator(AstBuildContext &ast, const std::vector<TaskCodeHandlerPtr> &task_code_handlers,
                   const Om2Document &om2_doc)
      : ast_(ast), task_code_handler_list_(task_code_handlers), om2_doc_(om2_doc) {}
  Status GenerateProgram();
  Status EmitProgram();
  Status GenerateMakeFile();
  const ProgramFile &GetProgramFile(const GeneratedFileIndex file_index) const {
    return program_files_[static_cast<size_t>(file_index)];
  }

 private:
  Status GenerateInterfaceHeader();
  Status GenerateResourcesSource();
  Status GenerateKernelRegSource();
  Status GenerateArgsManagerSource();
  Status GenerateLoadAndRunSource();

  ProgramFile &MutableProgramFile(const GeneratedFileIndex file_index) {
    return program_files_[static_cast<size_t>(file_index)];
  }
  void ResetProgramFile(const GeneratedFileIndex file_index) {
    auto &file = MutableProgramFile(file_index);
    file.unit = nullptr;
    file.content.clear();
  }

  AstBuildContext &ast_;
  std::vector<TaskCodeHandlerPtr> task_code_handler_list_;
  std::array<ProgramFile, static_cast<size_t>(GeneratedFileIndex::kEnd)> program_files_{};
  uint64_t args_table_index_ = 0U;
  Om2Document om2_doc_;
};
}  // namespace ge

#endif  // AIR_CXX_BASE_COMMON_OM2_CODEGEN_PROGRAM_GENERATOR_H_
