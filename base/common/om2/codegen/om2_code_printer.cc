/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/
#include <fstream>
#include "om2_code_printer.h"
#include "common/checker.h"

namespace ge {
void Om2CodePrinter::AddTaskCodeLine(TaskCodeSectionIndex task_code_section_index, const std::string &input_string) {
  auto &task_code_string_stream = task_code_outputs_[static_cast<size_t>(task_code_section_index)];
  task_code_string_stream << input_string << std::endl;
}

void Om2CodePrinter::AppendTaskCodeLine(GeneratedFileIndex generated_file_index, TaskCodeSectionIndex task_code_section_index) {
  auto &task_code_string_stream = task_code_outputs_[static_cast<size_t>(task_code_section_index)];
  AddLine(generated_file_index, task_code_string_stream.str());
  task_code_string_stream.clear();
}

void Om2CodePrinter::AddLine(GeneratedFileIndex generated_file_index, const std::string &input_string) {
  output_[static_cast<size_t>(generated_file_index)].content << input_string << std::endl;
}

void Om2CodePrinter::SetFileInfo(GeneratedFileIndex generated_file_index, const std::string &file_name,
                                 const std::string &base_dir) {
  output_[static_cast<size_t>(generated_file_index)].file_name = file_name;
  output_[static_cast<size_t>(generated_file_index)].file_path = base_dir + file_name;
}

void Om2CodePrinter::InitDefaultFileInfo(const std::string &model_name, const std::string &base_dir) {
  SetFileInfo(GeneratedFileIndex::kInterfaceHeaderFile, model_name + "_interface.h", base_dir);
  SetFileInfo(GeneratedFileIndex::kResourcesFile, model_name + "_resources.cpp", base_dir);
  SetFileInfo(GeneratedFileIndex::kKernelRegistryFile, model_name + "_kernel_reg.cpp", base_dir);
  SetFileInfo(GeneratedFileIndex::kLoadingAndRunningFile, model_name + "_load_and_run.cpp", base_dir);
  SetFileInfo(GeneratedFileIndex::kCMakeListsFile, "CMakeLists.txt", base_dir);
}

const std::string &Om2CodePrinter::GetFileName(GeneratedFileIndex generated_file_index) {
  return output_[static_cast<size_t>(generated_file_index)].file_name;
}

Status Om2CodePrinter::WriteFiles(const std::string &target_path) {
  for (const auto & generated_file_info : output_) {
    if (generated_file_info.file_name.empty()) {
      continue;
    }
    const auto &file_path = target_path + generated_file_info.file_name;
    const auto &file_content = generated_file_info.content.str();
    {
      std::ofstream om2_file(file_path);
      GE_ASSERT_TRUE(om2_file.good(), "Failed to open file: %s", file_path.c_str());
      om2_file << file_content << std::endl;
    }
  }
  return SUCCESS;
}

void Om2CodePrinter::GetOutputFilePaths(std::vector<std::string> &file_paths) {
  file_paths.clear();
  for (auto & generated_file_info : output_) {
    file_paths.push_back(generated_file_info.file_path);
  }
}
void Om2CodePrinter::GetOutputFileNames(std::vector<std::string> &file_names) {
  file_names.clear();
  for (auto & generated_file_info : output_) {
    file_names.push_back(generated_file_info.file_name);
  }
}
}  // namespace ge