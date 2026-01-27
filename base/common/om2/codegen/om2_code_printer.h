/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_CXX_BASE_COMMON_OM2_CODEGEN_OM2_CODE_PRINTER_H_
#define AIR_CXX_BASE_COMMON_OM2_CODEGEN_OM2_CODE_PRINTER_H_
#include <string>
#include <sstream>
#include "ge_common/ge_api_error_codes.h"

namespace ge {
enum class TaskCodeSectionIndex {
  kBinRegister = 0U,
  kModelConst,
  kTaskDistribution,
  kDistributionImpl,
  kEnd
};
enum class GeneratedFileIndex {
  kKernelRegistryFile = 0U,
  kResourcesFile,
  kLoadingAndRunningFile,
  kInterfaceHeaderFile,
  kCMakeListsFile,
  kEnd
};
struct GeneratedFileInfo {
  std::string file_name;
  std::string file_path;
  std::stringstream content;
};
class Om2CodePrinter {
 public:
  Om2CodePrinter(const std::string &model_name, const std::string &base_dir) {
    task_code_outputs_.resize(static_cast<size_t>(TaskCodeSectionIndex::kEnd));
    output_.resize(static_cast<size_t>(GeneratedFileIndex::kEnd));
    InitDefaultFileInfo(model_name, base_dir);
  }
  ~Om2CodePrinter() = default;
  void AddLine(GeneratedFileIndex generated_file_index, const std::string &input_string);
  void AddTaskCodeLine(TaskCodeSectionIndex task_code_section_index, const std::string &input_string);
  void AppendTaskCodeLine(GeneratedFileIndex generated_file_index, TaskCodeSectionIndex task_code_section_index);
  const std::string &GetFileName(GeneratedFileIndex generated_file_index);
  Status WriteFiles(const std::string &target_path);
  void GetOutputFilePaths(std::vector<std::string> &file_paths);
  void GetOutputFileNames(std::vector<std::string> &file_names);

 private:
  void SetFileInfo(GeneratedFileIndex generated_file_index, const std::string &file_name,
                                   const std::string &base_dir) ;
  void InitDefaultFileInfo(const std::string &model_name, const std::string &base_dir);

 private:
  std::vector<std::stringstream> task_code_outputs_;
  std::vector<GeneratedFileInfo> output_;
};
}  // namespace ge

#endif  // AIR_CXX_BASE_COMMON_OM2_CODEGEN_OM2_CODE_PRINTER_H_