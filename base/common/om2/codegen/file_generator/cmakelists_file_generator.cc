/* Copyright (c) 2026 Huawei Technologies Co., Ltd.
* This file is a part of the CANN Open Software.
* Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
* Please refer to the License for details. You may not use this file except in compliance with the License.
* THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
* INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
* See LICENSE in the root of the software repository for the full text of the License.
* ===================================================================================================================*/

#include "cmakelists_file_generator.h"


namespace ge {
constexpr int32_t kCppFileExtLen = 4;
void CMakeListsFileGenerator::AddLine(const std::string &content) {
  code_printer_->AddLine(GeneratedFileIndex::kCMakeListsFile, content);
}

Status CMakeListsFileGenerator::GenBody() {
  std::vector<std::string> all_files;
  code_printer_->GetOutputFileNames(all_files);
  std::string ascend_install_path;
  GE_ASSERT_SUCCESS(Om2Utils::GetAscendHomePath(ascend_install_path), "Failed to get Ascend install path");
  std::stringstream cpp_file_str;
  for (const auto &file : all_files) {
    if (!file.empty() && file.size() >= kCppFileExtLen &&
        file.compare(file.size() - kCppFileExtLen, kCppFileExtLen, ".cpp") == 0) {
      cpp_file_str << "  " << file << std::endl;
    }
  }
  auto lib_name = context_->ge_model->GetName() + "_om2";
  std::string cmakelists_content = R"(cmake_minimum_required(VERSION 3.10)
project(resnet50_om2 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if (NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(CANN_ROOT )" + ascend_install_path + R"()

include_directories(
  ${CANN_ROOT}/include
  ${CANN_ROOT}/pkg_inc
  ${CANN_ROOT}/pkg_inc/runtime
  ${CANN_ROOT}/pkg_inc/runtime/runtime
  ${CANN_ROOT}/pkg_inc/profiling
  ${CMAKE_CURRENT_SOURCE_DIR}/include
)

set(SRC_FILES
)" + cpp_file_str.str() +
                                   R"()

add_library()" + lib_name + R"( SHARED ${SRC_FILES})

target_link_directories()" + lib_name + R"( PRIVATE
  ${CANN_ROOT}/lib64
)

target_link_libraries()" + lib_name + R"( PRIVATE
  ascendcl
  runtime
)

target_link_options()" + lib_name + R"( PRIVATE
  -Wl,--no-as-needed
))";
  AddLine(cmakelists_content);
  return SUCCESS;
}

REGISTER_FILE_CODE_GENERATOR(kCMakeListsFile, CMakeListsFileGenerator);
} // namespace ge