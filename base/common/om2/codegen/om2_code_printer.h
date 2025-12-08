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
constexpr size_t kTaskCodeSectionSize = 4;
enum class TaskCodeSectionIndex {
  kBinRegister = 0U,
  kArgsPreparation,
  kTaskDistribution,
  kDistributionImpl,
  kEnd
};
class Om2CodePrinter {
 public:
  // 默认无函数构造
  Om2CodePrinter() {
    task_code_outputs_.resize(kTaskCodeSectionSize);
  }
  ~Om2CodePrinter() = default;
  void AddLine(const std::string& input_string);
  void AddTaskCodeLine(TaskCodeSectionIndex task_code_section_index, const std::string& input_string);
  void AppendTaskCodeLine(TaskCodeSectionIndex task_code_section_index);
  std::string GetOutputStr() const;
 private:
  std::vector<std::stringstream> task_code_outputs_;
  std::stringstream output_;
};
}  // namespace ge

#endif  // AIR_CXX_BASE_COMMON_OM2_CODEGEN_OM2_CODE_PRINTER_H_