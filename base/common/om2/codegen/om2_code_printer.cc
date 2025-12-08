/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/
#include <fstream>
#include "debug/ge_log.h"
#include "om2_code_printer.h"

namespace ge {
void Om2CodePrinter::AddTaskCodeLine(TaskCodeSectionIndex task_code_section_index, const std::string &input_string) {
  auto &task_code_string_stream = task_code_outputs_[static_cast<size_t>(task_code_section_index)];
  task_code_string_stream << input_string << std::endl;
}
void Om2CodePrinter::AppendTaskCodeLine(TaskCodeSectionIndex task_code_section_index) {
  auto &task_code_string_stream = task_code_outputs_[static_cast<size_t>(task_code_section_index)];
  AddLine(task_code_string_stream.str());
  task_code_string_stream.clear();
}
void Om2CodePrinter::AddLine(const std::string &input_string) {
  output_ << input_string << std::endl;
}
std::string Om2CodePrinter::GetOutputStr() const {
  return output_.str();
}
}  // namespace ge