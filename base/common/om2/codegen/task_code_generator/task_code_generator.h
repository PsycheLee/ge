/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
* This file is a part of the CANN Open Software.
* Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
* Please refer to the License for details. You may not use this file except in compliance with the License.
* THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
* INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
* See LICENSE in the root of the software repository for the full text of the License.
* ===================================================================================================================*/

#ifndef AIR_CXX_BASE_COMMON_OM2_CODEGEN_TASK_CODE_GENERATOR_TASK_CODE_GENERATOR_H_
#define AIR_CXX_BASE_COMMON_OM2_CODEGEN_TASK_CODE_GENERATOR_TASK_CODE_GENERATOR_H_

#include "common/om2/codegen/om2_code_printer.h"
#include "graph/op_desc.h"
#include "proto/task.pb.h"

namespace ge {
constexpr int64_t kInvalidOpIndex = -1;
class TaskCodeGenerator {
 public:
  TaskCodeGenerator() {}

  virtual Status GenBinRegisterCode(Om2CodePrinter &code_printer, const OpDescPtr &op_desc, const domi::TaskDef &task_def,
                                    std::unordered_map<std::string, uint32_t> &func_handle_indices) {
    (void)code_printer;
    (void)op_desc;
    (void)task_def;
    (void)func_handle_indices;
    return SUCCESS;
  }

  virtual Status GenTaskDistributionCode(Om2CodePrinter &code_printer, const OpDescPtr &op_desc,
                                         const domi::TaskDef &task_def,
                                         std::unordered_map<int64_t, std::string> &data_offset_to_varname,
                                         std::unordered_map<int64_t, std::string> &weight_offset_to_varname,
                                         std::unordered_map<std::string, uint32_t> &func_handle_indices) {
    (void)code_printer;
    (void)op_desc;
    (void)task_def;
    (void)data_offset_to_varname;
    (void)weight_offset_to_varname;
    (void)func_handle_indices;
    return SUCCESS;
  }

  virtual Status GenDistributionImplCode(Om2CodePrinter &code_printer) {
    (void)code_printer;
    return SUCCESS;
  }

  virtual int64_t ParseOpIndex(const domi::TaskDef &task_def) const {
    (void)task_def;
    return kInvalidOpIndex;
  }
};
}  // namespace ge

#endif  // AIR_CXX_BASE_COMMON_OM2_CODEGEN_TASK_CODE_GENERATOR_TASK_CODE_GENERATOR_H_