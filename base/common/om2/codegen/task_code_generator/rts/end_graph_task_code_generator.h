/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
* This file is a part of the CANN Open Software.
* Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
* Please refer to the License for details. You may not use this file except in compliance with the License.
* THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
* INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
* See LICENSE in the root of the software repository for the full text of the License.
* ===================================================================================================================*/

#ifndef AIR_CXX_BASE_COMMON_OM2_CODEGEN_TASK_CODE_GENERATOR_RTS_END_GRAPH_TASK_CODE_GENERATOR_H_
#define AIR_CXX_BASE_COMMON_OM2_CODEGEN_TASK_CODE_GENERATOR_RTS_END_GRAPH_TASK_CODE_GENERATOR_H_

#include "common/om2/codegen/task_code_generator/task_code_generator.h"
namespace ge {
class EndGraphTaskCodeGenerator : public TaskCodeGenerator {
  Status GenTaskDistributionCode(Om2CodePrinter &code_printer, const OpDescPtr &op_desc, const domi::TaskDef &task_def,
                                 std::unordered_map<int64_t, std::string> &data_offset_to_varname,
                                 std::unordered_map<int64_t, std::string> &weight_offset_to_varname,
                                 std::unordered_map<std::string, uint32_t> &func_handle_indices) override;
  Status GenDistributionImplCode(Om2CodePrinter &code_printer) override;
};
}  // namespace ge
#endif  // AIR_CXX_BASE_COMMON_OM2_CODEGEN_TASK_CODE_GENERATOR_RTS_END_GRAPH_TASK_CODE_GENERATOR_H_