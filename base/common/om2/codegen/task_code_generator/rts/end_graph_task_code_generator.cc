/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
* This file is a part of the CANN Open Software.
* Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
* Please refer to the License for details. You may not use this file except in compliance with the License.
* THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
* INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
* See LICENSE in the root of the software repository for the full text of the License.
* ===================================================================================================================*/

#include "end_graph_task_code_generator.h"
#include "common/om2/codegen/code_generator_factory.h"

namespace ge {
Status EndGraphTaskCodeGenerator::GenTaskDistributionCode(
   Om2CodePrinter &code_printer, const OpDescPtr &op_desc, const domi::TaskDef &task_def,
   std::unordered_map<int64_t, std::string> &data_offset_to_varname,
   std::unordered_map<int64_t, std::string> &weight_offset_to_varname,
   std::unordered_map<std::string, uint32_t> &func_handle_indices) {
 (void)op_desc;
 (void)task_def;
 (void)data_offset_to_varname;
 (void)weight_offset_to_varname;
 (void)func_handle_indices;
 code_printer.AddTaskCodeLine(TaskCodeSectionIndex::kTaskDistribution, "  // EndGraph");
 code_printer.AddTaskCodeLine(TaskCodeSectionIndex::kTaskDistribution,
                              "  OM2_CHK_STATUS(EndGraphTaskDistribute(model_handle_, stream_list_[" +
                                  std::to_string(task_def.stream_id()) + "]));");
 return SUCCESS;
}

Status EndGraphTaskCodeGenerator::GenDistributionImplCode(Om2CodePrinter &code_printer) {
 code_printer.AddTaskCodeLine(TaskCodeSectionIndex::kDistributionImpl, R"(
aclError EndGraphTaskDistribute(aclmdlRI mdl, aclrtStream stream) {
 OM2_CHK_STATUS(aclmdlRIEndTask(mdl, stream));
 return ACL_SUCCESS;
})");
 return SUCCESS;
}
REGISTER_TASK_CODE_GENERATOR(MODEL_TASK_END_GRAPH, EndGraphTaskCodeGenerator);
}  // namespace ge