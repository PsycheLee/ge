/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "end_graph_task_code_generator.h"
#include "common/om2/codegen/task_code_generator/task_code_generator_factory.h"

namespace ge {
Status EndGraphTaskCodeGenerator::GenTaskDistributionCode(Om2CodePrinter &code_printer, const OpDescPtr &op_desc,
                                                          std::unordered_map<int64_t, std::string> &offset_to_varname) {
  (void)op_desc;
  (void)offset_to_varname;
  code_printer.AddTaskCodeLine(TaskCodeSectionIndex::kTaskDistribution,
                               "    APP_CHK_STATUS(end_graph_task_info_distribute(model_handle_, sink_stream_));");
  return SUCCESS;
}

Status EndGraphTaskCodeGenerator::GenDistributionImplCode(Om2CodePrinter &code_printer) {
  code_printer.AddTaskCodeLine(TaskCodeSectionIndex::kDistributionImpl, R"(
utor::Status end_graph_task_info_distribute(rtModel_t mdl, aclrtStream stream) {
  APP_CHK_STATUS(aclmdlRIEndTask(mdl, stream));
  return utor::SUCCESS;
})");
  return SUCCESS;
}
REGISTER_TASK_CODE_GENERATOR(MODEL_TASK_END_GRAPH, EndGraphTaskCodeGenerator);
}  // namespace ge