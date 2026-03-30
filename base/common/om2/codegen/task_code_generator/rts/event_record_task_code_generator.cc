/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "event_record_task_code_generator.h"
#include "common/om2/codegen/code_generator_factory.h"
#include "common/ge_common/debug/ge_log.h"
#include "common/om2/codegen/om2_codegen_utils.h"

namespace ge {

Status EventRecordTaskCodeGenerator::GenTaskDistributionCode(TaskDistributionContext &context)
{
  // stream
  const uint32_t stream_id = context.task_def.stream_id();
  if (stream_id >= context.runtime_param.stream_num) {
    REPORT_INNER_ERR_MSG("E19999", "Task stream_id:%u > model stream size:%u, check invalid",
                         stream_id, context.runtime_param.stream_num);
    GELOGE(INTERNAL_ERROR, "[Check][Param] stream list size:%u, cur:%u!", context.runtime_param.stream_num,
                           stream_id);
  }

  // event
  const size_t event_id = context.task_def.event_id();
  if (event_id >= context.runtime_param.event_num) {
    REPORT_INNER_ERR_MSG("E19999", "Task event_id:%lu > model event size:%u, check invalid",
                         event_id, context.runtime_param.event_num);
    GELOGE(INTERNAL_ERROR, "[Check][Param] event list size:%u, cur:%lu!", context.runtime_param.event_num,
                           event_id);
    return INTERNAL_ERROR;
  }
  GELOGI("Event Record Task Codegen: op[%s], event id[%u] , stream id[%u].", context.op_desc->GetName().c_str(),
         event_id, stream_id);
  
   uint32_t op_index = 0;
  if (context.task_def.has_event_ex()) {
    op_index = context.task_def.event_ex().op_index();
  }
  GELOGI("op_index[%u]", op_index);
  std::string op_head = "op" + std::to_string(op_index) + "_";
  std::string op_name = op_head + "name";
  std::string op_event = op_head + "event";
  std::string op_stream = op_head + "stream";
  std::stringstream code_stream;
  code_stream << "  const char *" + op_name + " = \"" + context.op_desc->GetName() + "\";\n";
  context.nodes.push_back(RAW_CODE_STMT(context.ast_ctx,
    "  // ============================= " + Om2CodegenUtils::GetOpName(context.op_desc)
    + " ==============================="));
  context.nodes.push_back(RAW_CODE_STMT(context.ast_ctx, code_stream.str()));
  context.nodes.push_back(RAW_CODE_STMT(context.ast_ctx, "  OM2_CHK_STATUS(KernelEventRecordDistribute(" + op_name
                                                         + ", notify_list_[" + std::to_string(event_id)
                                                         + "], stream_list_[" + std::to_string(stream_id) +"]));"));
  return SUCCESS;
}

Status EventRecordTaskCodeGenerator::GenDistributionImplCode(TaskDistributionImplContext &context) {
  std::stringstream code_stream;
  code_stream << R"(aclError KernelEventRecordDistribute(const char_t *const op_name, aclrtEvent event, aclrtStream stream) {
  (void)rtSetTaskTag(op_name);
  OM2_CHK_STATUS(aclrtRecordEvent(event, stream));
  return ACL_SUCCESS;
}
)";
  context.nodes.push_back(RAW_CODE_STMT(context.ast_ctx, code_stream.str()));
  return SUCCESS;
}

REGISTER_TASK_CODE_GENERATOR(MODEL_TASK_FUSION_START, EventRecordTaskCodeGenerator);
} // namespace ge