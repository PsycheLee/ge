/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "event_wait_task_code_generator.h"
#include "common/om2/codegen/code_generator_factory.h"
#include "common/ge_common/debug/ge_log.h"
#include "common/om2/codegen/om2_codegen_utils.h"

namespace ge {

Status EventWaitTaskCodeGenerator::GenTaskDistributionCode(TaskDistributionContext &context)
{
  GE_ASSERT_TRUE(context.op_desc != nullptr, "[OM2][Check] op_desc is nullptr!");
  
  // stream
  const uint32_t stream_id = context.task_def.stream_id();
  GE_ASSERT_TRUE(stream_id < context.runtime_param.stream_num,
                 "[OM2][Check][Param] stream list size:%u, cur:%u!", context.runtime_param.stream_num, stream_id);

  // event
  const size_t event_id = context.task_def.event_id();
  GE_ASSERT_TRUE(event_id < context.runtime_param.event_num,
                 "[OM2][Check][Param] event list size:%u, cur:%u!", context.runtime_param.event_num, event_id);

  GELOGI("Event Wait Task Codegen: op[%s], event id[%u] , stream id[%u].", context.op_desc->GetName().c_str(),
         event_id, stream_id);

  context.nodes.push_back(RAW_CODE_STMT(context.ast_ctx,
    "  // ============================= " + Om2CodegenUtils::GetOpName(context.op_desc)
    + " ==============================="));
  context.nodes.push_back(RAW_CODE_STMT(context.ast_ctx,
    "  OM2_CHK_STATUS(KernelEventWaitDistribute(\"" + context.op_desc->GetName() + "\", notify_list_["
    + std::to_string(event_id) + "], stream_list_[" + std::to_string(stream_id) + "]));"));
  return SUCCESS;
}

Status EventWaitTaskCodeGenerator::GenDistributionImplCode(TaskDistributionImplContext &context)
{
  std::stringstream code_stream;
  code_stream << R"(aclError KernelEventWaitDistribute(const char_t *const op_name, aclrtEvent event, aclrtStream stream) {
  OM2_CHK_RT(rtSetTaskTag(op_name));
  OM2_CHK_RT(aclrtStreamWaitEvent(stream, event));
  OM2_CHK_RT(rtSetTaskTag(op_name));
  OM2_CHK_STATUS(aclrtResetEvent(event, stream));
  return ACL_SUCCESS;
}
)";
  context.nodes.push_back(RAW_CODE_STMT(context.ast_ctx, code_stream.str()));
  return SUCCESS;
}

int64_t EventWaitTaskCodeGenerator::ParseOpIndex(const domi::TaskDef &task_def)
{
  uint32_t op_index = -1;
  if (context.task_def.has_event_ex()) {
    op_index = context.task_def.event_ex().op_index();
  }
  GELOGI("op_index[%u]", op_index);
  return op_index
}

REGISTER_TASK_CODE_GENERATOR(MODEL_TASK_EVENT_WAIT, EventWaitTaskCodeGenerator);
} // namespace ge