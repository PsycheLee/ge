/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "notify_wait_task_code_generator.h"
#include "common/om2/codegen/code_generator_factory.h"
#include "common/ge_common/debug/ge_log.h"
#include "common/om2/codegen/om2_codegen_utils.h"

namespace ge {

Status NotifyWaitTaskCodeGenerator::GenTaskDistributionCode(TaskDistributionContext &context)
{
  // notify
  const uint32_t notify_id = context.task_def.notify_id();
  if (notify_id == UINT32_MAX) {
    REPORT_INNER_ERR_MSG("E19999", "Task notify_id:%u(private_def) unsupported", notify_id);
    GELOGE(INTERNAL_ERROR, "[Check][Param] Task notify_id:%u(private_def) unsupported!", notify_id);
    return INTERNAL_ERROR;
  }
  if (notify_id >= context.runtime_param.notify_num) {
    REPORT_INNER_ERR_MSG("E19999", "Task notify_id:%u > model notify size:%u, check invalid",
                         notify_id, context.runtime_param.notify_num);
    GELOGE(INTERNAL_ERROR, "[Check][Param] notify list size:%u, cur:%u!", context.runtime_param.notify_num,
                           notify_id);
    return INTERNAL_ERROR;
  }
  // stream
  const uint32_t stream_id = context.task_def.stream_id();
  if (stream_id >= context.runtime_param.stream_num) {
    REPORT_INNER_ERR_MSG("E19999", "Task stream_id:%u > model stream size:%u, check invalid",
                         stream_id, context.runtime_param.stream_num);
    GELOGE(INTERNAL_ERROR, "[Check][Param] stream list size:%u, cur:%u!", context.runtime_param.stream_num,
                           stream_id);
  }
  GELOGI("Notify Wait Task Codegen: op[%s], notify id[%u] , stream id[%u].", context.op_desc->GetName().c_str(),
         notify_id, stream_id);

  // 渲染
  std::string op_head = "op" + std::to_string(ParseOpIndex(context.task_def)) + "_";
  std::string op_name = op_head + "name";
  std::string op_notify = op_head + "notify";
  std::string op_stream = op_head + "stream";
  std::stringstream code_stream;
  code_stream << "  const char *" + op_name + " = \"" + context.op_desc->GetName() + "\";\n";
  code_stream << "  aclrtNotify " + op_notify + " = notify_list_[" + std::to_string(notify_id) + "];\n";
  code_stream << "  aclrtStream " + op_stream + " = stream_list_[" + std::to_string(stream_id) + "];\n";
  context.nodes.push_back(RAW_CODE_STMT(context.ast_ctx,
    "  // ============================= " + Om2CodegenUtils::GetOpName(context.op_desc)
    + " ==============================="));
  context.nodes.push_back(RAW_CODE_STMT(context.ast_ctx, code_stream.str()));
  context.nodes.push_back(RAW_CODE_STMT(context.ast_ctx, "  OM2_CHK_STATUS(KernelNotifyWaitDistribute("
    + op_name + ", "
    + op_notify+ ", "
    + op_stream +"));"));
  return SUCCESS;
}

Status NotifyWaitTaskCodeGenerator::GenDistributionImplCode(TaskDistributionImplContext &context)
{
  std::stringstream code_stream;
  code_stream << R"(aclError KernelNotifyWaitDistribute(const char_t *const op_name, aclrtNotify notify, aclrtStream stream) {
  (void)rtSetTaskTag(op_name);
  OM2_CHK_STATUS(aclrtWaitAndResetNotify(notify, stream, UINT32_MAX));
  return ACL_SUCCESS;
}
)";
  context.nodes.push_back(RAW_CODE_STMT(context.ast_ctx, code_stream.str()));
  return SUCCESS;
}

int64_t NotifyWaitTaskCodeGenerator::ParseOpIndex(const domi::TaskDef &task_def)
{
  return static_cast<int64_t>(task_def.id());
}

REGISTER_TASK_CODE_GENERATOR(MODEL_TASK_FUSION_START, NotifyWaitTaskCodeGenerator);
} // namespace ge