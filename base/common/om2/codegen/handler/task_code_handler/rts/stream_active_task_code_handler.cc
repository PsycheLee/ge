/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "stream_active_task_code_handler.h"

#include "common/om2/codegen/handler/task_code_handler_factory.h"

namespace ge {
Status StreamActiveTaskCodeHandler::Contribute(const TaskSemanticContributeContext &context) {
  FillTaskSemanticHeader(context, header_);
  GE_ASSERT_NOTNULL(context.runtime);
  active_stream_id_ = context.task_def.stream_active().active_stream_id();
  GE_ASSERT_TRUE(header_.stream_id < context.runtime->stream_num,
                 "[OM2][Check][Param] stream list size:%u, cur:%u!", context.runtime->stream_num, header_.stream_id);
  GE_ASSERT_TRUE(active_stream_id_ < context.runtime->stream_num,
                 "[OM2][Check][Param] stream list size:%u, cur:%u!", context.runtime->stream_num, active_stream_id_);
  return SUCCESS;
}

Status StreamActiveTaskCodeHandler::RenderDistribution(std::vector<BodyItem> &items) {
  items.push_back(ast_.Comment("============================= " + header_.op_name + " ==============================="));
  items.push_back(ChkStatus(ast_.Call("KernelStreamActiveDistribute", {
      ast_.Str(header_.op_name),
      stream_list_[static_cast<int>(active_stream_id_)],
      stream_list_[static_cast<int>(header_.stream_id)],
  })));
  return SUCCESS;
}

Status StreamActiveTaskCodeHandler::RenderDistHelper(std::vector<DeclNode *> &items) {
  auto op_name = ast_.Var("const char_t *const", "op_name");
  auto active_stream = ast_.Var("aclrtStream", "active_stream");
  auto stream = ast_.Var("aclrtStream", "stream");
  items.push_back(ast_.DefineFunction("KernelStreamActiveDistribute", {op_name, active_stream, stream}, "aclError", {
      ChkRt(RtSetTaskTag(op_name)),
      ChkStatus(AclrtStreamActive(active_stream, stream)),
      ast_.Return("ACL_SUCCESS"),
  }));
  return SUCCESS;
}

int64_t StreamActiveTaskCodeHandler::ParseOpIndex(const domi::TaskDef &task_def) {
  return static_cast<int64_t>(task_def.stream_active().op_index());
}

REGISTER_TASK_CODE_HANDLER(MODEL_TASK_STREAM_ACTIVE, StreamActiveTaskCodeHandler);
}  // namespace ge
