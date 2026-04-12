/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "stream_switch_task_code_handler.h"

#include "common/om2/codegen/handler/task_code_handler_factory.h"

namespace ge {
Status StreamSwitchTaskCodeHandler::RenderDistribution(std::vector<BodyItem> &items) {
  (void)items;
  return SUCCESS;
}

Status StreamSwitchTaskCodeHandler::RenderDistHelper(std::vector<DeclNode *> &items) {
  auto op_name = ast_.Var("const char_t *const", "op_name");
  auto input_ptr = ast_.Var("void *", "input_ptr");
  auto cond = ast_.Var("rtCondition_t", "cond");
  auto value_ptr = ast_.Var("void *", "value_ptr");
  auto true_stream = ast_.Var("aclrtStream", "true_stream");
  auto stream = ast_.Var("aclrtStream", "stream");
  auto data_type = ast_.Var("rtSwitchDataType_t", "data_type");
  items.push_back(ast_.DefineFunction("KernelStreamSwitchDistribute",
      {op_name, input_ptr, cond, value_ptr, true_stream, stream, data_type}, "aclError", {
          ChkRt(RtSetTaskTag(op_name)),
          ChkRt(RtStreamSwitchEx(input_ptr, cond, value_ptr, true_stream, stream, data_type)),
          ast_.Return("ACL_SUCCESS"),
      }));
  return SUCCESS;
}

int64_t StreamSwitchTaskCodeHandler::ParseOpIndex(const domi::TaskDef &task_def) {
  const auto &stream_switch_def = task_def.stream_switch();
  return static_cast<int64_t>(stream_switch_def.op_index());
}

REGISTER_TASK_CODE_HANDLER(MODEL_TASK_STREAM_SWITCH, StreamSwitchTaskCodeHandler);
}  // namespace ge
