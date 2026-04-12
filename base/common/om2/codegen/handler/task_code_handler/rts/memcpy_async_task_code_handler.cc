/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "memcpy_async_task_code_handler.h"

#include "common/om2/codegen/handler/task_code_handler_factory.h"

namespace ge {
Status MemcpyAsyncTaskCodeHandler::RenderDistribution(std::vector<BodyItem> &items) {
  (void)items;
  return SUCCESS;
}

Status MemcpyAsyncTaskCodeHandler::RenderDistHelper(std::vector<DeclNode *> &items) {
  auto op_name = ast_.Var("const char_t *const", "op_name");
  auto dst = ast_.Var("void *", "dst");
  auto dest_max = ast_.Var("uint64_t", "destMax");
  auto src = ast_.Var("void *", "src");
  auto count = ast_.Var("uint64_t", "count");
  auto kind = ast_.Var("const rtMemcpyKind_t", "kind");
  auto stream = ast_.Var("aclrtStream &", "stream");
  auto qos_cfg = ast_.Var("const uint32_t", "qosCfg");
  auto inputs = ast_.Var("std::array<uintptr_t, 7U>", "inputs");
  items.push_back(ast_.DefineFunction("KernelMemcpyAsyncDistribute",
      {op_name, dst, dest_max, src, count, kind, stream, qos_cfg}, "aclError", {
          ChkRt(RtSetTaskTag(op_name)),
          ast_.VarDecl(inputs, ast_.InitList({
              ast_.ReinterpretCast("uintptr_t", dst),
              ast_.StaticCast("uintptr_t", dest_max),
              ast_.ReinterpretCast("uintptr_t", src),
              ast_.StaticCast("uintptr_t", count),
              ast_.StaticCast("uintptr_t", kind),
              ast_.ReinterpretCast("uintptr_t", stream),
              ast_.StaticCast("uintptr_t", qos_cfg),
          })),
          ChkRt(RtGeneralCtrl(inputs[0].Addr(), ast_.StaticCast("uint32_t", 7), 0)),
          ast_.Return("ACL_SUCCESS"),
      }));
  return SUCCESS;
}

int64_t MemcpyAsyncTaskCodeHandler::ParseOpIndex(const domi::TaskDef &task_def) {
  const domi::MemcpyAsyncDef &memcpy_async = task_def.memcpy_async();
  return static_cast<int64_t>(memcpy_async.op_index());
}

REGISTER_TASK_CODE_HANDLER(MODEL_TASK_MEMCPY_ASYNC, MemcpyAsyncTaskCodeHandler);
}  // namespace ge
