/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "memcpy_async_task_code_generator.h"
#include "common/om2/codegen/code_generator_factory.h"
#include "common/om2/codegen/om2_codegen_utils.h"
#include "common/om2/codegen/om2_model_utils.h"

namespace ge {
Status MemcpyAsyncTaskCodeGenerator::GenTaskDistributionCode(TaskDistributionContext &context) {
  const domi::MemcpyAsyncDef &memcpy_async = context.task_def.memcpy_async();
  const uint32_t op_index =  memcpy_async.op_index();
  uint32_t internal_index;
  bool isFirstDistribute = false;
  auto it = context.op_index_to_count_map.find(op_index);
  if (it == context.op_index_to_count_map.end()) {
    isFirstDistribute =true;
    internal_index = 0;
    context.op_index_to_count_map[op_index] = 1;
  } else {
    internal_index = it->second;
    ++(context.op_index_to_count_map[op_index]);
  }

  AddrGenInfo input_addr_node;
  AddrGenInfo output_addr_node;
  uint64_t logical_src_mem_type;
  uint64_t logical_dst_mem_type;
  GE_ASSERT_SUCCESS(Om2ModelUtils::GetRtAddress(context, static_cast<uintptr_t>(memcpy_async.src()),
                                                  logical_src_mem_type, input_addr_node, true, internal_index));
  GE_ASSERT_SUCCESS(Om2ModelUtils::GetRtAddress(context, static_cast<uintptr_t>(memcpy_async.dst()),
                                                  logical_dst_mem_type, output_addr_node, false, internal_index));
  uint64_t dst_max = memcpy_async.dst_max();
  uint64_t count = memcpy_async.count();
  uint32_t kind = memcpy_async.kind();
  const uint32_t stream_id = context.task_def.stream_id();
  if (stream_id >= context.runtime_param.stream_num) {
    REPORT_INNER_ERR_MSG("E19999", "Task stream_id:%u > model stream size:%u, check invalid",
                         stream_id, context.runtime_param.stream_num);
    GELOGE(INTERNAL_ERROR, "[Check][Param] stream list size:%u, cur:%u!", context.runtime_param.stream_num,
                           stream_id);
  }
  GELOGI("Memcpy Async Task Codegen: op[%s], dst max[%lu], count[%lu], kind[%u], stream id[%u].",
         context.op_desc->GetName().c_str(), dst_max, count, kind, stream_id);
  GELOGI("op_index %ld, op_id %ld", memcpy_async.op_index(), context.op_desc->GetId());
  // 渲染
  std::string op_head = "op" + std::to_string(ParseOpIndex(context.task_def)) + "_";
  std::string op_name = op_head + "name";
  context.nodes.push_back(RAW_CODE_STMT(context.ast_ctx,
    "  // ============================= " + Om2CodegenUtils::GetOpName(context.op_desc)
    + " ==============================="));
  context.nodes.insert(context.nodes.cend(), input_addr_node.nodes.cbegin(), input_addr_node.nodes.cend());
  context.nodes.insert(context.nodes.cend(), output_addr_node.nodes.cbegin(), output_addr_node.nodes.cend());
  if (isFirstDistribute) {
    context.nodes.push_back(RAW_CODE_STMT(context.ast_ctx, "  const char *" + op_name + " = \""
                                                         + context.op_desc->GetName() + "\";"));
  }
  context.nodes.push_back(RAW_CODE_STMT(context.ast_ctx, "  OM2_CHK_STATUS(KernelMemcpyAsyncDistribute(" + op_name
                                                         + ", " + output_addr_node.var_name + ", "
                                                         + std::to_string(dst_max) + ", " + input_addr_node.var_name
                                                         + ", " + std::to_string(count)
                                                         + ", static_cast<rtMemcpyKind_t>(" + std::to_string(kind)
                                                         + "), stream_list_[" + std::to_string(stream_id) + "], 0));"));
  return SUCCESS;
}

Status MemcpyAsyncTaskCodeGenerator::GenDistributionImplCode(TaskDistributionImplContext &context) {
  std::stringstream code_stream;
  code_stream << R"(
constexpr size_t memcpy_async_size = 7U;
aclError KernelMemcpyAsyncDistribute(const char_t *const op_name, void *dst, uint64_t destMax, void *src,
    uint64_t count, const rtMemcpyKind_t kind, aclrtStream &stream, const uint32_t qosCfg) {
  (void)rtSetTaskTag(op_name);
  std::array<uintptr_t, memcpy_async_size> inputs = {reinterpret_cast<uintptr_t>(dst),
                                                     static_cast<uintptr_t>(destMax),
                                                     reinterpret_cast<uintptr_t>(src),
                                                     static_cast<uintptr_t>(count),
                                                     static_cast<uintptr_t>(kind),
                                                     reinterpret_cast<uintptr_t>(stream),
                                                     static_cast<uintptr_t>(qosCfg)};
  (void)rtGeneralCtrl(&(inputs[0U]), static_cast<uint32_t>(memcpy_async_size), 0);
  return ACL_SUCCESS;
}
)";
  context.nodes.push_back(RAW_CODE_STMT(context.ast_ctx, code_stream.str()));
  return SUCCESS;
}

int64_t MemcpyAsyncTaskCodeGenerator::ParseOpIndex(const domi::TaskDef &task_def) {
  const domi::MemcpyAsyncDef &memcpy_async = task_def.memcpy_async();
  return static_cast<int64_t>(memcpy_async.op_index());
}

REGISTER_TASK_CODE_GENERATOR(MODEL_TASK_MEMCPY_ASYNC, MemcpyAsyncTaskCodeGenerator);
}  // namespace ge
