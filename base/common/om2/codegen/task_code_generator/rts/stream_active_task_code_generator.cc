/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "stream_active_task_code_generator.h"
#include "common/om2/codegen/code_generator_factory.h"
#include "common/ge_common/debug/ge_log.h"
#include "common/om2/codegen/om2_codegen_utils.h"
#include "graph/utils/attr_utils.h"
#include "graph/debug/ge_attr_define.h"

namespace ge {

Status StreamActiveTaskCodeGenerator::GenTaskDistributionCode(TaskDistributionContext &context) {
  // active stream
  uint32_t internal_index = 0;
  const uint32_t op_index =  context.task_def.stream_active().op_index();
  auto it = context.op_index_to_count_map.find(op_index);
  if (it == context.op_index_to_count_map.end()) {
    internal_index = 0;
    context.op_index_to_count_map[op_index] = 1;
  } else {
    internal_index = it->second;
    ++(context.op_index_to_count_map[op_index]);
  }
  std::vector<uint32_t> active_stream_index_list;
  if (!AttrUtils::GetListInt(context.op_desc, ATTR_NAME_ACTIVE_STREAM_LIST, active_stream_index_list)) {
    REPORT_INNER_ERR_MSG("E19999", "Get Attr:%s in op:%s(%s) fail", ATTR_NAME_ACTIVE_STREAM_LIST.c_str(),
                       context.op_desc->GetName().c_str(), context.op_desc->GetType().c_str());
    GELOGE(INTERNAL_ERROR, "[Get][Attr] %s in op:%s(%s) fail", ATTR_NAME_ACTIVE_STREAM_LIST.c_str(),
           context.op_desc->GetName().c_str(), context.op_desc->GetType().c_str());
    return INTERNAL_ERROR;
  }
  GE_ASSERT_TRUE(internal_index < active_stream_index_list.size(),
                 "[OM2][Check][Param] stream id index invalid. index:%u, list size:%zu, op:%s", internal_index,
                 active_stream_index_list.size(), context.op_desc->GetName().c_str());
  if (active_stream_index_list[internal_index] >= context.runtime_param.stream_num) {
    REPORT_INNER_ERR_MSG("E19999", "active_stream_index:%u in op:%s(%s) >= stream size:%u in model, check invalid",
                       active_stream_index_list[internal_index], context.op_desc->GetName().c_str(),
                       context.op_desc->GetType().c_str(), context.runtime_param.stream_num);
    GELOGE(INTERNAL_ERROR, "[Check][Param] active_stream_index:%u in op:%s(%s) >= stream size:%u in model",
           active_stream_index_list[internal_index], context.op_desc->GetName().c_str(),
           context.op_desc->GetType().c_str(), context.runtime_param.stream_num);
    return INTERNAL_ERROR;
  }
  // stream
  uint32_t stream_id = context.task_def.stream_id();
  GE_ASSERT_TRUE(stream_id < context.runtime_param.stream_num,
                 "[OM2][Check][Param] stream list size:%u, cur:%u!", context.runtime_param.stream_num, stream_id);

  GELOGI("Stream Active Task Codegen: op[%s], internal index[%u], active stream id[%u], stream id[%u].",
         context.op_desc->GetName().c_str(), internal_index, active_stream_index_list[internal_index], stream_id);

  // 渲染
  std::string op_head = "op" + std::to_string(op_index) + "_";
  std::string op_name = op_head + "name";
  context.nodes.push_back(RAW_CODE_STMT(context.ast_ctx,
    "  // ============================= " + Om2CodegenUtils::GetOpName(context.op_desc)
    + " ==============================="));
  context.nodes.push_back(RAW_CODE_STMT(context.ast_ctx, "  const char *" + op_name + " = \""
    + context.op_desc->GetName() + "\";"));
  context.nodes.push_back(RAW_CODE_STMT(context.ast_ctx, "  OM2_CHK_STATUS(KernelStreamActiveDistribute(" + op_name
    + ", stream_list_[" + std::to_string(active_stream_index_list[internal_index]) + "], stream_list_["
    + std::to_string(stream_id) + "]));"));
  return SUCCESS;
}

Status StreamActiveTaskCodeGenerator::GenDistributionImplCode(TaskDistributionImplContext &context) {
  std::stringstream code_stream;
  code_stream << R"(aclError KernelStreamActiveDistribute(const char_t *const op_name, aclrtStream active_stream, aclrtStream stream) {
  (void)rtSetTaskTag(op_name);
  (void)rtStreamActive(active_stream, stream);
  return ACL_SUCCESS;
}
)";
  context.nodes.push_back(RAW_CODE_STMT(context.ast_ctx, code_stream.str()));
  return SUCCESS;
}

int64_t StreamActiveTaskCodeGenerator::ParseOpIndex(const domi::TaskDef &task_def) {
  return static_cast<int64_t>(task_def.stream_active().op_index());
}

REGISTER_TASK_CODE_GENERATOR(MODEL_TASK_FUSION_START, StreamActiveTaskCodeGenerator);
} // namespace ge