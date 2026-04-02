/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "label_set_task_code_generator.h"
#include "common/om2/codegen/code_generator_factory.h"
#include "common/om2/codegen/om2_codegen_utils.h"
#include "graph/utils/attr_utils.h"
#include "graph/debug/ge_attr_define.h"

namespace ge {
Status LabelSetTaskCodeGenerator::GenTaskDistributionCode(TaskDistributionContext &context) {
  uint32_t stream_id = context.task_def.stream_id();
  GE_ASSERT_TRUE(stream_id < context.runtime_param.stream_num,
                 "[OM2][Check][Param] stream list size:%u, cur:%u!", context.runtime_param.stream_num, stream_id);

  uint32_t label_index = 0U;
  if (!AttrUtils::GetInt(context.op_desc, ATTR_NAME_LABEL_SWITCH_INDEX, label_index)) {
    REPORT_INNER_ERR_MSG("E19999", "Get Attr:%s in op:%s(%s) fail",
                       ATTR_NAME_LABEL_SWITCH_INDEX.c_str(),
                       context.op_desc->GetName().c_str(), context.op_desc->GetType().c_str());
    GELOGE(FAILED, "[Get][Attr] LabelSetTaskInfo:%s attr [%s] does not exist.",
           context.op_desc->GetName().c_str(), ATTR_NAME_LABEL_SWITCH_INDEX.c_str());
    return FAILED;
  }
  if (label_index >= context.runtime_param.label_num) {
    REPORT_INNER_ERR_MSG("E19999", "lable_index:%u >= label size:%u in model, op:%s(%s), "
                       "check invalid", label_index, context.runtime_param.label_num,
                       context.op_desc->GetName().c_str(), context.op_desc->GetType().c_str());
    GELOGE(FAILED, "[Check][Param] LabelSetTaskInfo: Invalid label id:%u, label size:%u, op:%s(%s)",
           label_index, context.runtime_param.label_num, context.op_desc->GetName().c_str(),
           context.op_desc->GetType().c_str());
    return FAILED;
  }
  
  // 渲染
  context.nodes.push_back(RAW_CODE_STMT(context.ast_ctx,
    "  // ============================= " + Om2CodegenUtils::GetOpName(context.op_desc)
    + " ==============================="));
  context.nodes.push_back(RAW_CODE_STMT(context.ast_ctx, "  OM2_CHK_STATUS(KernelLabelSetDistribute(label_list_[" +
    std::to_string(label_index) + "], stream_list_[" + std::to_string(stream_id) + "]));"));
  return SUCCESS;
}

Status LabelSetTaskCodeGenerator::GenDistributionImplCode(TaskDistributionImplContext &context) {
  std::stringstream code_stream;
  code_stream << R"(aclError KernelLabelSetDistribute(aclrtLabel label, aclrtStream stream) {
  OM2_CHK_STATUS(aclrtSetLabel(label, stream));
  return ACL_SUCCESS;
}
)";
  context.nodes.push_back(RAW_CODE_STMT(context.ast_ctx, code_stream.str()));
  return SUCCESS;
}

int64_t LabelSetTaskCodeGenerator::ParseOpIndex(const domi::TaskDef &task_def) {
  return static_cast<int64_t>(task_def.label_set().op_index());
}

REGISTER_TASK_CODE_GENERATOR(MODEL_TASK_LABEL_SET, LabelSetTaskCodeGenerator);
}  // namespace ge
