/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "label_switch_by_index_task_code_generator.h"
#include "common/om2/codegen/code_generator_factory.h"
#include "common/om2/codegen/om2_codegen_utils.h"
#include "graph/utils/attr_utils.h"
#include "graph/debug/ge_attr_define.h"
#include "common/om2/codegen/om2_model_utils.h"

namespace ge {

Status LabelSwitchByIndexTaskCodeGenerator::GenTaskInitCode(TaskInitContext &context) {
  // labelList
  const domi::LabelSwitchByIndexDef &label_switch = context.task_def.label_switch_by_index();
  uint32_t branch_max = label_switch.label_max();

  std::vector<uint32_t> label_idx_list;
  if (!AttrUtils::GetListInt(context.op_desc, ATTR_NAME_LABEL_SWITCH_LIST, label_idx_list)) {
    REPORT_INNER_ERR_MSG("E19999", "Get Attr:%s in op:%s(%s) fail, attribute value not set",
                         ATTR_NAME_LABEL_SWITCH_LIST.c_str(), context.op_desc->GetName().c_str(), context.op_desc->GetType().c_str());
    GELOGE(INTERNAL_ERROR, "[Get][Attr] %s in op:%s(%s) failed, attribute value not set",
           ATTR_NAME_LABEL_SWITCH_LIST.c_str(), context.op_desc->GetName().c_str(), context.op_desc->GetType().c_str());
    return INTERNAL_ERROR;
  }
  const auto validate_label_id = [&context](const std::vector<uint32_t> &ids) -> bool {
    return std::all_of(ids.cbegin(), ids.cend(),
                       [&context](const uint32_t id) -> bool { return id < context.runtime_param.label_num; });
  };
  if (label_idx_list.empty() || (label_idx_list.size() != branch_max) || (!validate_label_id(label_idx_list))) {
    REPORT_INNER_ERR_MSG("E19999", "label_idx_list in op:%s(%s) is empty, or size:%zu != branch_max:%u, check invalid",
                         context.op_desc->GetName().c_str(), context.op_desc->GetType().c_str(), label_idx_list.size(),
                         branch_max);
    GELOGE(INTERNAL_ERROR, "[Check][Param] %s(%s) label index size:%zu, task branch max:%u.",
           context.op_desc->GetName().c_str(), context.op_desc->GetType().c_str(), label_idx_list.size(), branch_max);
    return INTERNAL_ERROR;
  }
  
  int64_t op_index = ParseOpIndex(context.task_def);
  std::stringstream code_stream;
  code_stream << "  OM2_CHK_STATUS(CreateLabelListForLabelSwitch(" + std::to_string(op_index) + ", {";
  uint32_t label_id;
  for (size_t idx = 0U; idx < label_idx_list.size() - 1; ++idx) {
    label_id = label_idx_list[idx];
    code_stream << std::to_string(label_id) <<", ";
  }
  label_id = label_idx_list[label_idx_list.size() - 1];
  code_stream << std::to_string(label_id) << "}));";
  context.nodes.push_back(RAW_CODE_STMT(context.ast_ctx, code_stream.str()));
  return SUCCESS;
}


Status LabelSwitchByIndexTaskCodeGenerator::GenTaskDistributionCode(TaskDistributionContext &context) {
  std::vector<AddrGenInfo> input_addr_nodes;
  GE_ASSERT_SUCCESS(Om2ModelUtils::GenInputAddrCode(context, input_addr_nodes));

  const domi::LabelSwitchByIndexDef &label_switch = context.task_def.label_switch_by_index();
  uint32_t branch_max = label_switch.label_max();
  int64_t op_index = label_switch.op_index();
  uint32_t stream_id = context.task_def.stream_id();
  GE_ASSERT_TRUE(stream_id < context.runtime_param.stream_num,
                 "[OM2][Check][Param] stream list size:%u, cur:%u!", context.runtime_param.stream_num, stream_id);

  // 渲染
  context.nodes.push_back(RAW_CODE_STMT(context.ast_ctx,
    "  // ============================= " + Om2CodegenUtils::GetOpName(context.op_desc)
    + " ==============================="));
  for (auto input_addr_node : input_addr_nodes) {
    context.nodes.insert(context.nodes.cend(), input_addr_node.nodes.cbegin(), input_addr_node.nodes.cend());
  }
  context.nodes.push_back(RAW_CODE_STMT(context.ast_ctx,
    "  OM2_CHK_STATUS(KernelLabelSwitchByIndexDistribute(" + input_addr_nodes[0].var_name +", "
    + std::to_string(branch_max) + ", label_switch_label_list_[" + std::to_string(op_index) + "], stream_list_["
    + std::to_string(stream_id) + "]));"));
  return SUCCESS;
}

Status LabelSwitchByIndexTaskCodeGenerator::GenDistributionImplCode(TaskDistributionImplContext &context) {
  std::stringstream code_stream;
  code_stream << R"(aclError KernelLabelSwitchByIndexDistribute(void *ptr, uint32_t maxValue, aclrtLabelList labelList, aclrtStream stream) {
  OM2_CHK_STATUS(aclrtSwitchLabelByIndex(ptr, maxValue, labelList, stream));
  return ACL_SUCCESS;
}
)";
  context.nodes.push_back(RAW_CODE_STMT(context.ast_ctx, code_stream.str()));
  return SUCCESS;
}

int64_t LabelSwitchByIndexTaskCodeGenerator::ParseOpIndex(const domi::TaskDef &task_def) {
  const domi::LabelSwitchByIndexDef &label_switch = task_def.label_switch_by_index();
  return static_cast<int64_t>(label_switch.op_index());
}

REGISTER_TASK_CODE_GENERATOR(MODEL_TASK_STREAM_LABEL_SWITCH_BY_INDEX, LabelSwitchByIndexTaskCodeGenerator);
}  // namespace ge
