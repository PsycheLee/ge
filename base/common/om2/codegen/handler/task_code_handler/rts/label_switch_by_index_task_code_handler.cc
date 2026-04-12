/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "label_switch_by_index_task_code_handler.h"
#include "common/om2/codegen/handler/task_code_handler_factory.h"

namespace ge {
Status LabelSwitchByIndexTaskCodeHandler::Contribute(const TaskSemanticContributeContext &context) {
  FillTaskSemanticHeader(context, header_);
  // labelList
  const domi::LabelSwitchByIndexDef &label_switch = context.task_def.label_switch_by_index();
  branch_max = label_switch.label_max();
 	
  GE_ASSERT_TRUE(AttrUtils::GetListInt(context.op_desc, ATTR_NAME_LABEL_SWITCH_LIST, label_idx_list),
                "[Get][Attr] %s in op:%s(%s) fail, attribute value not set",
                ATTR_NAME_LABEL_SWITCH_LIST.c_str(), context.op_desc->GetName().c_str(), context.op_desc->GetType().c_str());
  
  const auto validate_label_id = [&context](const std::vector<uint32_t> &ids) -> bool {
    return std::all_of(ids.cbegin(), ids.cend(),
                      [&context](const uint32_t id) -> bool { return id < context.runtime_param.label_num; });
  };
  GE_ASSERT_TRUE(!label_idx_list.empty() && label_idx_list.size() == branch_max && validate_label_id(label_idx_list),
                "[Check][Param] %s(%s) label index size:%zu, task branch max:%u.",
                context.op_desc->GetName().c_str(), context.op_desc->GetType().c_str(), label_idx_list.size(), branch_max);
  
  GE_ASSERT_SUCCESS(Om2ModelUtils::ResolveInputAddrs(context, input_addr_nodes_));

  const domi::LabelSwitchByIndexDef &label_switch = context.task_def.label_switch_by_index();
  branch_max = label_switch.label_max();
  GE_ASSERT_TRUE(header_.stream_id < context.runtime.stream_num,
                 "[OM2][Check][Param] stream list size:%u, cur:%u!", context.runtime.stream_num, header_.stream_id);
  return SUCCESS;
}

Status LabelSwitchByIndexTaskCodeHandler::RenderInitResource(AstBuildContext &ast, std::vector<BodyItem> &items) {
  AstContext &ast_ctx = GetRawStmtContext(ast); 
  std::stringstream code_stream;
  code_stream << "  OM2_CHK_STATUS(CreateLabelListForLabelSwitch(" + std::to_string(op_index) + ", {";
  uint32_t label_id;
  for (size_t idx = 0U; idx < label_idx_list.size() - 1; ++idx) {
    label_id = label_idx_list[idx];
    code_stream << std::to_string(label_id) <<", ";
  }
  label_id = label_idx_list[label_idx_list.size() - 1];
  code_stream << std::to_string(label_id) << "}));";
  items.emplace_back(RAW_CODE_STMT(ast_ctx, code_stream.str()));
  return SUCCESS;
}

Status LabelSwitchByIndexTaskCodeHandler::RenderDistribution(AstBuildContext &ast, std::vector<BodyItem> &items) {
  AstContext &ast_ctx = GetRawStmtContext(ast);   
  // 渲染
  context.nodes.push_back(RAW_CODE_STMT(context.ast_ctx,
    "  // ============================= " + header_.op_name + " ==============================="));
  for (auto input_addr_node : input_addr_nodes_) {
    context.nodes.insert(context.nodes.cend(), input_addr_node.nodes.cbegin(), input_addr_node.nodes.cend());
  }
  context.nodes.push_back(RAW_CODE_STMT(context.ast_ctx,
    "  OM2_CHK_STATUS(KernelLabelSwitchByIndexDistribute(" + input_addr_nodes_[0].var_name +", "
    + std::to_string(branch_max) + ", label_switch_label_list_[" + std::to_string(op_index) + "], stream_list_["
    + std::to_string(stream_id) + "]));"));
  items.emplace_back(RAW_CODE_STMT(ast_ctx, code_stream.str()));
  return SUCCESS;
}

Status LabelSwitchByIndexTaskCodeHandler::RenderDistHelper(AstBuildContext &ast, std::vector<DeclNode *> &items) {
  AstContext &ast_ctx = GetRawStmtContext(ast); 
  std::stringstream code_stream;
    code_stream << R"(aclError KernelLabelSwitchByIndexDistribute(void *ptr, uint32_t maxValue, aclrtLabelList labelList, aclrtStream stream) {
    OM2_CHK_STATUS(aclrtSwitchLabelByIndex(ptr, maxValue, labelList, stream));
    return ACL_SUCCESS;
  }
  )";
 	items.emplace_back(RAW_CODE_STMT(ast_ctx, code_stream.str()));
  return SUCCESS;
}

int64_t LabelSwitchByIndexTaskCodeHandler::ParseOpIndex(const domi::TaskDef &task_def) {
  const domi::LabelSwitchByIndexDef &label_switch = task_def.label_switch_by_index();
  return static_cast<int64_t>(label_switch.op_index());
}

REGISTER_TASK_CODE_HANDLER(MODEL_TASK_STREAM_LABEL_SWITCH_BY_INDEX, LabelSwitchByIndexTaskCodeHandler);
}  // namespace ge
