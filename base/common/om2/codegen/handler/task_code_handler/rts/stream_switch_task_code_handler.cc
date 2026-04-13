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
Status StreamSwitchTaskCodeHandler::Contribute(const TaskSemanticContributeContext &context) {
  // input_ptr, value_ptr
  GE_ASSERT_SUCCESS(Om2ModelUtils::GenInputAddrCode(context, input_addr_nodes_));

  // cond
  GE_ASSERT_TRUE(AttrUtils::GetInt(context.op_desc, ATTR_NAME_STREAM_SWITCH_COND, cond_),
                "[Get][Attr] %s in op:%s(%s) fail", ATTR_NAME_STREAM_SWITCH_COND.c_str(),
                context.op_desc->GetName().c_str(), context.op_desc->GetType().c_str());

  // true_stream
  std::vector<uint32_t> active_stream_list;
  GE_ASSERT_TRUE(AttrUtils::GetListInt(context.op_desc, ATTR_NAME_ACTIVE_STREAM_LIST, active_stream_list) &&
                active_stream_list.size() == kTrueBranchStreamNum_1,
                "[Get][Attr] %s in op:%s fail, active_stream_list.size():%zu", ATTR_NAME_ACTIVE_STREAM_LIST.c_str(),
                context.op_desc->GetName().c_str(), active_stream_list.size());
  const size_t true_stream_index = static_cast<size_t>(active_stream_list.front());
  GE_ASSERT_TRUE(true_stream_index < context.runtime.stream_num,
                "[OM2][Check][Param] active_stream_index:%zu in op:%s(%s) >= stream list size:%u in model",
                true_stream_index, context.op_desc->GetName().c_str(), context.op_desc->GetType().c_str(),
                context.runtime.stream_num);
  // stream
  GE_ASSERT_TRUE(head_.stream_id < context.runtime.stream_num,
                "[OM2][Check][Param] stream list size:%u, cur:%u!", context.runtime.stream_num, head_.stream_id);

  // data_type
  if (context.op_desc->HasAttr(ATTR_NAME_SWITCH_DATA_TYPE) &&
      !AttrUtils::GetInt(context.op_desc, ATTR_NAME_SWITCH_DATA_TYPE, data_type_)) {
    REPORT_INNER_ERR_MSG("E19999", "Get Attr:%s in op:%s(%s) fail, attribute value not int",
                        ATTR_NAME_SWITCH_DATA_TYPE.c_str(), context.op_desc->GetName().c_str(), context.op_desc->GetType().c_str());
    GELOGE(FAILED, "[Get][Attr] %s in op:%s(%s) fail, attribute value not int",
            ATTR_NAME_SWITCH_DATA_TYPE.c_str(), context.op_desc->GetName().c_str(), context.op_desc->GetType().c_str());
    return FAILED;
  }
  GELOGI("Stream Switch Task Codegen: op[%s], cond_[%u], true stream id[%lu], stream id[%u], data type[%ld].",
        context.op_desc->GetName().c_str(), cond_, true_stream_index, head_.stream_id, data_type_);
 	 
}

Status StreamSwitchTaskCodeHandler::RenderDistribution(std::vector<BodyItem> &items) {
 	AstContext &ast_ctx = GetRawStmtContext(ast);
  std::stringstream code_stream;
  code_stream << "  // ============================= " + head_.op_name + " ===============================";
  code_stream << "  OM2_CHK_STATUS(KernelStreamSwitchDistribute(\"" + head_.op_name + "\", "
    + input_addr_nodes_[0].symbol_hint + ", static_cast<rtCondition_t>(" + std::to_string(cond_) + "), "
    + input_addr_nodes_[1].symbol_hint + ", stream_list_[" + std::to_string(true_stream_index) + "], stream_list_["
    + std::to_string(head_.stream_id) + "], static_cast<rtSwitchDataType_t>(" + std::to_string(data_type_) + ")));";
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
