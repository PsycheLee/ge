/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "stream_switch_task_code_generator.h"
#include "common/om2/codegen/code_generator_factory.h"
#include "common/om2/codegen/om2_codegen_utils.h"
#include "common/om2/codegen/om2_model_utils.h"
#include "graph/utils/attr_utils.h"
#include "graph/debug/ge_attr_define.h"

namespace ge {
Status StreamSwitchTaskCodeGenerator::GenTaskDistributionCode(TaskDistributionContext &context) {
  int64_t op_index = context.task_def.stream_switch().op_index();
  // input_ptr, value_ptr
  std::vector<AddrGenInfo> input_addr_nodes_;
  GE_ASSERT_SUCCESS(Om2ModelUtils::GenInputAddrCode(context, input_addr_nodes_));

  // cond
  uint32_t cond = 0U;
  if (!AttrUtils::GetInt(context.op_desc, ATTR_NAME_STREAM_SWITCH_COND, cond)) {
    REPORT_INNER_ERR_MSG("E19999", "Get Attr:%s in op:%s(%s) fail", ATTR_NAME_STREAM_SWITCH_COND.c_str(),
                       context.op_desc->GetName().c_str(), context.op_desc->GetType().c_str());
    GELOGE(INTERNAL_ERROR, "[Get][Attr] %s in op:%s(%s) fail",
           ATTR_NAME_STREAM_SWITCH_COND.c_str(), context.op_desc->GetName().c_str(), context.op_desc->GetType().c_str());
    return INTERNAL_ERROR;
  }

  // true_stream
  std::vector<uint32_t> active_stream_list;
  if ((!AttrUtils::GetListInt(context.op_desc, ATTR_NAME_ACTIVE_STREAM_LIST, active_stream_list)) ||
      (active_stream_list.size() != kTrueBranchStreamNum_1)) {
    REPORT_INNER_ERR_MSG("E19999", "Get Attr:%s in op:%s fail, active_stream_list.size():%zu",
                         ATTR_NAME_ACTIVE_STREAM_LIST.c_str(), context.op_desc->GetName().c_str(),
                         active_stream_list.size());
    GELOGE(INTERNAL_ERROR, "[Get][Attr] %s in op:%s fail, active_stream_list.size():%zu",
           ATTR_NAME_ACTIVE_STREAM_LIST.c_str(), context.op_desc->GetName().c_str(), active_stream_list.size());
    return INTERNAL_ERROR;
  }
  const size_t true_stream_index = static_cast<size_t>(active_stream_list.front());
  if (true_stream_index >= context.runtime_param.stream_num) {
    REPORT_INNER_ERR_MSG("E19999", "active_stream_index:%zu in op:%s(%s) >= stream list size:%u in model, check invalid",
                       true_stream_index, context.op_desc->GetName().c_str(), context.op_desc->GetType().c_str(),
                       context.runtime_param.stream_num);
    GELOGE(INTERNAL_ERROR, "[Check][Param] active_stream_index:%zu in op:%s(%s) >= stream list size:%zu in model",
           true_stream_index, context.op_desc->GetName().c_str(), context.op_desc->GetType().c_str(),
           context.runtime_param.stream_num);
    return INTERNAL_ERROR;
  }

  // stream
  uint32_t stream_id = context.task_def.stream_id();
  GE_ASSERT_TRUE(stream_id < context.runtime_param.stream_num,
                 "[OM2][Check][Param] stream list size:%u, cur:%u!", context.runtime_param.stream_num, stream_id);

  // data_type
  int64_t data_type = 0;
  if (context.op_desc->HasAttr(ATTR_NAME_SWITCH_DATA_TYPE) &&
      !AttrUtils::GetInt(context.op_desc, ATTR_NAME_SWITCH_DATA_TYPE, data_type)) {
    REPORT_INNER_ERR_MSG("E19999", "Get Attr:%s in op:%s(%s) fail, attribute value not int",
                        ATTR_NAME_SWITCH_DATA_TYPE.c_str(), context.op_desc->GetName().c_str(), context.op_desc->GetType().c_str());
    GELOGE(FAILED, "[Get][Attr] %s in op:%s(%s) fail, attribute value not int",
            ATTR_NAME_SWITCH_DATA_TYPE.c_str(), context.op_desc->GetName().c_str(), context.op_desc->GetType().c_str());
    return FAILED;
  }
  GELOGI("Stream Switch Task Codegen: op[%s], cond[%u], true stream id[%lu], stream id[%u], data type[%ld].",
         context.op_desc->GetName().c_str(), cond, true_stream_index, stream_id, data_type);

  // 渲染
  std::string op_head = "op" + std::to_string(op_index) + "_";
  std::string op_name = op_head + "name";
  std::string op_cond = op_head + "cond";
  std::string op_true_stream = op_head + "true_stream";
  std::string op_stream = op_head + "stream";
  std::string op_data_type = op_head + "data_type";
  std::stringstream code_stream;
  code_stream << "  const char *" + op_name + " = \"" + context.op_desc->GetName() + "\";\n";
  code_stream << "  rtCondition_t " + op_cond + " = static_cast<rtCondition_t>(" + std::to_string(cond) + ");\n";
  code_stream << "  aclrtStream " + op_true_stream + " = stream_list_[" + std::to_string(true_stream_index) + "];\n";
  code_stream << "  aclrtStream " + op_stream + " = stream_list_[" + std::to_string(stream_id) + "];\n";
  code_stream << "  rtSwitchDataType_t " + op_data_type + " = static_cast<rtSwitchDataType_t>("
                 + std::to_string(data_type) + ");\n";
  context.nodes.push_back(RAW_CODE_STMT(context.ast_ctx,
    "  // ============================= " + Om2CodegenUtils::GetOpName(context.op_desc)
    + " ==============================="));
  context.nodes.push_back(RAW_CODE_STMT(context.ast_ctx, code_stream.str()));
  context.nodes.push_back(RAW_CODE_STMT(context.ast_ctx, "  OM2_CHK_STATUS(KernelStreamSwitchDistribute("
    + op_name + ", "
    + input_addr_nodes_[0].var_name + ", "
    + op_cond + ", "
    + input_addr_nodes_[1].var_name + ", "
    + op_true_stream + ", "
    + op_stream + ", "
    + op_data_type + "));"));
  return SUCCESS;
}

Status StreamSwitchTaskCodeGenerator::GenDistributionImplCode(TaskDistributionImplContext &context) {
  std::stringstream code_stream;
  code_stream << R"(aclError KernelStreamSwitchDistribute(const char_t *const op_name, void *input_ptr,
    rtCondition_t cond, void *value_ptr, aclrtStream true_stream, aclrtStream stream, rtSwitchDataType_t data_type) {
  (void)rtSetTaskTag(op_name);
  (void)rtStreamSwitchEx(input_ptr, cond, value_ptr, reinterpret_cast<rtStream_t>(true_stream),
    reinterpret_cast<rtStream_t>(stream), data_type);
  return ACL_SUCCESS;
}
)";
  context.nodes.push_back(RAW_CODE_STMT(context.ast_ctx, code_stream.str()));
  return SUCCESS;
}

int64_t StreamSwitchTaskCodeGenerator::ParseOpIndex(const domi::TaskDef &task_def) {
  const auto &stream_switch_def = task_def.stream_switch();
  return static_cast<int64_t>(stream_switch_def.op_index());
}

REGISTER_TASK_CODE_GENERATOR(MODEL_TASK_STREAM_SWITCH, StreamSwitchTaskCodeGenerator);
}  // namespace ge
