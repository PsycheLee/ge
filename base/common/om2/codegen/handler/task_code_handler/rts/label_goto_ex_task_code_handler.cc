/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "label_goto_ex_task_code_handler.h"
#include "common/om2/codegen/code_handler_factory.h"
#include "common/om2/codegen/om2_codegen_utils.h"
#include "graph/utils/attr_utils.h"
#include "graph/debug/ge_attr_define.h"

namespace ge {
Status LabelGotoExTaskCodeHandler::Contribute(const TaskSemanticContributeContext &context) {
  FillTaskSemanticHeader(context, header_);
  GE_ASSERT_TRUE(AttrUtils::GetInt(context.op_desc, ATTR_NAME_LABEL_SWITCH_INDEX, label_index_),
                 "[OM2][Get][Attr] %s in op:%s(%s) fail.", ATTR_NAME_LABEL_SWITCH_INDEX.c_str(),
                 header_.op_name.c_str(), context.op_desc->GetType().c_str());
  // memory type
  memory_type_ = rtGetTsMemType(MEM_REQUEST_FEATURE_DEFAULT, static_cast<uint32_t>(sizeof(uint64_t)));
  // stream
  GE_ASSERT_TRUE(header_.stream_id < context.runtime.stream_num,
                "[OM2][Check][Param] stream list size:%u, cur:%u!", context.runtime.stream_num, header_.stream_id);

  GELOGI("memory_type: %u, stream_id %u, op_index %ld", memory_type_, header_.stream_id, header_.op_index);
  return SUCCESS;
}

Status LabelGotoExTaskCodeHandler::RenderInitResource(AstBuildContext &ast, std::vector<BodyItem> &items) {

  items.push_back(ast.Call("OM2_CHK_STATUS",
                           {ast.Call("CreateLabelListForLabelGotoEx", {header_.op_index, label_index_})}));
  return SUCCESS;
}

Status LabelGotoExTaskCodeHandler::RenderDistribution(AstBuildContext &ast, std::vector<BodyItem> &items) {
  AstContext &ast_ctx = GetRawStmtContext(ast);
  std::string op_head = "op" + std::to_string(header_.op_index) + "_";
  std::string index_value_name = op_head + "index_value";
  std::stringstream code_stream;
  code_stream << "  void *" + index_value_name + "{nullptr};\n";
  code_stream << "  OM2_CHK_STATUS(MallocDynamicMemory(" + index_value_name + ", sizeof(uint64_t), " + std::to_string(memory_type_) + "));\n";
  code_stream << "  OM2_CHK_STATUS(aclrtMemcpy(" + index_value_name + ", sizeof(uint64_t), &label_goto_branch_index, sizeof(uint64_t), ACL_MEMCPY_HOST_TO_DEVICE));\n";
  code_stream << "  label_goto_ex_index_values_.push_back(" + index_value_name + ");\n";
  code_stream << "  // ============================= " + header_.op_name + " ===============================\n";
  code_stream <<  "  OM2_CHK_STATUS(KernelLabelGotoExDistribute("
    + index_value_name + ", " + std::to_string(kGotoBranchMax) + ", label_goto_ex_label_list_["
    + std::to_string(header_.op_index) + "], stream_list_[" + std::to_string(header_.stream_id) + "]));\n";
  items.emplace_back(RAW_CODE_STMT(ast_ctx, code_stream.str()));
  return SUCCESS;
}

Status LabelGotoExTaskCodeHandler::RenderDistHelper(AstBuildContext &ast, std::vector<DeclNode *> &items) {
  AstContext &ast_ctx = GetRawStmtContext(ast);
  std::stringstream code_stream;
  code_stream << R"(
#define RT_MEMORY_TS (0x40U)
#define GE_MODULE_NAME_U16 static_cast<uint16_t>(45)
aclError MallocDynamicMemory(void *&dev_ptr, const size_t size, const uint32_t mem_type) {
  const auto block_size = (mem_type == RT_MEMORY_TS) ? (4U * 1024U) : (2U * 1024U * 1024U);
  const auto aligned_size = (size + 512 - 1U) / 512 * 512;
  const auto final_block_size = (aligned_size + block_size - 1U) / block_size * block_size;
  const auto rt_ret = rtMalloc(&dev_ptr, final_block_size, mem_type, GE_MODULE_NAME_U16);
  if ((rt_ret != RT_ERROR_NONE) || (dev_ptr == nullptr)) {
    return ACL_ERROR_FAILURE;
  }
  OM2_CHK_TRUE(rtMemset(dev_ptr, block_size, 0U, block_size) == RT_ERROR_NONE);
  return ACL_SUCCESS;
}
aclError KernelLabelGotoExDistribute(void *ptr, uint32_t maxValue, aclrtLabelList labelList, aclrtStream stream) {
  OM2_CHK_STATUS(aclrtSwitchLabelByIndex(ptr, maxValue, labelList, stream));
  return ACL_SUCCESS;
}
)";
  items.emplace_back(RAW_CODE_STMT(ast_ctx, code_stream.str()));
  return SUCCESS;
}

int64_t LabelGotoExTaskCodeHandler::ParseOpIndex(const domi::TaskDef &task_def) {
  const domi::LabelGotoExDef &label_goto = task_def.label_goto_ex();
  return static_cast<int64_t>(label_goto.op_index());
}

REGISTER_TASK_CODE_HANDLER(MODEL_TASK_STREAM_LABEL_GOTO, LabelGotoExTaskCodeHandler);
}  // namespace ge