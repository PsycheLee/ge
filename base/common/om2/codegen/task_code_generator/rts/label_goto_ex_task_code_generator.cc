/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "label_goto_ex_task_code_generator.h"
#include "common/om2/codegen/code_generator_factory.h"
#include "common/om2/codegen/om2_codegen_utils.h"
#include "graph/utils/attr_utils.h"
#include "graph/debug/ge_attr_define.h"
#include "common/om2/codegen/om2_model_utils.h"

namespace ge {
Status LabelGotoExTaskCodeGenerator::GenTaskInitCode(TaskInitContext &context) {
  // op_index
  int64_t op_index = context.task_def.label_goto_ex().op_index();
  // label_index
  uint32_t label_index = 0U;
  if (!AttrUtils::GetInt(context.op_desc, ATTR_NAME_LABEL_SWITCH_INDEX, label_index)) {
    REPORT_INNER_ERR_MSG("E19999", "Get Attr:%s in op:%s(%s) fail", ATTR_NAME_LABEL_SWITCH_INDEX.c_str(),
                         context.op_desc->GetName().c_str(), context.op_desc->GetType().c_str());
    GELOGE(FAILED, "[Get][Attr] %s in op:%s(%s) fail.", ATTR_NAME_LABEL_SWITCH_INDEX.c_str(),
           context.op_desc->GetName().c_str(), context.op_desc->GetType().c_str());
    return FAILED;
  }

  context.nodes.push_back(RAW_CODE_STMT(context.ast_ctx,
    "  OM2_CHK_STATUS(CreateLabelListForLabelGotoEx(" + std::to_string(op_index) + ", " + std::to_string(label_index)
    + "));"));
  return SUCCESS;
}


Status LabelGotoExTaskCodeGenerator::GenTaskDistributionCode(TaskDistributionContext &context) {
  // memory type
  const uint32_t memory_type = rtGetTsMemType(MEM_REQUEST_FEATURE_DEFAULT,
                                          static_cast<uint32_t>(sizeof(uint64_t)));

  // stream
  uint32_t stream_id = context.task_def.stream_id();
  GE_ASSERT_TRUE(stream_id < context.runtime_param.stream_num,
                 "[OM2][Check][Param] stream list size:%u, cur:%u!", context.runtime_param.stream_num, stream_id);
  
  int64_t op_index = context.task_def.label_goto_ex().op_index();

  GELOGI("memory_type: %u, stream_id %u, op_index %ld", memory_type, stream_id, op_index);
  
  // 渲染
  std::string op_head = "op" + std::to_string(op_index) + "_";
  std::string index_value_name = op_head + "index_value";
  std::stringstream code_stream;
  code_stream << "  void *" + index_value_name + "{nullptr};\n";
  code_stream << "  OM2_CHK_STATUS(MallocDynamicMemory(" + index_value_name + ", sizeof(uint64_t), " + std::to_string(memory_type) + "));\n";
  code_stream << "  OM2_CHK_STATUS(aclrtMemcpy(" + index_value_name + ", sizeof(uint64_t), &label_goto_branch_index, sizeof(uint64_t), ACL_MEMCPY_HOST_TO_DEVICE));\n";
  code_stream << "  label_goto_ex_index_values_.push_back(" + index_value_name + ");";
  context.nodes.push_back(RAW_CODE_STMT(context.ast_ctx,
    "  // ============================= " + Om2CodegenUtils::GetOpName(context.op_desc)
    + " ==============================="));
  context.nodes.push_back(RAW_CODE_STMT(context.ast_ctx, code_stream.str()));
  context.nodes.push_back(RAW_CODE_STMT(context.ast_ctx, "  OM2_CHK_STATUS(KernelLabelGotoExDistribute("
    + index_value_name + ", " + std::to_string(kGotoBranchMax) + ", label_goto_ex_label_list_["
    + std::to_string(op_index) + "], stream_list_[" + std::to_string(stream_id) + "]));"));
  return SUCCESS;
}

Status LabelGotoExTaskCodeGenerator::GenDistributionImplCode(TaskDistributionImplContext &context) {
  GenMallocDynamicMemoryFunc(context);
  GenGetLabelGotoAddrFunc(context);

  std::stringstream code_stream;
  code_stream << R"(aclError KernelLabelGotoExDistribute(void *ptr, uint32_t maxValue, aclrtLabelList labelList, aclrtStream stream) {
  OM2_CHK_STATUS(aclrtSwitchLabelByIndex(ptr, maxValue, labelList, stream));
  return ACL_SUCCESS;
}
)";
  context.nodes.push_back(RAW_CODE_STMT(context.ast_ctx, code_stream.str()));
  return SUCCESS;
}

int64_t LabelGotoExTaskCodeGenerator::ParseOpIndex(const domi::TaskDef &task_def) {
  const domi::LabelGotoExDef &label_goto = task_def.label_goto_ex();
  return static_cast<int64_t>(label_goto.op_index());
}

Status LabelGotoExTaskCodeGenerator::GenGetLabelGotoAddrFunc(TaskDistributionImplContext &context)
{
    std::stringstream code_stream;
    code_stream << R"(aclError GetLabelGotoAddr(const uint32_t label_index, aclrtLabelList &labelList,
    std::map<uint32_t, std::pair<void *, uint32_t>> &label_goto_args, std::vector<aclrtLabel> &label_list) {
  uint32_t arg_size{0U};
  const auto it = label_goto_args.find(label_index);
  if (it != label_goto_args.cend()) {
    labelList = it->second.first;
    arg_size = it->second.second;
    return ACL_SUCCESS;
  }

  if (label_index >= label_list.size()) {
    return ACL_ERROR_FAILURE;
  }
  std::vector<rtLabel_t> label_used = { label_list[static_cast<size_t>(label_index)] };

  arg_size = static_cast<uint32_t>(label_used.size() * sizeof(rtLabelDevInfo));
  OM2_CHK_STATUS(aclrtCreateLabelList(label_used.data(), label_used.size(), &labelList));
  label_goto_args[label_index] = { labelList, arg_size };
  return ACL_SUCCESS;
}
)";
    context.nodes.push_back(RAW_CODE_STMT(context.ast_ctx, code_stream.str()));
    return SUCCESS;
}

Status LabelGotoExTaskCodeGenerator::GenMallocDynamicMemoryFunc(TaskDistributionImplContext &context)
{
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
)";
    context.nodes.push_back(RAW_CODE_STMT(context.ast_ctx, code_stream.str()));
    return SUCCESS;
}


REGISTER_TASK_CODE_GENERATOR(MODEL_TASK_STREAM_LABEL_GOTO, LabelGotoExTaskCodeGenerator);
}  // namespace ge
