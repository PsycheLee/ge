/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===========================================================================================================*/

#include "ascendcpp_task_builder.h"
#include "runtime/rt_model.h"
#include "runtime/mem.h"
#include "runtime/stream.h"
#include "framework/common/taskdown_common.h"
#include "graph/debug/ge_attr_define.h"
#include "graph/utils/args_format_desc_utils.h"

namespace fe {
namespace {
const std::string kAiCpuSoName = "libaicpu_extend_kernels.so";
const std::string kAscendCppMainTask = "AscendCppServerKernel";
const std::string kAscendCppInitTask = "AscendCppInitTask";
const uint8_t kAscendCppInitTaskNum = 1;
const uint8_t kAscendCppMainTaskNum = 5;

void GenerateNotifyTask(const ge::Node &node, int32_t sync_res_id, std::vector<domi::TaskDef> &task_defs) {
  FE_LOGD("Insert notify record task.");
  int64_t main_stream_id = node.GetOpDesc()->GetStreamId();
  domi::TaskDef main_notify;
  main_notify.set_notify_id(sync_res_id);
  main_notify.set_stream_id(main_stream_id);
  main_notify.set_type(RT_MODEL_TASK_NOTIFY_RECORD);
  task_defs.insert(task_defs.begin(), main_notify);
  return;
}

domi::TaskDef GenerateWaitTask(const ge::Node &node, int64_t sub_stream_id, int32_t sync_res_id,
    std::vector<domi::TaskDef> &task_defs) {
  FE_LOGD("Insert notify wait task.");
  domi::TaskDef sub_wait;
  sub_wait.set_notify_id(sync_res_id);
  sub_wait.set_stream_id(sub_stream_id);
  sub_wait.set_type(RT_MODEL_TASK_NOTIFY_WAIT);
  return sub_wait;
}

Status InsertHiddenInput(const ge::Node &node, domi::KernelContext *context) {
  const auto ori_args_format = context->args_format();
  std::vector<ge::ArgDesc> arg_descs;
  auto ret = ge::ArgsFormatDescUtils::Parse(ori_args_format, arg_descs);
  if (ret != ge::GRAPH_SUCCESS || arg_descs.empty()) {
    REPORT_FE_ERROR("[AscendCppGenTask]Op[%s][%s] args format[%s] invalid.", node.GetNamePtr(), node.GetTypePtr(),
                    ori_args_format.c_str());
    return FAILED;
  }
  // todo need change to ge::HiddenInputsType::ASCENDCPP
  ret = ge::ArgsFormatDescUtils::InsertHiddenInputs(arg_descs, arg_descs.size(), ge::HiddenInputsType::HCOM, 1);
  if (ret != ge::GRAPH_SUCCESS) {
    REPORT_FE_ERROR("[AscendCppGenTask]Op[%s][%s] Insert hidden input failed.", node.GetNamePtr(), node.GetTypePtr());
    return FAILED;
  }
  const auto new_args_format = ge::ArgsFormatDescUtils::Serialize(arg_descs);
  context->set_args_format(new_args_format);
  return SUCCESS;
}

Status GenerateAICpuTask(const ge::Node &node, int64_t sub_stream_id, domi::TaskDef &sub_wait,
                         std::vector<domi::TaskDef> &task_defs) {
  FE_LOGD("Insert AICpu task.");
  size_t i = 0;
  for (auto &task : task_defs) {
    if (task.type() == RT_MODEL_TASK_KERNEL) {
      break;
    }
    ++i;
  }
  if (i == task_defs.size()) {
    REPORT_FE_ERROR("[AscendCppGenTask]Op[%s][%s] not find aicore task.", node.GetNamePtr(), node.GetTypePtr());
    return FAILED;
  }
  domi::TaskDef aicpu_task;
  aicpu_task.set_type(RT_MODEL_TASK_KERNEL);
  aicpu_task.set_stream_id(sub_stream_id);
  auto kernel_def = aicpu_task.mutable_kernel();
  auto aicore_kernel_def = task_defs[i].mutable_kernel();
  auto aicore_context = aicore_kernel_def->mutable_context();
  if (InsertHiddenInput(node, aicore_context) != SUCCESS) {
    REPORT_FE_ERROR("[AscendCppGenTask]Op[%s][%s] insert hidden input failed.", node.GetNamePtr(), node.GetTypePtr());
    return FAILED;
  }

  kernel_def->set_args(aicore_kernel_def->args());
  kernel_def->set_args_size(aicore_kernel_def->args_size());
  FE_LOGD("AICpu args size %zu.", aicore_kernel_def->args_size());
  kernel_def->set_so_name(kAiCpuSoName);
  kernel_def->set_kernel_name(kAscendCppMainTask);
  kernel_def->set_block_dim(kAscendCppMainTaskNum);

  auto context = kernel_def->mutable_context();
  context->set_kernel_type(static_cast<uint32_t>(ge::ccKernelType::AI_CPU_KFC));
  context->set_op_index(node.GetOpDesc()->GetId());
  context->set_args_format(aicore_context->args_format());
  FE_LOGD("AICpu args format %s.", context->args_format().c_str());
  domi::TaskDef aicpu_init_task = aicpu_task;
  auto init_kernel_def = aicpu_init_task.mutable_kernel();
  init_kernel_def->set_kernel_name(kAscendCppInitTask);
  init_kernel_def->set_block_dim(kAscendCppInitTaskNum);
  // main-stream: record->aicore  sub-stream: init->wait->aicpu
  task_defs.emplace_back(aicpu_init_task);
  task_defs.emplace_back(sub_wait);
  task_defs.emplace_back(aicpu_task);
  return SUCCESS;
}
}

Status AscendCppTaskBuilder::GenerateTask(const ge::Node &node, std::vector<domi::TaskDef> &task_defs) {
  std::vector<ge::GeAttrValue::NAMED_ATTRS> stream_info_attrs;
  (void)ge::AttrUtils::GetListNamedAttrs(node.GetOpDesc(), ge::ATTR_NAME_ATTACHED_STREAM_INFO_LIST,
                                         stream_info_attrs);
  if (stream_info_attrs.empty()) {
    REPORT_FE_ERROR("[AscendCppGenTask] Op[%s][%s] not get attach stream.", node.GetNamePtr(), node.GetTypePtr());
    return FAILED;
  }
  bool is_valid = false;
  (void)ge::AttrUtils::GetBool(stream_info_attrs[0], ge::ATTR_NAME_ATTACHED_RESOURCE_IS_VALID, is_valid);
  if (!is_valid) {
    REPORT_FE_ERROR("[AscendCppGenTask]Op[%s][%s] sub stream not valid.", node.GetNamePtr(), node.GetTypePtr());
    return FAILED;
  }
  int64_t sub_stream_id{-1};
  (void)ge::AttrUtils::GetInt(stream_info_attrs[0], ge::ATTR_NAME_ATTACHED_RESOURCE_ID, sub_stream_id);

  std::vector<ge::GeAttrValue::NAMED_ATTRS> sync_info_attrs;
  (void)ge::AttrUtils::GetListNamedAttrs(node.GetOpDesc(), ge::ATTR_NAME_ATTACHED_SYNC_RES_INFO_LIST,
                                         sync_info_attrs);
  if (sync_info_attrs.empty()) {
    REPORT_FE_ERROR("[AscendCppGenTask] Op[%s][%s] not get sync id.", node.GetNamePtr(), node.GetTypePtr());
    return FAILED;
  }
  (void)ge::AttrUtils::GetBool(sync_info_attrs[0], ge::ATTR_NAME_ATTACHED_RESOURCE_IS_VALID, is_valid);
  if (!is_valid) {
    REPORT_FE_ERROR("[AscendCppGenTask]Op[%s][%s] sync id not valid.", node.GetNamePtr(), node.GetTypePtr());
    return FAILED;
  }
  int32_t sync_res_id = -1;
  (void)ge::AttrUtils::GetInt(sync_info_attrs[0], ge::ATTR_NAME_ATTACHED_RESOURCE_ID, sync_res_id);
  FE_LOGD("Get attach stream stream_id[%ld] notify id %d.", sub_stream_id, sync_res_id);
  GenerateNotifyTask(node, sync_res_id, task_defs);
  auto sub_wait = GenerateWaitTask(node, sub_stream_id, sync_res_id, task_defs);
  return GenerateAICpuTask(node, sub_stream_id, sub_wait, task_defs);
}
}