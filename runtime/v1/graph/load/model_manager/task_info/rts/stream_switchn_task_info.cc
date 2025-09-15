/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "graph/load/model_manager/task_info/rts/stream_switchn_task_info.h"
#include <vector>
#include "framework/common/debug/ge_log.h"
#include "graph/debug/ge_attr_define.h"
#include "graph/load/model_manager/davinci_model.h"
#include "graph/load/model_manager/model_utils.h"

namespace {
constexpr uint32_t kStreamSwitchnInputNum = 1U;
}

namespace ge {
Status StreamSwitchNTaskInfo::Init(const domi::TaskDef &task_def, DavinciModel *const davinci_model,
                                   const PisToArgs &args, const PisToPersistentWorkspace &persistent_workspace,
                                   const IowAddrs &iow_addrs) {
  GELOGI("StreamSwitchNTaskInfo Init Start.");
  (void)args;
  (void)persistent_workspace;
  GE_CHECK_NOTNULL(davinci_model);

  if (SetStream(task_def.stream_id(), davinci_model->GetStreamList()) != SUCCESS) {
    return FAILED;
  }

  const auto &stream_switchn_def = task_def.stream_switch_n();
  const OpDescPtr op_desc = davinci_model->GetOpByIndex(stream_switchn_def.op_index());
  if (op_desc == nullptr) {
    REPORT_INNER_ERR_MSG("E19999", "Can't get op_desc from davinci_model by index:%u", stream_switchn_def.op_index());
    GELOGE(FAILED, "[Get][Op] failed, as Index is out of range, index:%u", stream_switchn_def.op_index());
    return FAILED;
  }

  // set size_
  input_size_ = stream_switchn_def.size();

  // set value_ptr_
  const auto value = stream_switchn_def.target_value();
  if (value.size() == 0) {
    REPORT_INNER_ERR_MSG("E19999", "task_Def.stream_switch_n.target_value:%d in op:%s(%s) is 0,"
                       "check invalid", value.size(),
                       op_desc->GetName().c_str(), op_desc->GetType().c_str());
    GELOGE(FAILED, "[Check][Param] The number of gears in dynamic batch scenario can not be 0, op:%s.",
           op_desc->GetName().c_str());
    return FAILED;
  }
  for (int32_t i = 0; i < value.size(); ++i) {
    GELOGD("InitStreamSwitchTaskInfo, valuePtr value[%d]: %" PRId64 ".", i, value[i]);
    value_list_.emplace_back(value[i]);
  }
  value_ptr_ = &value_list_[0U];

  // set element_size_
  if (!AttrUtils::GetInt(op_desc, ATTR_NAME_BATCH_NUM, element_size_)) {
    REPORT_INNER_ERR_MSG("E19999", "Get Attr:%s in op:%s(%s) fail", ATTR_NAME_BATCH_NUM.c_str(),
                       op_desc->GetName().c_str(), op_desc->GetType().c_str());
    GELOGE(FAILED, "[Get][Attr] %s in op:%s(%s) fail",
           ATTR_NAME_BATCH_NUM.c_str(), op_desc->GetName().c_str(), op_desc->GetType().c_str());
    return FAILED;
  }

  if (GetTrueStreamPtr(op_desc, davinci_model) != SUCCESS) {
    GELOGE(FAILED, "[Get][TrueStreamPtr] of switchN op:%s failed.", op_desc->GetName().c_str());
    return FAILED;
  }

  GE_ASSERT_TRUE((!iow_addrs.input_logic_addrs.empty()),
                 "[Check][Param] Op:%s(%s) input logic addrs list size is empty",
                 op_desc->GetName().c_str(), op_desc->GetType().c_str());

  // update StreamSwitchN's input_ptr_
  const Status ret = InputPtrUpdate(op_desc, davinci_model, iow_addrs);
  if (ret != SUCCESS) {
    return ret;
  }

  GE_ASSERT_SUCCESS(davinci_model->DisableZeroCopy(input_ptr_));
  GELOGI("StreamSwitchNTaskInfo %s Init Success, inputSize:%u, elementSize:%d, trueStreamID:%" PRId64 ", "
         "logic stream id: %u, stream:%u.",
         op_desc->GetNamePtr(), input_size_, element_size_, op_desc->GetStreamId(), task_def.stream_id(), stream_);

  return SUCCESS;
}

Status StreamSwitchNTaskInfo::Distribute() {
  GELOGI("StreamSwitchNTaskInfo Distribute Start.");
  const rtError_t rt_ret = rtStreamSwitchN(input_ptr_, input_size_, value_ptr_, true_stream_ptr_, element_size_,
                                           stream_, data_type_);
  if (rt_ret != RT_ERROR_NONE) {
    REPORT_INNER_ERR_MSG("E19999", "Call rtStreamSwitchN failed, ret:%d", rt_ret);
    GELOGE(RT_FAILED, "[Call][RtStreamSwitchN] failed, ret:%d", rt_ret);
    return RT_ERROR_TO_GE_STATUS(rt_ret);
  }
  is_support_redistribute_ = true;
  GELOGI("StreamSwitchNTaskInfo Distribute Success. inputSize:%u, elementSize:%d, datatype:%d, stream: %p.",
    input_size_, element_size_, data_type_, stream_);
  return SUCCESS;
}

Status StreamSwitchNTaskInfo::GetTrueStreamPtr(const OpDescPtr &op_desc, const DavinciModel *const davinci_model) {
  std::vector<uint32_t> true_stream_id_list;
  if (!AttrUtils::GetListInt(op_desc, ATTR_NAME_ACTIVE_STREAM_LIST, true_stream_id_list)) {
    REPORT_INNER_ERR_MSG("E19999", "Get Attr:%s in op:%s(%s) fail", ATTR_NAME_ACTIVE_STREAM_LIST.c_str(),
                       op_desc->GetName().c_str(), op_desc->GetType().c_str());
    GELOGE(FAILED, "[Get][Attr] %s in op:%s(%s) fail",
           ATTR_NAME_ACTIVE_STREAM_LIST.c_str(), op_desc->GetName().c_str(), op_desc->GetType().c_str());
    return FAILED;
  }

  if (true_stream_id_list.size() > davinci_model->GetStreamList().size()) {
    REPORT_INNER_ERR_MSG("E19999", "active_stream_list.size:%zu in op:%s(%s) >= stream list size:%zu in model,"
                       "check invalid", true_stream_id_list.size(),
                       op_desc->GetName().c_str(), op_desc->GetType().c_str(), davinci_model->GetStreamList().size());
    GELOGE(FAILED,
           "[Check][Param] InitStreamSwitchNTaskInfo get true stream id list failed. true stream size:%zu, "
           "stream list size:%zu.", true_stream_id_list.size(), davinci_model->GetStreamList().size());
    return FAILED;
  }

  // set true_stream_ptr_
  for (size_t i = 0U; i < true_stream_id_list.size(); ++i) {
    const uint32_t true_stream_id = true_stream_id_list[i];
    if (true_stream_id >= davinci_model->GetStreamList().size()) {
      REPORT_INNER_ERR_MSG("E19999", "active_stream_id:%u in op:%s(%s) >= stream list size:%zu in model,"
                         "check invalid", true_stream_id,
                         op_desc->GetName().c_str(), op_desc->GetType().c_str(), davinci_model->GetStreamList().size());
      GELOGE(FAILED, " [Check][Param] stream id:%u in op:%s invalid, stream list size:%zu.",
             true_stream_id, op_desc->GetName().c_str(), davinci_model->GetStreamList().size());
      return FAILED;
    }
    rtStream_t true_stream = davinci_model->GetStreamList()[static_cast<size_t>(true_stream_id)];
    true_stream_list_.emplace_back(true_stream);
    GELOGD("InitStreamSwitchTaskInfo, trueStreamList index: %zu.", i);
  }

  if (true_stream_list_.empty()) {
    REPORT_INNER_ERR_MSG("E19999", "active_stream_list.size():%zu in op:%s(%s) is empty, "
                       "check invalid", true_stream_id_list.size(),
                       op_desc->GetName().c_str(), op_desc->GetType().c_str());
    GELOGE(FAILED, "[Check][Param] true stream list is null, op:%s.", op_desc->GetName().c_str());
    return FAILED;
  }
  true_stream_ptr_ = &true_stream_list_[0U];
  return SUCCESS;
}

Status StreamSwitchNTaskInfo::ParseTaskRunParam(const domi::TaskDef &task_def, DavinciModel *const davinci_model,
                                                TaskRunParam &task_run_param) {
  GE_CHECK_NOTNULL(davinci_model);
  const auto &stream_switchn_def = task_def.stream_switch_n();
  const uint32_t op_index = stream_switchn_def.op_index();
  GELOGI("Begin to calculate args, op_index is: %u", op_index);
  const auto op_desc = davinci_model->GetOpByIndex(op_index);
  GE_CHECK_NOTNULL(op_desc);
  GELOGI("Calc opType[%s] args size. Node name is [%s]", op_desc->GetType().c_str(), op_desc->GetName().c_str());
  const size_t input_size = op_desc->GetInputsSize();
  std::vector<uint64_t> mem_types;
  const auto input_data_addrs = ModelUtils::GetInputAddrsValue(davinci_model->GetRuntimeParam(), op_desc, mem_types);
  if ((input_data_addrs.size() != kStreamSwitchnInputNum) || (input_size != kStreamSwitchnInputNum)) {
    REPORT_INNER_ERR_MSG("E19999", "Op:%s, input_data_addrs.size():%zu or input size:%zu != %u, check invalid",
                       op_desc->GetName().c_str(), input_data_addrs.size(), input_size, STREAM_SWITCH_INPUT_NUM);
    GELOGE(FAILED, "[Check][Param] Op:%s, input_data_addrs.size():%zu, input size:%zu != %u.",
           op_desc->GetName().c_str(), input_data_addrs.size(), input_size, STREAM_SWITCH_INPUT_NUM);
    return FAILED;
  }

  task_run_param.parsed_input_addrs.push_back({input_data_addrs[0U], mem_types[0U], false, {0}});
  input_ptr_ = ValueToPtr(input_data_addrs[0U]);
  GELOGD("parse task param, input_data_addrs %llu, mem_types %llu", input_data_addrs[0U], mem_types[0U]);
  return SUCCESS;
}

Status StreamSwitchNTaskInfo::InputPtrUpdate(const OpDescPtr &op_desc, const DavinciModel *const davinci_model,
                                             const IowAddrs &iow_addrs) {
  // dst_ needs different address for different chips
  std::vector<int64_t> memory_type_list;
  (void)AttrUtils::GetListInt(op_desc, ATTR_NAME_INPUT_MEM_TYPE_LIST, memory_type_list);
  // TS Feature, Just one.
  if ((!memory_type_list.empty()) && (memory_type_list[0U] == static_cast<int64_t>(RT_MEMORY_TS))) {
    const std::vector<int64_t> input_offset = op_desc->GetInputOffset();
    const std::vector<int64_t> input_legnth = ModelUtils::GetInputSize(op_desc);
    if (input_offset.empty() || input_legnth.empty()) {
      REPORT_INNER_ERR_MSG("E19999", "input_offset size:%zu or input_length.size:%zu in op:%s(%s) is empty,"
                         "check invalid", input_offset.size(), input_legnth.size(),
                         op_desc->GetName().c_str(), op_desc->GetType().c_str());
      GELOGE(FAILED, "[Check][Param] op:%s input offset size %zu, input legnth size:%zu",
             op_desc->GetName().c_str(), input_offset.size(), input_legnth.size());
      return FAILED;
    }
    const RuntimeParam &rts_param = davinci_model->GetRuntimeParam();
    input_ptr_ = rts_param.ts_mem_mall->Acquire(input_offset[0U], static_cast<uint64_t>(input_legnth[0U]));
  } else if (davinci_model->IsFeatureBaseRefreshable() || davinci_model->GetPhysicalMemoryRefreshable()) {
    input_ptr_ = ValueToPtr(iow_addrs.input_logic_addrs[0U].logic_addr);
  }

  GELOGI("StreamSwitchN's input_ptr is %p", input_ptr_);
  return SUCCESS;
}

int64_t StreamSwitchNTaskInfo::ParseOpIndex(const domi::TaskDef &task_def) const {
  const auto &stream_switchn_def = task_def.stream_switch_n();
  return static_cast<int64_t>(stream_switchn_def.op_index());
}

REGISTER_TASK_INFO(RT_MODEL_TASK_STREAM_SWITCH_N, StreamSwitchNTaskInfo);
}  // namespace ge
