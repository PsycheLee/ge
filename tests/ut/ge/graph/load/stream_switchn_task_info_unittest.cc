/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include <gtest/gtest.h>

#include "macro_utils/dt_public_scope.h"
#include "graph/load/model_manager/davinci_model.h"
#include "graph/load/model_manager/task_info/rts/stream_switchn_task_info.h"
#include "graph/load/model_manager/memory_app_type_classifier.h"

using namespace std;

namespace ge {
class UtestStreamSwitchnTask : public testing::Test {
 protected:
  void SetUp() {}

  void TearDown() {}
};

TEST_F(UtestStreamSwitchnTask, stream_switchn_task_success) {
  const PisToArgs args = {};
  const PisToPersistentWorkspace persistant_workspace = {};
  IowAddrs iow_addrs;
  iow_addrs.input_logic_addrs = {{0x1a23, (uint64_t)ge::MemoryAppType::kMemoryTypeFix}};

  DavinciModel model(0, nullptr);
  model.runtime_param_.event_num = 1;
  model.runtime_param_.notify_num = 1;
  model.runtime_param_.mem_size = 0x40000;

  rtStream_t stream = nullptr;
  model.reusable_stream_allocator_ = ReusableStreamAllocator::Create(false);
  model.reusable_stream_allocator_->GetOrCreateRtStream(stream, 0, 0, 0);
  model.stream_list_.push_back(stream);

  uint32_t element_size = 1;
  GeTensorDesc desc;
  auto op_desc = std::make_shared<OpDesc>("stream_switch_n", STREAMSWITCHN);
  AttrUtils::SetInt(op_desc, ATTR_NAME_BATCH_NUM, element_size);
  AttrUtils::SetListInt(op_desc, ATTR_NAME_ACTIVE_STREAM_LIST, {0});
  op_desc->SetStreamId(0);
  op_desc->SetId(2);
  op_desc->AddInputDesc(desc);
  op_desc->SetInputOffset({8});
  model.op_list_[op_desc->GetId()] = op_desc;

  domi::TaskDef task_def;
  task_def.set_stream_id(0);
  domi::StreamSwitchNDef *switch_n_def = task_def.mutable_stream_switch_n();
  switch_n_def->set_op_index(op_desc->GetId());
  switch_n_def->set_size(1);
  switch_n_def->add_target_value(1);

  StreamSwitchNTaskInfo task_info;
  TaskRunParam task_run_param = {};
  EXPECT_EQ(task_info.ParseTaskRunParam(task_def, &model, task_run_param), SUCCESS);
  // check task_run_param
  EXPECT_EQ(task_run_param.parsed_input_addrs.size(), 1);
  EXPECT_NE(task_run_param.parsed_input_addrs[0].logic_addr, 0);
  EXPECT_EQ(task_run_param.parsed_input_addrs[0].support_refresh, false);
  int64_t op_index = task_info.ParseOpIndex(task_def);
  EXPECT_EQ(op_index, op_desc->GetId());
  model.SetFeatureBaseRefreshable(true);
  EXPECT_EQ(task_info.Init(task_def, &model, args, persistant_workspace, iow_addrs), SUCCESS);
  EXPECT_EQ(PtrToValue(task_info.input_ptr_), 0x1a23);
  domi::GetContext().is_online_model = true;
  EXPECT_EQ(task_info.Distribute(), SUCCESS);
  EXPECT_TRUE(task_info.IsSupportReDistribute());
  EXPECT_EQ(task_info.Distribute(), SUCCESS);
  domi::GetContext().is_online_model = false;
  task_def.clear_stream_switch_n();
}

TEST_F(UtestStreamSwitchnTask, stream_switchn_task_fail) {
  const PisToArgs args = {};
  const PisToPersistentWorkspace persistant_workspace = {};
  IowAddrs iow_addrs;
  iow_addrs.input_logic_addrs = {{0x1a23, (uint64_t)ge::MemoryAppType::kMemoryTypeFix}};

  DavinciModel model(0, nullptr);
  domi::TaskDef task_def;
  task_def.set_stream_id(0);

  rtStream_t stream = nullptr;
  model.reusable_stream_allocator_ = ReusableStreamAllocator::Create(false);
  model.reusable_stream_allocator_->GetOrCreateRtStream(stream, 0, 0, 0);
  model.stream_list_.push_back(stream);

  domi::StreamSwitchNDef *switch_n_def = task_def.mutable_stream_switch_n();
  switch_n_def->set_op_index(0);
  StreamSwitchNTaskInfo task_info;

  // fail for OpDesc not found.
  EXPECT_EQ(task_info.Init(task_def, &model, args, persistant_workspace, iow_addrs), FAILED);

  // fail for target_value
  auto op_desc = std::make_shared<OpDesc>("stream_switch_n", STREAMSWITCHN);
  model.op_list_[0] = op_desc;
  EXPECT_EQ(task_info.Init(task_def, &model, args, persistant_workspace, iow_addrs), FAILED);

  // fail for BATCH_NUM
  switch_n_def->add_target_value(1);
  EXPECT_EQ(task_info.Init(task_def, &model, args, persistant_workspace, iow_addrs), FAILED);

  // fail for ACTIVE_STREAM_LIST
  AttrUtils::SetInt(op_desc, ATTR_NAME_BATCH_NUM, 1);
  EXPECT_EQ(task_info.Init(task_def, &model, args, persistant_workspace, iow_addrs), FAILED);

  AttrUtils::SetListInt(op_desc, ATTR_NAME_ACTIVE_STREAM_LIST, {0,1});
  EXPECT_EQ(task_info.Init(task_def, &model, args, persistant_workspace, iow_addrs), FAILED);

  AttrUtils::SetListInt(op_desc, ATTR_NAME_ACTIVE_STREAM_LIST, {1});
  EXPECT_EQ(task_info.Init(task_def, &model, args, persistant_workspace, iow_addrs), FAILED);

  AttrUtils::SetListInt(op_desc, ATTR_NAME_ACTIVE_STREAM_LIST, {});
  EXPECT_EQ(task_info.Init(task_def, &model, args, persistant_workspace, iow_addrs), FAILED);

  // fail for INPUT_MEM_TYPE_LIST
  AttrUtils::SetListInt(op_desc, ATTR_NAME_ACTIVE_STREAM_LIST, {0});
  AttrUtils::SetListInt(op_desc, ATTR_NAME_INPUT_MEM_TYPE_LIST, {RT_MEMORY_TS});
  EXPECT_EQ(task_info.Init(task_def, &model, args, persistant_workspace, iow_addrs), FAILED);

  // fail for input size
  TaskRunParam task_run_param = {};
  EXPECT_EQ(task_info.ParseTaskRunParam(task_def, &model, task_run_param), FAILED);
}
}  // namespace ge
