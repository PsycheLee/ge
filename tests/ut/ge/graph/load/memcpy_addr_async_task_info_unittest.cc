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
#include "graph/load/model_manager/task_info/rts/memcpy_addr_async_task_info.h"
#include "ut/ge/ffts_plus_proto_tools.h"
#include "exec_runtime/execution_runtime.h"

extern std::string g_qos_manager_stub_mock;

namespace ge {
class UtestMemcpyAddrAsyncTaskInfo : public testing::Test {
 protected:
  void SetUp() {g_qos_manager_stub_mock = "";}

  void TearDown() {g_qos_manager_stub_mock = "";}
};

TEST_F(UtestMemcpyAddrAsyncTaskInfo, memcpy_addr_async_task_init_failed) {
  PisToArgs args;
  const PisToPersistentWorkspace persistant_workspace = {};
  IowAddrs iow_addrs;
  args[0].dev_addr = 0xacd3;
  args[1].dev_addr = 0x1b43;
  iow_addrs.input_logic_addrs = {{0x1a23, (uint64_t)ge::MemoryAppType::kMemoryTypeFix}};
  iow_addrs.output_logic_addrs = {{0xc212, (uint64_t)ge::MemoryAppType::kMemoryTypeFeatureMap}};

  DavinciModel model(0, nullptr);
  domi::TaskDef task_def;
  task_def.set_stream_id(0);

  domi::MemcpyAsyncDef *memcpy_async = task_def.mutable_memcpy_async();
  memcpy_async->set_dst(10);
  memcpy_async->set_dst_max(512);
  memcpy_async->set_src(10);
  memcpy_async->set_count(1);
  memcpy_async->set_kind(RT_MEMCPY_ADDR_DEVICE_TO_DEVICE);
  memcpy_async->set_op_index(6);

  model.runtime_param_.logic_mem_base = 0x8003000;
  model.runtime_param_.logic_weight_base = 0x8008000;
  model.runtime_param_.logic_var_base = 0x800e000;
  model.runtime_param_.mem_size = 0x5000;
  model.runtime_param_.weight_size = 0x6000;
  model.runtime_param_.var_size = 0x1000;

  // DavinciModel is null
  MemcpyAddrAsyncTaskInfo memcpy_addr_async_task_info;
  EXPECT_EQ(memcpy_addr_async_task_info.Init(task_def, nullptr, args, persistant_workspace, iow_addrs), PARAM_INVALID);

  // SetStream failed.
  EXPECT_EQ(memcpy_addr_async_task_info.Init(task_def, &model, args, persistant_workspace, iow_addrs), FAILED);

  // GetOpByIndex src failed
  rtStream_t stream = nullptr;
  model.reusable_stream_allocator_ = ReusableStreamAllocator::Create(false);
  model.reusable_stream_allocator_->GetOrCreateRtStream(stream, 0, 0, 0);
  model.stream_list_.push_back(stream);
  EXPECT_EQ(memcpy_addr_async_task_info.Init(task_def, &model, args, persistant_workspace, iow_addrs), INTERNAL_ERROR);

  // GetRuntimeAddress src failed.
  MemAllocation fm_mem_allocation = {0, 0x1a23UL, 64, ge::MemAllocation::Type::FEATURE_MAP, 0U};
  model.logical_mem_allocations_.emplace_back(fm_mem_allocation);
  fm_mem_allocation = {1, 0xc212UL, 64, ge::MemAllocation::Type::FEATURE_MAP, 0U};
  model.logical_mem_allocations_.emplace_back(fm_mem_allocation);
  model.op_list_[6] = CreateOpDesc("memcpyaddrasync", MEMCPYADDRASYNC);
  EXPECT_EQ(memcpy_addr_async_task_info.Init(task_def, &model, args, persistant_workspace, iow_addrs), SUCCESS);

  task_def.clear_memcpy_async();
}

TEST_F(UtestMemcpyAddrAsyncTaskInfo, memcpy_async_task_init_success) {
  PisToArgs args;
  const PisToPersistentWorkspace persistant_workspace = {};
  IowAddrs iow_addrs;
  args[0].dev_addr = 0xacd3;
  args[1].dev_addr = 0x1b43;
  iow_addrs.input_logic_addrs = {{0x1a23, (uint64_t)ge::MemoryAppType::kMemoryTypeFix}};
  iow_addrs.output_logic_addrs = {{0xc212, (uint64_t)ge::MemoryAppType::kMemoryTypeFeatureMap}};

  DavinciModel model(0, nullptr);
  domi::TaskDef task_def;

  task_def.set_stream_id(0);
  rtStream_t stream = nullptr;
  model.reusable_stream_allocator_ = ReusableStreamAllocator::Create(false);
  model.reusable_stream_allocator_->GetOrCreateRtStream(stream, 0, 0, 0);
  model.stream_list_.push_back(stream);

  domi::MemcpyAsyncDef *memcpy_async = task_def.mutable_memcpy_async();
  memcpy_async->set_dst(10);
  memcpy_async->set_dst_max(512);
  memcpy_async->set_src(10);
  memcpy_async->set_count(1);
  memcpy_async->set_kind(RT_MEMCPY_ADDR_DEVICE_TO_DEVICE);
  memcpy_async->set_op_index(6);

  model.runtime_param_.logic_mem_base = 0x8003000;
  model.runtime_param_.logic_weight_base = 0x8008000;
  model.runtime_param_.logic_var_base = 0x800e000;
  model.runtime_param_.mem_size = 0x5000;
  model.runtime_param_.weight_size = 0x6000;
  model.runtime_param_.var_size = 0x1000;


  GeTensorDesc tensor(GeShape(), FORMAT_NCHW, DT_FLOAT);
  model.op_list_[6] = CreateOpDesc("memcpyasync", MEMCPYADDRASYNC);
  model.op_list_[6]->AddInputDesc(tensor);
  model.op_list_[6]->AddOutputDesc(tensor);
  model.op_list_[6]->SetInputOffset({1024});
  model.op_list_[6]->SetOutputOffset({5120});

  // DavinciModel is null
  MemAllocation fm_mem_allocation = {0, 0x1a23UL, 64, ge::MemAllocation::Type::FEATURE_MAP, 0U};
  model.logical_mem_allocations_.emplace_back(fm_mem_allocation);
  fm_mem_allocation = {1, 0xc212UL, 64, ge::MemAllocation::Type::FEATURE_MAP, 0U};
  model.logical_mem_allocations_.emplace_back(fm_mem_allocation);
  MemcpyAddrAsyncTaskInfo memcpy_addr_async_task_info;
  EXPECT_EQ(memcpy_addr_async_task_info.Init(task_def, &model, args, persistant_workspace, iow_addrs), SUCCESS);

  std::vector<TaskArgsRefreshInfo> infos;
  EXPECT_EQ(memcpy_addr_async_task_info.GetTaskArgsRefreshInfos(infos), SUCCESS);
  EXPECT_EQ(infos.size(), 2UL);

  task_def.clear_memcpy_async();
}

TEST_F(UtestMemcpyAddrAsyncTaskInfo, success_memcpy_async_task_init_disable_zero_copy_when_Heterogeneous) {
  ExecutionRuntime::GetInstance()->EnableInHeterogeneousExecutor();
  DavinciModel model(0, nullptr);

  auto op_desc = MakeShared<OpDesc>("memcpyaddrasync", MEMCPYADDRASYNC);
  op_desc->SetId(6);
  GeTensorDesc tensor(GeShape(), FORMAT_ND, DT_INT64);
  TensorUtils::SetSize(tensor, 64);
  op_desc->AddInputDesc(tensor);
  op_desc->SetInputOffset({0x1000});
  MemAllocation fm_mem_allocation = {0, 0x1000UL, 64, ge::MemAllocation::Type::FEATURE_MAP, 0U};
  model.logical_mem_allocations_.emplace_back(fm_mem_allocation);

  domi::TaskDef task_def;
  task_def.set_stream_id(0);

  domi::MemcpyAsyncDef *memcpy_async = task_def.mutable_memcpy_async();
  memcpy_async->set_dst_max(512);
  memcpy_async->set_count(1);
  memcpy_async->set_kind(RT_MEMCPY_ADDR_DEVICE_TO_DEVICE);
  memcpy_async->set_op_index(6);

  model.runtime_param_.logic_mem_base = 0x8003000;
  model.runtime_param_.logic_weight_base = 0x8008000;
  model.runtime_param_.logic_var_base = 0x800e000;
  model.runtime_param_.mem_size = 0x5000;
  model.runtime_param_.weight_size = 0x6000;
  model.runtime_param_.var_size = 0x1000;

  // DavinciModel is null
  MemcpyAddrAsyncTaskInfo memcpy_addr_async_task_info;
  rtStream_t stream = nullptr;
  model.reusable_stream_allocator_ = ReusableStreamAllocator::Create(false);
  model.reusable_stream_allocator_->GetOrCreateRtStream(stream, 0, 0, 0);
  model.stream_list_.push_back(stream);
  model.op_list_[6] = op_desc;

  TaskRunParam task_run_param = {};
  EXPECT_EQ(memcpy_addr_async_task_info.ParseTaskRunParam(task_def, &model, task_run_param), SUCCESS);
  PisToArgs args;
  args[0].dev_addr = 0x08003000;
  args[1].dev_addr = 0x08008000;
  const PisToPersistentWorkspace persistant_workspace = {};
  IowAddrs iow_addrs = {std::move(task_run_param.parsed_input_addrs), std::move(task_run_param.parsed_output_addrs),
                        std::move(task_run_param.parsed_workspace_addrs)};

  EXPECT_EQ(memcpy_addr_async_task_info.Init(task_def, &model, args, persistant_workspace, iow_addrs), SUCCESS);

  task_def.clear_memcpy_async();
}

TEST_F(UtestMemcpyAddrAsyncTaskInfo, success_memcpy_async_calculate_args) {
  DavinciModel model(0, nullptr);
  domi::TaskDef task_def;

  domi::MemcpyAsyncDef *memcpy_async = task_def.mutable_memcpy_async();
  memcpy_async->set_dst_max(512);
  memcpy_async->set_count(1);
  memcpy_async->set_kind(RT_MEMCPY_DEVICE_TO_DEVICE);
  memcpy_async->set_op_index(0);

  // DavinciModel is null
  MemcpyAddrAsyncTaskInfo memcpy_addr_async_task_info;
  TaskRunParam task_run_param = {};
  EXPECT_EQ(memcpy_addr_async_task_info.ParseTaskRunParam(task_def, &model, task_run_param), SUCCESS);
  int64_t op_index = memcpy_addr_async_task_info.ParseOpIndex(task_def);
  EXPECT_EQ(op_index, 0);
}

TEST_F(UtestMemcpyAddrAsyncTaskInfo, success_update_host_args) {
  DavinciModel model(0, nullptr);
  domi::TaskDef task_def;

  domi::MemcpyAsyncDef *memcpy_async = task_def.mutable_memcpy_async();
  memcpy_async->set_dst_max(512);
  memcpy_async->set_count(1);
  memcpy_async->set_kind(RT_MEMCPY_DEVICE_TO_DEVICE);
  memcpy_async->set_op_index(0);

  // DavinciModel is null
  MemcpyAddrAsyncTaskInfo memcpy_addr_async_task_info;
  
  std::vector<uint64_t> active_base_addr;
  active_base_addr.resize(model.logical_mem_allocations_.size());
  for (size_t i = 0; i < model.logical_mem_allocations_.size(); i++) {
    active_base_addr.emplace_back(model.allocation_ids_to_active_base_addr_[i]);
  }
  EXPECT_EQ(memcpy_addr_async_task_info.UpdateHostArgs(active_base_addr, nullptr, 0), SUCCESS);
}

TEST_F(UtestMemcpyAddrAsyncTaskInfo, Distribute) {
  PisToArgs args;
  const PisToPersistentWorkspace persistant_workspace = {};
  IowAddrs iow_addrs;
  args[0].dev_addr = PtrToValue(malloc(1024));
  args[1].dev_addr = PtrToValue(malloc(1024));
  int64_t host_data1[2048] = {0};
  args[0].len = 2048;
  args[0].host_addr = host_data1;
  int64_t host_data2[2048] = {0};
  args[1].len = 2048;
  args[1].host_addr = host_data2;
  iow_addrs.input_logic_addrs = {{0x1a23, (uint64_t)ge::MemoryAppType::kMemoryTypeFix}};
  iow_addrs.output_logic_addrs = {{0xc212, (uint64_t)ge::MemoryAppType::kMemoryTypeFeatureMap}};

  DavinciModel model(0, nullptr);
  model.runtime_param_.logic_mem_base = 0x8003000;
  model.runtime_param_.logic_weight_base = 0x8008000;
  model.runtime_param_.logic_var_base = 0x800e000;
  model.runtime_param_.mem_size = 0x5000;
  model.runtime_param_.weight_size = 0x6000;
  model.runtime_param_.var_size = 0x1000;

  // GetOpByIndex src
  rtStream_t stream = nullptr;
  model.reusable_stream_allocator_ = ReusableStreamAllocator::Create(false);
  model.reusable_stream_allocator_->GetOrCreateRtStream(stream, 0, 0, 0);
  model.stream_list_.push_back(stream);
  model.op_list_[6] = CreateOpDesc("memcpyaddrasync", MEMCPYADDRASYNC);

  domi::TaskDef task_def;
  task_def.set_stream_id(0);
  domi::MemcpyAsyncDef *memcpy_async = task_def.mutable_memcpy_async();
  memcpy_async->set_dst(0x08008000);
  memcpy_async->set_dst_max(512);
  memcpy_async->set_src(0x08003000);
  memcpy_async->set_count(1);
  memcpy_async->set_kind(RT_MEMCPY_ADDR_DEVICE_TO_DEVICE);
  memcpy_async->set_op_index(6);

  model.logical_mem_allocations_.clear();
  MemAllocation not_change_mem_item = {0, 0U, UINT64_MAX,
                                      ge::MemAllocation::Type::ABSOLUTE, 0U};
  model.logical_mem_allocations_.emplace_back(not_change_mem_item);

  MemcpyAddrAsyncTaskInfo memcpy_addr_async_task_info;
  memcpy_addr_async_task_info.Init(task_def, &model, args, persistant_workspace, iow_addrs);

  auto ret = memcpy_addr_async_task_info.Distribute();
  EXPECT_EQ(ret, SUCCESS);
  task_def.clear_memcpy_async();
  free(ValueToPtr(args[0].dev_addr));
  free(ValueToPtr(args[1].dev_addr));
}

TEST_F(UtestMemcpyAddrAsyncTaskInfo, test_SetQosCfg) {
  MemcpyAddrAsyncTaskInfo memcpy_addr_async_task_info;
  const auto op_desc = CreateOpDesc("memcpyaddrasync", MEMCPYADDRASYNC);
  (void)AttrUtils::SetInt(op_desc, "_parallel_group_id", 1);

  g_qos_manager_stub_mock = "rtGetQosEnableStatus";

  // rtKernelLaunchWithFlag -> RT_ERROR_INVALID_VALUE
  EXPECT_EQ(memcpy_addr_async_task_info.SetQosCfg(op_desc), SUCCESS);
  EXPECT_EQ(memcpy_addr_async_task_info.qosCfg_, 0x0011);

  MemcpyAddrAsyncTaskInfo memcpy_addr_async_task_info1;
  (void)AttrUtils::SetInt(op_desc, "_parallel_group_id", 0xFFFFFFFE);
  EXPECT_EQ(memcpy_addr_async_task_info1.SetQosCfg(op_desc), FAILED);
}

}  // namespace ge
