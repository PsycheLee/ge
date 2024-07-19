/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "graph/load/model_manager/task_info/rts/memcpy_addr_async_task_info.h"

#include "runtime/mem.h"
#include "graph/load/model_manager/davinci_model.h"
#include "graph/load/model_manager/model_utils.h"
#include "exec_runtime/execution_runtime.h"
#include "lib_qos_manager.h"
#include "common/runtime_api_wrapper.h"

namespace {
constexpr uint32_t kAlignedBytes = 64U;
constexpr uint32_t kStarsSdmaSqeSize = 16U;
}

namespace ge {
Status MemcpyAddrAsyncTaskInfo::ParseTaskRunParam(const domi::TaskDef &task_def, DavinciModel *const davinci_model,
                                                  TaskRunParam &task_run_param) {
  GE_CHECK_NOTNULL(davinci_model);

  uint8_t *src = nullptr;
  uint8_t *dst = nullptr;
  uint64_t src_mem_type = kFixMemType;
  uint64_t dst_mem_type = kFixMemType;
  const auto &memcpy_async = task_def.memcpy_async();
  const RuntimeParam &rts_param = davinci_model->GetRuntimeParam();
  auto ret = ModelUtils::GetRtAddress(rts_param, static_cast<uintptr_t>(memcpy_async.src()), src, src_mem_type);
  if (ret != SUCCESS) {
    return ret;
  }

  ret = ModelUtils::GetRtAddress(rts_param, static_cast<uintptr_t>(memcpy_async.dst()), dst, dst_mem_type);
  if (ret != SUCCESS) {
    return ret;
  }

  task_run_param.parsed_input_addrs.push_back({PtrToValue(src), src_mem_type, true, {0U}});
  task_run_param.parsed_output_addrs.push_back({PtrToValue(dst), dst_mem_type, true, {0U}});

  constexpr uint64_t args_size = sizeof(rtMemcpyAddrInfo) + kAlignedBytes;
  const uint32_t args_mem_type = rtGetTsMemType(MEM_REQUEST_FEATURE_DEFAULT, static_cast<uint32_t>(args_size));
  pls_ = ((args_mem_type & RT_MEMORY_TS) == 0U)
      ? ArgsPlacement::kArgsPlacementHbm : ArgsPlacement::kArgsPlacementTs;
  GELOGI("args mem type:%u, args size:%lu, args placement:%d", args_mem_type, args_size, pls_);
  task_run_param.args_descs.push_back({static_cast<int64_t>(args_size), pls_});

  return SUCCESS;
}

Status MemcpyAddrAsyncTaskInfo::Init(const domi::TaskDef &task_def, DavinciModel *const davinci_model,
                                     const PisToArgs &args, const PisToPersistentWorkspace &persistent_workspace,
                                     const IowAddrs &iow_addrs) {
  GELOGI("MemcpyAddrAsyncTaskInfo Init Start");
  (void)persistent_workspace;
  GE_CHECK_NOTNULL(davinci_model);
  davinci_model_ = davinci_model;
  GE_CHK_STATUS_RET_NOLOG(SetStream(task_def.stream_id(), davinci_model_->GetStreamList()));

  const auto &memcpy_async = task_def.memcpy_async();
  op_index_ = memcpy_async.op_index();
  count_ = memcpy_async.count();
  kind_ = memcpy_async.kind();
  dst_max_ = memcpy_async.dst_max();

  const OpDescPtr op_desc = davinci_model_->GetOpByIndex(op_index_);
  if (op_desc == nullptr) {
    REPORT_INNER_ERROR("E19999", "Can't get op_desc from davinci_model by index:%u", memcpy_async.op_index());
    GELOGE(INTERNAL_ERROR, "[Get][Op] Task op index:%u out of range", memcpy_async.op_index());
    return INTERNAL_ERROR;
  }

  GE_ASSERT_SUCCESS(SetArgsAlignProc(args, op_desc));

  GE_ASSERT_TRUE((!(iow_addrs.input_logic_addrs.empty())),
                 "[Check][Param] Op:%s, input logic addr list is empty.", op_desc->GetName().c_str());
  GE_ASSERT_TRUE((!(iow_addrs.output_logic_addrs.empty())),
                 "[Check][Param] Op:%s, output logic addr list is empty.", op_desc->GetName().c_str());

  GE_CHK_STATUS_RET(SetIoAddrs(iow_addrs), "[Set][Addrs] failed, op:%s", op_desc->GetName().c_str());

  GELOGI("MemcpyAddrAsyncTaskInfo, op %s, logic[0x%lx, 0x%lx], src:%p, dst:%p, max:%lu, count:%lu, args:%p",
         op_desc->GetName().c_str(), memcpy_async.src(), memcpy_async.dst(), src_, dst_, dst_max_, count_,
         device_args_align_);

  // aicpu scheduler cannot access TS memory, and cannot modify address
  const std::vector<void *> io_addrs{src_, dst_};
  const bool loading_by_helper_executor = ExecutionRuntime::IsInHeterogeneousExecutor();
  if (loading_by_helper_executor && ((args_mem_type_ & RT_MEMORY_TS) != 0U)) {
    GE_ASSERT_SUCCESS(davinci_model_->DisableZeroCopy(src_));
    GE_ASSERT_SUCCESS(davinci_model_->DisableZeroCopy(dst_));
  } else {
    const auto addrs = VPtrToValue(io_addrs);
    constexpr uint64_t offset = offsetof(rtMemcpyAddrInfo, src);
    davinci_model_->SetZeroCopyAddr(op_desc, addrs, io_addrs.data(),
                                    static_cast<uintptr_t>(PtrToValue(device_args_align_) + offset),
                                    sizeof(rtMemcpyAddrInfo) - offset, 0U, {});
  }

  GE_CHK_STATUS_RET(SetQosCfg(op_desc), "[Set][SetQosCfg] Fail for op:%s(%s)",
                    op_desc->GetName().c_str(), op_desc->GetType().c_str());
  GE_ASSERT_SUCCESS(args_io_addrs_updater_.Init(davinci_model_->GetLogicalMemAllocation(), io_addrs_,
                    io_addr_mem_types_, {op_desc->GetName(), op_desc->GetType()}),
                    "args io addrs updater init failed.");
  return SUCCESS;
}

/*
*  args format:
*    sizeof(rtMemcpyAddrInfo)=32B             kAlignedBytes=64B
*  |-------------------------------|----------------------------------------------------|
*
*  |---------------------|-resv0-|-resv0-|-resv0-|-resv0-|----src---|----dst---|--------|
*
*  |-----------------------args_io_align_offset----------|
*  ^--args_ailgn_offset--^                               ^
*  |                     |                               |
*  host/dev           args_alingn_                     args_io_alingn_
*  args base
*
*/
Status MemcpyAddrAsyncTaskInfo::SetArgsAlignProc(const PisToArgs &args, const std::shared_ptr<OpDesc> &op_desc) {
  constexpr uint64_t args_size = sizeof(rtMemcpyAddrInfo) + kAlignedBytes;
  args_mem_type_ = rtGetTsMemType(MEM_REQUEST_FEATURE_DEFAULT, static_cast<uint32_t>(args_size));
  const auto args_placement = ((args_mem_type_ & RT_MEMORY_TS) == 0U)
      ? ArgsPlacement::kArgsPlacementHbm : ArgsPlacement::kArgsPlacementTs;

  GELOGI("args mem type:%u, args placement:%d, args_size:%lu", args_mem_type_, args_placement, args_size);
  GE_ASSERT_TRUE((args[static_cast<size_t>(args_placement)].dev_addr != 0U),
                 "[Check][Param] Op:%s, args_placement:%d, dev addr is nullptr.",
                 op_desc->GetName().c_str(), args_placement);
  args_ = PtrToPtr<void, uint8_t>(ValueToPtr(args[static_cast<size_t>(args_placement)].dev_addr));
  device_args_align_ = ValueToPtr(((PtrToValue(args_) / kAlignedBytes) + 1U) * kAlignedBytes);
  args_align_offset_ = PtrToValue(device_args_align_) - PtrToValue(args_);
  args_io_align_offset_ = args_align_offset_ + static_cast<uint64_t>(kStarsSdmaSqeSize);

  const void *host_args = args[static_cast<size_t>(args_placement)].host_addr;
  host_args_align_ = ValueToPtr(PtrToValue(host_args) + args_align_offset_);

  GELOGI("args_align_offset:%lu, args_io_align_offset:%lu", args_align_offset_, args_io_align_offset_);
  return SUCCESS;
}

Status MemcpyAddrAsyncTaskInfo::UpdateHostArgs(const std::vector<uint64_t> &active_mem_base_addr,
                                               void *const host_args, const size_t host_args_max_len) {
  const Status ret = args_io_addrs_updater_.SetArgIoAddrs(
      active_mem_base_addr, ValueToPtr(PtrToValue(host_args) + args_io_align_offset_),
      host_args_max_len - static_cast<size_t>(args_io_align_offset_));
  GE_ASSERT_SUCCESS(ret, "args io addrs updater set args io addrs failed.");
  GELOGI("MemcpyAddrAsyncTaskInfo::UpdateArgs success.");
  return SUCCESS;
}

Status MemcpyAddrAsyncTaskInfo::GetTaskArgsRefreshInfos(std::vector<TaskArgsRefreshInfo> &infos) {
  args_io_addrs_updater_.GenArgsRefreshInfos(infos, static_cast<uint64_t>(args_io_align_offset_), pls_);
  return SUCCESS;
}

Status MemcpyAddrAsyncTaskInfo::Distribute() {
  const OpDescPtr op_desc = davinci_model_->GetOpByIndex(op_index_);
  GE_CHECK_NOTNULL(op_desc, " op_index: %u", op_index_);
  GELOGI("MemcpyAddrAsyncTaskInfo Distribute Start, op %s, dst_max:%lu, count:%lu, kind:%u",
         op_desc->GetName().c_str(), dst_max_, count_, kind_);
  SetTaskTag(op_desc->GetName().c_str());

  const auto rt_ret = rtMemcpyAsyncPtr(device_args_align_, dst_max_, count_, static_cast<rtMemcpyKind_t>(kind_),
                                       stream_, qosCfg_);
  if (rt_ret != RT_ERROR_NONE) {
    REPORT_CALL_ERROR("E19999", "Call rtMemcpyAsyncWithCfg failed, size:%" PRIu64 ",ret:0x%X", dst_max_, rt_ret);
    GELOGE(RT_FAILED, "[Call][rtMemcpyAsyncWithCfg] failed, size:%lu, ret:0x%X", dst_max_, rt_ret);
    return RT_ERROR_TO_GE_STATUS(rt_ret);
  }

  GE_CHK_RT_RET(rtMemcpy(host_args_align_, kStarsSdmaSqeSize, device_args_align_, kStarsSdmaSqeSize,
                         RT_MEMCPY_DEVICE_TO_HOST));
  return SUCCESS;
}

Status MemcpyAddrAsyncTaskInfo::SetIoAddrs(const IowAddrs &iow_addrs) {
  src_ = ValueToPtr(iow_addrs.input_logic_addrs[0U].logic_addr);
  io_addrs_.emplace_back(iow_addrs.input_logic_addrs[0U].logic_addr);

  uint64_t src_mem_type = iow_addrs.input_logic_addrs[0U].memory_type;
  io_addr_mem_types_.emplace_back(src_mem_type);

  dst_ = ValueToPtr(iow_addrs.output_logic_addrs[0U].logic_addr);
  io_addrs_.emplace_back(iow_addrs.output_logic_addrs[0U].logic_addr);

  uint64_t dst_mem_type = iow_addrs.output_logic_addrs[0U].memory_type;
  io_addr_mem_types_.emplace_back(dst_mem_type);

  return SUCCESS;
}

Status MemcpyAddrAsyncTaskInfo::SetQosCfg(const std::shared_ptr<OpDesc> &op_desc) {
  GE_CHECK_NOTNULL(op_desc);
  bool qos_is_enable = false;
  QosErrorCode qos_ret = RT_GET_QOS_ENABLE_STATUS(&qos_is_enable);
  if ((qos_ret == QosErrorCode::QOS_SUCCESS) && qos_is_enable) {
    QosConfig info = {};
    int32_t device_id = 0;
    GE_CHK_RT_RET(rtGetDevice(&device_id));
    uint32_t parallel_group_id = static_cast<uint32_t>(QosStreamGroupId::STREAM_DEFAULT_GROUP_ID);
    (void)AttrUtils::GetInt(op_desc, ATTR_NAME_PARALLEL_GROUP_ID, parallel_group_id);
    GE_ASSERT_TRUE(ModelUtils::CheckOpParallelGroupIdValid(parallel_group_id, op_desc));
    qos_ret = RT_GET_QOS_CONFIG(parallel_group_id, device_id, &info);
    if ((qos_ret != QosErrorCode::QOS_SUCCESS) && (qos_ret != QosErrorCode::QOS_NULL_FUNC)) {
      REPORT_INNER_ERROR("E19999", "MemcpyAddrAsync call rtGetQosConfig fail, group id:0x%x, deviceid:%d, ret:%d",
                         parallel_group_id, device_id, static_cast<int32_t>(qos_ret));
      GELOGE(INTERNAL_ERROR, "MemcpyAddrAsync call rtGetQosConfig fail, group id:0x%x, deviceid:%d, ret:%d",
             parallel_group_id, device_id, static_cast<int32_t>(qos_ret));
      return FAILED;
    }
    GELOGI("Memcpy addr async set qoscfg, opname:%s, group id:0x%x, qos:%u, mpamid:%u",
           op_desc->GetName().c_str(), parallel_group_id, info.qos, info.mpamId);
    qosCfg_ = static_cast<uint32_t>(
      (static_cast<uint32_t>(info.qos) & 0XFU) | ((static_cast<uint32_t>(info.mpamId) & 0xFFU) << 4U));
  }
  return SUCCESS;
}

int64_t MemcpyAddrAsyncTaskInfo::ParseOpIndex(const domi::TaskDef &task_def) const {
  const domi::MemcpyAsyncDef &memcpy_async = task_def.memcpy_async();
  return static_cast<int64_t>(memcpy_async.op_index());
}

REGISTER_TASK_INFO(RT_MODEL_TASK_MEMCPY_ADDR_ASYNC, MemcpyAddrAsyncTaskInfo);
}  // namespace ge
