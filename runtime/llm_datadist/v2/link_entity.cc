/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "link_entity.h"
#include "common/checker.h"
#include "common/llm_utils.h"
#include <mutex>

namespace llm {
namespace {
// hccl HcclCommInitClusterInfoMemConfig not support parallel call, so use mutex to protect it
std::mutex g_mutex_;
}

ge::Status LinkEntity::Initialize() {
  GE_CHK_STATUS_RET(CommEntity::Initialize(true, true), "Initialize comm entity failed.");
  GELOGI("HcclCommInitClusterInfoMemConfig begin, comm_name=%s, local rank_id=%u, rank_table=%s",
         entity_info_.comm_config.hcclCommName, entity_info_.local_rank_id, entity_info_.rank_table.c_str());
  {
    std::lock_guard<std::mutex> lock(g_mutex_);
    HcclResult ret = HcclAdapter::GetInstance().HcclCommInitClusterInfoMemConfig(entity_info_.rank_table.c_str(),
                                                                                 entity_info_.local_rank_id,
                                                                                 &entity_info_.comm_config,
                                                                                 &entity_info_.comm);
    GE_CHK_BOOL_RET_STATUS(ret == HcclResult::HCCL_SUCCESS, ge::LLM_LINK_FAILED,
                          "Call HcclCommInitClusterInfoMemConfig failed, ret:%d.", ret);
  }
  std::vector<void *> bind_handles;
  GE_DISMISSABLE_GUARD(fail_guard, ([this, &bind_handles]() {
    for (auto bind_handle : bind_handles) {
      (void) HcclAdapter::GetInstance().HcclCommUnbindMem(entity_info_.comm, bind_handle);
    }
    (void) HcclAdapter::GetInstance().HcclCommDestroy(entity_info_.comm);
  }));
  comm_ = entity_info_.comm;

  for (auto reg_handle : entity_info_.register_mem_handles) {
    HcclResult bind_ret = HcclAdapter::GetInstance().HcclCommBindMem(entity_info_.comm, reg_handle);
    GE_CHK_BOOL_RET_STATUS(bind_ret == HcclResult::HCCL_SUCCESS, ge::LLM_LINK_FAILED,
                          "Call HcclCommBindMem failed, ret:%d.", bind_ret);
    bind_handles.emplace_back(reg_handle);
  }

  HcclResult bind_ret = HcclAdapter::GetInstance().HcclCommBindMem(entity_info_.comm,
      cache_access_table_.GetSharedMemRegisterHandle());
  GE_CHK_BOOL_RET_STATUS(bind_ret == HcclResult::HCCL_SUCCESS, ge::LLM_LINK_FAILED,
                        "Call HcclCommBindMem failed, ret:%d.", bind_ret);
  bind_handles.emplace_back(cache_access_table_.GetSharedMemRegisterHandle());

  const auto start = std::chrono::steady_clock::now();
  HcclPrepareConfig prepareConfig{};
  HcclResult prepare_ret = HcclAdapter::GetInstance().HcclCommPrepare(entity_info_.comm, &prepareConfig,
                                                                      entity_info_.link_timeout);
  auto cost = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start).count();
  GE_CHK_BOOL_RET_STATUS(prepare_ret == HcclResult::HCCL_SUCCESS,
                         HcclUtils::ConvertHcclErrorCode(prepare_ret, ge::LLM_LINK_FAILED),
                        "Call HcclCommPrepare failed, ret:%d, cost:%ld ms.", prepare_ret, cost);
  GELOGI("HcclCommPrepare success, cost=%ld ms.", cost);

  // create stream
  rtStream_t stream = nullptr;
  GE_ASSERT_RT_OK(
      rtStreamCreateWithFlags(&stream, RT_STREAM_PRIORITY_DEFAULT, RT_STREAM_FAST_LAUNCH | RT_STREAM_FAST_SYNC));
  SetStream(stream);
  GE_DISMISS_GUARD(fail_guard);
  return ge::SUCCESS;
}

ge::Status LinkEntity::Finalize() {
  auto ret = ge::SUCCESS;
  if (GetStream() != nullptr) {
    rtError_t rt_ret = rtStreamAbort(GetStream());
    GELOGI("Call rtStreamAbort ret:%d.", ret);
    ret = rt_ret != RT_ERROR_NONE ? ge::LLM_UNLINK_FAILED : ret;
  }

  for (auto reg_handle : entity_info_.register_mem_handles) {
    auto hccl_ret = HcclAdapter::GetInstance().HcclCommUnbindMem(entity_info_.comm, reg_handle);
    ret = hccl_ret != HcclResult::HCCL_SUCCESS ? ge::LLM_UNLINK_FAILED : ret;
  }
  auto hccl_ret = HcclAdapter::GetInstance().HcclCommUnbindMem(entity_info_.comm,
      cache_access_table_.GetSharedMemRegisterHandle());
  ret = hccl_ret != HcclResult::HCCL_SUCCESS ? ge::LLM_UNLINK_FAILED : ret;
  hccl_ret = HcclAdapter::GetInstance().HcclCommDestroy(entity_info_.comm);
  ret = hccl_ret != HcclResult::HCCL_SUCCESS ? ge::LLM_UNLINK_FAILED : ret;
  if (GetStream() != nullptr) {
    rtError_t rt_ret = rtStreamDestroy(GetStream());
    GELOGI("Call rtStreamDestroy ret:%d.", ret);
    ret = rt_ret != RT_ERROR_NONE ? ge::LLM_UNLINK_FAILED : ret;
  }
  return ret;
}

const LinkEntityInfo &LinkEntity::GetEntityInfo() const {
  return entity_info_;
}
}  // namespace llm
