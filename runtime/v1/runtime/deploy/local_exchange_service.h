/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef EXECUTOR_RUNTIME_DEPLOY_LOCAL_EXCHANGE_SERVICE_H_
#define EXECUTOR_RUNTIME_DEPLOY_LOCAL_EXCHANGE_SERVICE_H_

#include <mutex>
#include <set>
#include "runtime/base.h"
#include "exec_runtime/deploy/exchange_service.h"

namespace ge {
class LocalExchangeService : public ExchangeService {
 public:
  Status CreateQueue(const int32_t device_id,
                     const std::string &name,
                     const MemQueueAttr &mem_queue_attr,
                     uint32_t &queue_id) override;
  Status DestroyQueue(const int32_t device_id, const uint32_t queue_id) override;
  Status Enqueue(const int32_t device_id, const uint32_t queue_id, const void *const data,
                 const size_t size, const ControlInfo &control_info) override;
  Status Enqueue(int32_t device_id, uint32_t queue_id, size_t size, rtMbufPtr_t m_buf,
                 const ControlInfo &control_info) override;
  Status Enqueue(const int32_t device_id, const uint32_t queue_id, const size_t size,
                 const FillFunc &fill_func, const ControlInfo &control_info) override;
  Status Enqueue(const int32_t device_id, const uint32_t queue_id, const std::vector<BuffInfo> &buffs,
                 const ControlInfo &control_info) override;
  Status EnqueueMbuf(int32_t device_id, uint32_t queue_id, rtMbufPtr_t m_buf, int32_t timeout) override;
  Status Peek(const int32_t device_id, const uint32_t queue_id, size_t &size) override;
  Status Dequeue(const int32_t device_id, const uint32_t queue_id, void *const data, const size_t size,
                 ControlInfo &control_info) override;
  Status DequeueMbufTensor(const int32_t device_id, const uint32_t queue_id, std::shared_ptr<AlignedPtr> &aligned_ptr,
                           const size_t size, ControlInfo &control_info) override;
  Status DequeueTensor(const int32_t device_id, const uint32_t queue_id, GeTensor &tensor,
                       ControlInfo &control_info) override;
  Status DequeueMbuf(int32_t device_id, uint32_t queue_id, rtMbufPtr_t *m_buf, int32_t timeout) override;
  void ResetQueueInfo(const int32_t device_id, const uint32_t queue_id) override;

  using ExchangeService::CreateQueue;
 private:
  Status EnsureInitialized(const int32_t device_id);
  Status DequeueBuf(const int32_t device_id, const uint32_t queue_id, void *const data, const size_t size) const;
  std::mutex mu_;
  std::set<int32_t> initialized_devices_;
};
}  // namespace ge

#endif  // EXECUTOR_RUNTIME_DEPLOY_LOCAL_EXCHANGE_SERVICE_H_
