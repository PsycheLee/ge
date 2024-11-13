/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "graph/load/model_manager/heterogeneous_model_io_helper.h"
#include "exec_runtime/execution_runtime.h"
#include "framework/common/runtime_tensor_desc.h"
#include "common/utils/executor_utils.h"

namespace ge {
namespace {
constexpr size_t kNumBuffInfo = 2U;
constexpr size_t kDefaultThreadNum = 12U;
}

HeterogeneousModelIoHelper::HeterogeneousModelIoHelper(
    const std::vector<DeployQueueAttr> &input_queue_attrs,
    const std::vector<std::vector<DeployQueueAttr>> &broadcast_input_queue_attrs)
    : input_queue_attrs_(input_queue_attrs),
      broadcast_input_queue_attrs_(broadcast_input_queue_attrs) {}

Status HeterogeneousModelIoHelper::Initialize() {
  size_t thread_num = 0U;
  for (size_t i = 0; i < input_queue_attrs_.size(); ++i) {
    if ((broadcast_input_queue_attrs_.size() >= i + 1U) && broadcast_input_queue_attrs_[i].size() > 0U) {
      thread_num += broadcast_input_queue_attrs_[i].size();
    }
  }

  if (thread_num > 1U) {
    thread_num = thread_num > kDefaultThreadNum ? kDefaultThreadNum : thread_num;
    pool_ = MakeUnique<ThreadPool>("ge_dpl_ioeq", thread_num);
    GE_CHECK_NOTNULL(pool_);
    GELOGI("Create thread pool success, thread num = %zu.", thread_num);
  }

  const auto execution_runtime = ExecutionRuntime::GetInstance();
  GE_CHECK_NOTNULL(execution_runtime);
  exchange_service_ = &execution_runtime->GetExchangeService();
  GE_CHECK_NOTNULL(exchange_service_);
  return SUCCESS;
}

Status HeterogeneousModelIoHelper::ExecuteEnqueueTask(const EnqueueTask &enqueue_task,
                                                      const DeployQueueAttr &queue_attr,
                                                      std::vector<std::future<Status>> &fut_rets,
                                                      bool execute_parallel) {
  if (pool_ != nullptr && execute_parallel) {
    auto fut = pool_->commit(enqueue_task, queue_attr);
    fut_rets.emplace_back(std::move(fut));
  } else {
    return enqueue_task(queue_attr);
  }
  return SUCCESS;
}

Status HeterogeneousModelIoHelper::Feed(const std::map<size_t, size_t> &indexes,
                                        const std::vector<GeTensor> &inputs,
                                        const ExchangeService::ControlInfo &control_info) {
  std::map<size_t, std::vector<size_t>> input_idx_to_tensor_list_idx;
  Status ret = SUCCESS;
  {
    std::vector<std::future<Status>> fut_rets;
    // make sure all thread execute end
    GE_MAKE_GUARD(future_ret, ([&fut_rets, &ret]() {
      for (auto &fut : fut_rets) {
        auto fut_ret = fut.get();
        if (fut_ret != SUCCESS) {
          ret = fut_ret;
        }
      }
    }));

    for (const auto &it : indexes) {
      input_idx_to_tensor_list_idx[it.second].emplace_back(it.first);
    }
    for (const auto &it : input_idx_to_tensor_list_idx) {
      const auto &tensor_list_idx = it.second;
      const size_t i = it.first; // input index
      GE_CHK_BOOL_RET_STATUS((i < input_queue_attrs_.size()),
                            FAILED,
                            "idx must be less than input num, idx=%zu, "
                            "input queue attr size = %zu, broadcast input attr size = %zu.",
                            i, input_queue_attrs_.size(), broadcast_input_queue_attrs_.size());
      EnqueueTask enqueue_task = [this, &tensor_list_idx, &inputs, &control_info, i](
          const DeployQueueAttr &queue_attr) -> Status {
        for (const size_t tensor_index : tensor_list_idx) {
          const auto &input = inputs[tensor_index];
          std::vector<ExchangeService::BuffInfo> buffs(kNumBuffInfo); // tensor desc and data
          auto &data_buff = buffs.back();
          data_buff.addr = ValueToPtr(PtrToValue(input.GetData().GetData()));
          data_buff.len = input.GetData().GetSize();
          RuntimeTensorDesc runtime_tensor_desc{};
          GE_CHK_STATUS_RET(ExecutorUtils::FillRuntimeTensorDesc(input.GetTensorDesc(), runtime_tensor_desc, false),
                          "Failed to fill runtime tensor desc");
          runtime_tensor_desc.data_size = static_cast<uint64_t>(data_buff.len);
          buffs.front().len = sizeof(runtime_tensor_desc);
          buffs.front().addr = &runtime_tensor_desc;
          GE_CHK_STATUS_RET(exchange_service_->Enqueue(queue_attr.device_id, queue_attr.queue_id, buffs, control_info),
                            "Failed to enqueue input, queue id=%u", queue_attr.queue_id);
          GELOGI("Enqueue input[%zu] successfully, queue id=%u, size=%zu", i, queue_attr.queue_id, data_buff.len);
        }
        return SUCCESS;
      };
      if ((broadcast_input_queue_attrs_.size() >= i + 1U) && (!broadcast_input_queue_attrs_[i].empty())) {
        for (const auto &broadcast_input : broadcast_input_queue_attrs_[i]) {
          GE_CHK_STATUS_RET(ExecuteEnqueueTask(enqueue_task, broadcast_input, fut_rets, true),
                            "Failed to execute enqueue task, input index = %zu", i);
        }
      } else {
        GE_CHK_STATUS_RET(ExecuteEnqueueTask(enqueue_task, input_queue_attrs_[i], fut_rets),
                          "Failed to execute enqueue task, input index = %zu", i);
      }
    }
  }
  GE_CHK_STATUS(ret, "Failed to execute multi-thread enqueue task.");
  return ret;
}

Status HeterogeneousModelIoHelper::FeedRawData(const std::vector<RawData> &raw_data_list, const uint32_t index,
                                               const ExchangeService::ControlInfo &control_info) {
  std::map<size_t, std::vector<size_t>> input_idx_to_tensor_list_idx;
  Status ret = SUCCESS;
  {
    std::vector<std::future<Status>> fut_rets;
    // make sure all thread execute end
    GE_MAKE_GUARD(future_ret, ([&fut_rets, &ret]() {
      for (auto &fut : fut_rets) {
        auto fut_ret = fut.get();
        if (fut_ret != SUCCESS) {
          ret = fut_ret;
        }
      }
    }));
    GE_CHK_BOOL_RET_STATUS((index < input_queue_attrs_.size()), FAILED,
                           "idx must be less than input num, idx=%u, "
                           "input queue attr size = %zu, broadcast input attr size = %zu.",
                           index, input_queue_attrs_.size(), broadcast_input_queue_attrs_.size());
      EnqueueTask enqueue_task = [this, &control_info, &raw_data_list, index](
          const DeployQueueAttr &queue_attr) -> Status {
        std::vector<ExchangeService::BuffInfo> fusion_buffs;
        for (const auto raw_data : raw_data_list) {
          ExchangeService::BuffInfo buff_info = {.addr = const_cast<void *>(raw_data.addr),
                                                 .len = raw_data.len};
          fusion_buffs.push_back(buff_info);
        }
        GE_CHK_STATUS_RET(exchange_service_->Enqueue(queue_attr.device_id, queue_attr.queue_id,
            fusion_buffs, control_info), "Failed to enqueue input, queue id=%u", queue_attr.queue_id);
        GELOGI("Enqueue input[%u] successfully, queue id=%u, size=%zu",
               index, queue_attr.queue_id, fusion_buffs.size());
        return SUCCESS;
      };
      if ((index < broadcast_input_queue_attrs_.size()) && (!broadcast_input_queue_attrs_[index].empty())) {
        for (const auto &broadcast_input : broadcast_input_queue_attrs_[index]) {
          GE_CHK_STATUS_RET(ExecuteEnqueueTask(enqueue_task, broadcast_input, fut_rets, true),
                            "Failed to execute enqueue task, input index = %zu", index);
        }
      } else {
        GE_CHK_STATUS_RET(ExecuteEnqueueTask(enqueue_task, input_queue_attrs_[index], fut_rets),
                          "Failed to execute enqueue task, input index = %zu", index);
      }
  }
  GE_CHK_STATUS(ret, "Failed to execute multi-thread enqueue task.");
  return ret;
}
}  // namespace ge
