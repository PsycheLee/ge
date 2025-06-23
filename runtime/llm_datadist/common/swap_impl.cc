/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "swap_impl.h"
#include "common/thread_pool.h"
#include "common/blocking_queue.h"
#include "common/ge_common/debug/log.h"
#include "base/common/compile_profiling/ge_call_wrapper.h"

namespace llm {
namespace {
constexpr int32_t kSwapIn = 0;
constexpr int32_t kSwapOut = 1;
constexpr int32_t kHbmBufferNum = 4;
constexpr int32_t kDefaultTimeout = 1;
constexpr uint32_t kDefaultMaxQueueSize = 10240U;
struct D2dArgs {
  void *src_addr;
  void *dst_addr;
  uint64_t block_size;
};

void D2dMemcpyThread(const rtContext_t &rt_context, const std::atomic_bool &d2d_thread_run_flag,
                     ge::BlockingQueue<D2dArgs> &d2d_args_queue, ge::BlockingQueue<void *> &hbm_buffers,
                     std::pair<std::atomic_int32_t, size_t> &status_info) {
  SET_THREAD_NAME(pthread_self(), "ge_llm_swap");
  auto &ret = status_info.first;
  ret = rtCtxSetCurrent(rt_context);
  if (ret != RT_ERROR_NONE) {
    GELOGE(ge::FAILED, "rtCtxSetCurrent failed");
    return;
  }
  rtStream_t swap_in_stream = nullptr;
  ret = rtStreamCreate(&swap_in_stream, static_cast<int32_t>(RT_STREAM_PRIORITY_DEFAULT));
  if (ret != RT_ERROR_NONE) {
    GELOGE(ge::FAILED, "rtStreamCreate failed");
    return;
  }
  GE_MAKE_GUARD(destroy_stream, [&swap_in_stream]() { GE_CHK_RT(rtStreamDestroy(swap_in_stream)); });
  while (true) {
    if (!d2d_thread_run_flag && d2d_args_queue.Size() == 0) {
      break;
    }
    D2dArgs d2d_args;
    if (!d2d_args_queue.Pop(d2d_args)) {
      continue;
    }
    GELOGI("Begin rtMemcpyAsyncWithoutCheckKind, block size:%lu", d2d_args.block_size);
    const auto copy_start = std::chrono::steady_clock::now();
    ret = rtMemcpyAsyncWithoutCheckKind(d2d_args.dst_addr, d2d_args.block_size, d2d_args.src_addr, d2d_args.block_size,
                                        RT_MEMCPY_DEVICE_TO_DEVICE, swap_in_stream);
    if (ret != RT_ERROR_NONE) {
      GELOGE(ge::FAILED, "rtMemcpyAsyncWithoutCheckKind failed");
      return;
    }
    ret = rtStreamSynchronize(swap_in_stream);
    if (ret != RT_ERROR_NONE) {
      GELOGE(ge::FAILED, "rtStreamSynchronize failed");
      return;
    }
    const auto copy_end = std::chrono::steady_clock::now();
    status_info.second += std::chrono::duration_cast<std::chrono::microseconds>(copy_end - copy_start).count();
    (void)hbm_buffers.Push(d2d_args.src_addr);
  }
}

void StopSwapThread(ge::BlockingQueue<void *> &hbm_buffers, ge::BlockingQueue<D2dArgs> &d2d_args_queue,
                    std::atomic_bool &d2d_thread_run_flag, std::thread &d2d_thread) {
  d2d_thread_run_flag = false;
  if (d2d_thread.joinable()) {
    d2d_thread.join();
  }
  hbm_buffers.Stop();
  d2d_args_queue.Stop();
}

ge::Status AllCachesH2dCopy(const std::vector<uintptr_t> &src_addrs, const std::vector<uintptr_t> &dst_addrs,
                            const uint64_t block_size, const std::vector<std::pair<int64_t, int64_t>> &block_mapping,
                            ge::BlockingQueue<void *> &hbm_buffers) {
  rtContext_t rt_context = nullptr;
  GE_CHK_RT_RET(rtCtxGetCurrent(&rt_context));
  std::pair<std::atomic_int32_t, size_t> status_info{RT_ERROR_NONE, 0UL};
  std::atomic_bool d2d_thread_run_flag(true);
  ge::BlockingQueue<D2dArgs> d2d_args_queue(kDefaultMaxQueueSize);
  std::thread d2d_thread = std::thread(D2dMemcpyThread, rt_context, std::ref(d2d_thread_run_flag),
                                       std::ref(d2d_args_queue), std::ref(hbm_buffers), std::ref(status_info));
  GE_MAKE_GUARD(stop_thread, ([&d2d_thread_run_flag, &d2d_thread, &hbm_buffers, &d2d_args_queue]() {
                  StopSwapThread(hbm_buffers, d2d_args_queue, d2d_thread_run_flag, d2d_thread);
                }));
  std::queue<std::pair<int64_t, int64_t>> block_indices;
  for (const auto &src_to_dst : block_mapping) {
    block_indices.push(src_to_dst);
  }
  std::atomic<size_t> h2d_copy_time{0UL};
  for (size_t i = 0U; i < src_addrs.size(); ++i) {
    auto src_addr = src_addrs[i];
    auto dst_addr = dst_addrs[i];
    std::queue<std::pair<int64_t, int64_t>> tmp_block_indices(block_indices);
    while (true) {
      if (tmp_block_indices.empty() || (status_info.first != RT_ERROR_NONE)) {
        break;
      }
      void *hbm_addr = nullptr;
      if (!hbm_buffers.Pop(hbm_addr, kDefaultTimeout)) {
        continue;
      }
      const auto &block_index = tmp_block_indices.front();
      tmp_block_indices.pop();
      const uintptr_t src = src_addr + block_index.first * block_size;
      GELOGI("Begin rtMemcpy, src_index:%ld, dst_index:%ld", block_index.first, block_index.second);
      const auto copy_start = std::chrono::steady_clock::now();
      GE_CHK_RT_RET(
          rtMemcpy(hbm_addr, block_size, reinterpret_cast<void *>(src), block_size, RT_MEMCPY_HOST_TO_DEVICE));
      const auto copy_end = std::chrono::steady_clock::now();
      const auto cost = std::chrono::duration_cast<std::chrono::microseconds>(copy_end - copy_start).count();;
      h2d_copy_time.fetch_add(cost, std::memory_order_relaxed);
      const uintptr_t d2d_dst_addr = dst_addr + block_index.second * block_size;
      GE_CHK_BOOL_RET_STATUS(
          d2d_args_queue.Push(D2dArgs{hbm_addr, reinterpret_cast<void *>(d2d_dst_addr), block_size}, false), ge::FAILED,
          "d2d queue push args failed");
    }
  }
  StopSwapThread(hbm_buffers, d2d_args_queue, d2d_thread_run_flag, d2d_thread);
  GELOGI("[LlmPerf] h2d rtMemcpy cost time:%zu us, d2d rtMemcpyAsyncWithoutCheckKind cost time:%zu us",
         h2d_copy_time.load(), status_info.second);
  GE_CHK_BOOL_RET_STATUS(status_info.first == RT_ERROR_NONE, ge::FAILED, "d2d memcpy failed");
  return ge::SUCCESS;
}
}  // namespace

ge::Status SwapImpl::SwapBlocks(const std::vector<uintptr_t> &src_addrs, const std::vector<uintptr_t> &dst_addrs,
                                const uint64_t block_size,
                                const std::vector<std::pair<int64_t, int64_t>> &block_mapping,
                                const CopyInfo &copy_info) {
  std::vector<std::vector<std::pair<int64_t, int64_t>>> ordered_block_mapping;
  GE_CHK_STATUS_RET(LLMUtils::FindContiguousBlockIndexPair(block_mapping, ordered_block_mapping));
  const auto start = std::chrono::steady_clock::now();
  ge::ThreadPool swap_out_pool("ge_llm_swap", kHbmBufferNum, false);
  rtContext_t rt_context = nullptr;
  GE_CHK_RT_RET(rtCtxGetCurrent(&rt_context));
  std::vector<std::future<ge::Status>> rets;
  std::atomic<size_t> rt_copy_time{0UL};
  for (size_t i = 0U; i < src_addrs.size(); ++i) {
    auto src_addr = src_addrs[i];
    auto dst_addr = dst_addrs[i];
    std::future<ge::Status> f = swap_out_pool.commit([src_addr, dst_addr, &ordered_block_mapping, &block_size,
                                                      &rt_context, &rt_copy_time, &copy_info]() -> ge::Status {
      GE_CHK_RT_RET(rtCtxSetCurrent(rt_context));
      for (const auto &ordered_block : ordered_block_mapping) {
        const int64_t src_index = ordered_block.front().first;
        const int64_t dst_index = ordered_block.front().second;
        const uint64_t copy_size = block_size * ordered_block.size();
        auto src = src_addr + src_index * block_size;
        auto dst = dst_addr + dst_index * block_size;
        GELOGI("Begin mem copy, src index:%ld, dst index:%ld, copy size:%lu, contiguous block num:%lu", src_index,
               dst_index, copy_size, ordered_block.size());
        const auto copy_start = std::chrono::steady_clock::now();
        if (copy_info.copy_type == CopyType::kMemcpyEx) {
          GE_CHK_RT_RET(rtMemcpyEx(reinterpret_cast<void *>(dst), copy_size, reinterpret_cast<void *>(src), copy_size,
                                   copy_info.copy_kind));
        } else {
          GE_CHK_RT_RET(rtMemcpy(reinterpret_cast<void *>(dst), copy_size, reinterpret_cast<void *>(src), copy_size,
                                 copy_info.copy_kind));
        }
        const auto copy_end = std::chrono::steady_clock::now();
        const auto cost = std::chrono::duration_cast<std::chrono::microseconds>(copy_end - copy_start).count();
        rt_copy_time.fetch_add(cost, std::memory_order_relaxed);
      }
      return ge::SUCCESS;
    });
    GE_CHK_BOOL_RET_STATUS(f.valid(), ge::FAILED, "commit blocks rtMemcpyEx task failed");
    rets.emplace_back(std::move(f));
  }
  for (size_t i = 0U; i < rets.size(); ++i) {
    GE_CHK_BOOL_RET_STATUS(rets[i].get() == ge::SUCCESS, ge::FAILED, "the %zuth blocks mem copy failed", i);
  }
  const auto end = std::chrono::steady_clock::now();
  GELOGI("[LlmPerf] mem copy cost time:%zu us, copy kind:%d, swap blocks cost time:%zu us", rt_copy_time.load(),
         copy_info.copy_kind, std::chrono::duration_cast<std::chrono::microseconds>(end - start).count());
  return ge::SUCCESS;
}

ge::Status SwapImpl::SwapInBlocks(const std::vector<uintptr_t> &src_addrs, const std::vector<uintptr_t> &dst_addrs,
                                  const uint64_t block_size,
                                  const std::vector<std::pair<int64_t, int64_t>> &block_mapping) {
  const auto start = std::chrono::steady_clock::now();
  ge::BlockingQueue<void *> hbm_buffers;
  rtError_t ret = RT_ERROR_NONE;
  std::vector<void *> need_freed_buffers;
  for (int32_t i = 0; i < kHbmBufferNum; ++i) {
    void *addr = nullptr;
    ret = rtMalloc(&addr, block_size, RT_MEMORY_HBM, GE_MODULE_NAME_U16);
    if (ret != RT_ERROR_NONE) {
      GELOGE(ge::FAILED, "rtMalloc failed");
      break;
    }
    need_freed_buffers.emplace_back(addr);
    (void)hbm_buffers.Push(addr);
  }
  const auto malloc_end = std::chrono::steady_clock::now();
  GELOGI("Malloc hbm buffer success, num:%d, per buffer size:%lu", need_freed_buffers.size(), block_size);
  GE_MAKE_GUARD(free_buffers, [&need_freed_buffers]() {
    for (const auto &buffer : need_freed_buffers) {
      (void)rtFree(buffer);
    }
  });
  GE_CHK_BOOL_RET_STATUS(ret == RT_ERROR_NONE, ge::LLM_DEVICE_OUT_OF_MEMORY, "rtMalloc hbm buffer failed");
  GE_CHK_STATUS_RET(AllCachesH2dCopy(src_addrs, dst_addrs, block_size, block_mapping, hbm_buffers),
                    "h2d memcpy failed");
  const auto end = std::chrono::steady_clock::now();
  GELOGI("[LlmPerf] malloc hbm buffer cost time:%zu us, swap in blocks cost time:%zu us",
         std::chrono::duration_cast<std::chrono::microseconds>(malloc_end - start).count(),
         std::chrono::duration_cast<std::chrono::microseconds>(end - malloc_end).count());
  return ge::SUCCESS;
}

ge::Status SwapImpl::SwapOutBlocks(const std::vector<uintptr_t> &src_addrs, const std::vector<uintptr_t> &dst_addrs,
                                   const uint64_t block_size,
                                   const std::vector<std::pair<int64_t, int64_t>> &block_mapping) {
  return SwapBlocks(src_addrs, dst_addrs, block_size, block_mapping,
                    CopyInfo{CopyType::kMemcpyEx, RT_MEMCPY_DEVICE_TO_HOST});
}

ge::Status SwapImpl::SwapBlocks(const Cache &src, const Cache &dst, const uint64_t block_size, const uint32_t type,
                                const std::vector<std::pair<int64_t, int64_t>> &block_mapping,
                                size_t device_index) const {
  // validate per_device_tensor_addrs has device_index size before in llm_datadist.cc.
  const auto &src_addrs = src.per_device_tensor_addrs;
  const auto &dst_addrs = dst.per_device_tensor_addrs;
  GE_CHK_BOOL_RET_STATUS((src_addrs[device_index].size() == dst_addrs[device_index].size()), ge::LLM_PARAM_INVALID,
                         "src adrrs size:%zu not equal dst addrs size:%zu", src_addrs[device_index].size(),
                         dst_addrs[device_index].size());
  GELOGI("Begin swap blocks, cache num:%zu, swap block num:%zu", src_addrs.front().size(), block_mapping.size());
  GE_CHK_RT_RET(rtSetDevice(device_id_));
  GE_MAKE_GUARD(reset_device, [this]() { GE_CHK_RT(rtDeviceReset(device_id_)); });
  if (type == kSwapOut) {
    GE_CHK_STATUS_RET(SwapOutBlocks(src_addrs[device_index], dst_addrs[device_index], block_size, block_mapping),
                      "swap out blocks failed");
  } else {
    GE_CHK_STATUS_RET(SwapInBlocks(src_addrs[device_index], dst_addrs[device_index], block_size, block_mapping));
  }
  return ge::SUCCESS;
}

ge::Status SwapImpl::SwapBlocksV2(const Cache &src, const Cache &dst, const uint64_t block_size, const uint32_t type,
                                  const std::vector<std::pair<int64_t, int64_t>> &block_mapping) const {
  GE_CHK_STATUS_RET(CheckParam(src, dst), "check param failed");
  const auto &src_addrs = src.per_device_tensor_addrs;
  const auto &dst_addrs = dst.per_device_tensor_addrs;
  GELOGI("Begin swap blocks, cache num:%zu, swap block num:%zu, swap type:%u", src_addrs.front().size(),
         block_mapping.size(), type);
  GE_CHK_RT_RET(rtSetDevice(device_id_));
  GE_MAKE_GUARD(reset_device, [this]() { GE_CHK_RT(rtDeviceReset(device_id_)); });
  rtMemcpyKind_t kind = (type == kSwapOut) ? RT_MEMCPY_DEVICE_TO_HOST : RT_MEMCPY_HOST_TO_DEVICE;
  GE_CHK_STATUS_RET(
      SwapBlocks(src_addrs.front(), dst_addrs.front(), block_size, block_mapping, CopyInfo{CopyType::kMemcpy, kind}),
      "swap blocks failed, kind:%d", kind);
  GELOGI("swap blocks success, kind:%d", kind);
  return ge::SUCCESS;
}

ge::Status SwapImpl::CheckParam(const Cache &src, const Cache &dst) {
  const auto &src_addrs = src.per_device_tensor_addrs;
  const auto &dst_addrs = dst.per_device_tensor_addrs;
  GE_CHK_BOOL_RET_STATUS(((src_addrs.size() == 1) && (src_addrs.size() == dst_addrs.size())), ge::LLM_PARAM_INVALID,
                         "currently support kv cache in one device");
  GE_CHK_BOOL_RET_STATUS((src_addrs.front().size() == dst_addrs.front().size()), ge::LLM_PARAM_INVALID,
                         "src adrrs size:%zu not equal dst addrs size:%zu", src_addrs.front().size(),
                         dst_addrs.front().size());
  return ge::SUCCESS;
}
}  // namespace llm
