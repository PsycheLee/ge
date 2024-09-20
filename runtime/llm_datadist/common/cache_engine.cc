/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "runtime/rt.h"
#include "common/ge_common/debug/log.h"
#include "common/ge_common/scope_guard.h"
#include "common/thread_pool.h"
#include "common/blocking_queue.h"
#include "common/cache_engine.h"

namespace llm {
namespace {
constexpr size_t kMaxDimNum = 32U;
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
  size_t h2d_copy_time = 0UL;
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
      h2d_copy_time += std::chrono::duration_cast<std::chrono::microseconds>(copy_end - copy_start).count();
      const uintptr_t d2d_dst_addr = dst_addr + block_index.second * block_size;
      GE_CHK_BOOL_RET_STATUS(
          d2d_args_queue.Push(D2dArgs{hbm_addr, reinterpret_cast<void *>(d2d_dst_addr), block_size}, false), ge::FAILED,
          "d2d queue push args failed");
    }
  }
  StopSwapThread(hbm_buffers, d2d_args_queue, d2d_thread_run_flag, d2d_thread);
  GELOGI("[LlmPerf] h2d rtMemcpy cost time:%zu us, d2d rtMemcpyAsyncWithoutCheckKind cost time:%zu us", h2d_copy_time,
         status_info.second);
  GE_CHK_BOOL_RET_STATUS(status_info.first == RT_ERROR_NONE, ge::FAILED, "d2d memcpy failed");
  return ge::SUCCESS;
}

void FindContiguousBlockIndexPair(const std::vector<std::pair<int64_t, int64_t>> &block_mapping,
                                  std::vector<std::vector<std::pair<int64_t, int64_t>>> &result) {
  const auto start = std::chrono::steady_clock::now();
  if (block_mapping.empty()) {
    return;
  }
  std::vector<std::pair<int64_t, int64_t>> current_group;
  auto iter = block_mapping.begin();
  current_group.push_back(*iter);
  int64_t prev_key = iter->first;
  int64_t prev_value = iter->second;
  ++iter;

  while (iter != block_mapping.end()) {
    if ((iter->first == prev_key + 1) && (iter->second == prev_value + 1)) {
      current_group.push_back(*iter);
    } else {
      result.push_back(current_group);
      current_group.clear();
      current_group.push_back(*iter);
    }
    prev_key = iter->first;
    prev_value = iter->second;
    ++iter;
  }
  if (!current_group.empty()) {
    result.push_back(current_group);
  }
  const auto end = std::chrono::steady_clock::now();
  GELOGI("[LlmPerf] find contiguous block index pair cost time:%zu us",
          std::chrono::duration_cast<std::chrono::microseconds>(end - start).count());
}
}  // namespace

ge::Status CacheEngine::Allocate(const CacheDesc &cache_desc,
                                 const std::vector<CacheKey> &cache_keys,
                                 Cache &cache) {
  const auto cache_id = cache_id_gen_.fetch_add(1, std::memory_order::memory_order_relaxed);
  GE_CHECK_GE(cache_id, 1);  // actually not possible
  GE_CHK_BOOL_RET_STATUS(!cache_desc.shape.empty() && (cache_desc.shape.size() < kMaxDimNum),
                         ge::LLM_PARAM_INVALID,
                         "Invalid shape: %s, dim_num (%zu) must be in range [0, 33)",
                         ge::ToString(cache_desc.shape).c_str(), cache_desc.shape.size());
  cache.cache_id = cache_id;
  const auto ret = llm_flow_service_->Allocate(cache_desc, cache_keys, cache);
  GE_CHK_STATUS(ret, "[cache_id:%ld][Allocate] failed, num_tensors = %u, shape = %s, dtype = %d",
                cache_id, cache_desc.num_tensors, ge::ToString(cache_desc.shape).c_str(),
                static_cast<int32_t>(cache_desc.data_type));
  GE_CHK_STATUS_RET_NOLOG(ret);
  {
    std::lock_guard<std::mutex> lk(mu_);
    (void) cache_id_to_desc_.emplace(cache_id, cache_desc);
  }
  GELOGI("[cache_id:%ld][Allocate] success, num_tensors = %u, shape = %s",
         cache_id, cache_desc.num_tensors, ge::ToString(cache_desc.shape).c_str());
  return ge::SUCCESS;
}

ge::Status CacheEngine::Deallocate(int64_t cache_id) {
  std::lock_guard<std::mutex> lk(mu_);
  const auto it = cache_id_to_desc_.find(cache_id);
  GE_CHK_BOOL_RET_STATUS(it != cache_id_to_desc_.cend(),
                         ge::LLM_PARAM_INVALID,
                         "[cache_id:%ld][Deallocate] failed, cache_id not found", cache_id);
  const auto ret = llm_flow_service_->Deallocate(cache_id);
  GE_CHK_STATUS(ret, "[cache_id:%ld][Deallocate] failed", cache_id);
  GE_CHK_STATUS_RET_NOLOG(ret);
  (void) cache_id_to_desc_.erase(it);
  GELOGI("[cache_id:%ld][Deallocate] success", cache_id);
  return ge::SUCCESS;
}

ge::Status CacheEngine::RemoveCacheKey(const CacheKey &cache_key) {
  const auto ret = llm_flow_service_->RemoveCacheIndex(cache_key);
  GE_CHK_STATUS(ret, "[RemoveCacheKey] failed, cache_key = (%lu, %lu)",
                cache_key.req_id, cache_key.model_id);
  GE_CHK_STATUS_RET_NOLOG(ret);
  GELOGI("[Remove][Index] success, cache_key = (%lu, %lu)", cache_key.req_id, cache_key.model_id);
  return ge::SUCCESS;
}

ge::Status CacheEngine::PullCache(int64_t cache_id, const CacheKey &cache_key, const PullCacheParam &pull_cache_param) {
  uint32_t num_tensors;
  {
    std::lock_guard<std::mutex> lk(mu_);
    const auto it = cache_id_to_desc_.find(cache_id);
    GE_CHK_BOOL_RET_STATUS(it != cache_id_to_desc_.cend(),
                           ge::LLM_KV_CACHE_NOT_EXIST,
                           "[cache_id:%ld][Pull] failed, cache_id not found", cache_id);
    const auto batch_size = static_cast<uint32_t>(it->second.shape.front());
    GE_CHK_BOOL_RET_STATUS(pull_cache_param.batch_index < batch_size,
                           ge::LLM_PARAM_INVALID,
                           "[cache_id:%ld][Pull] failed, dst_batch_index (%d) out of range [0, %u)",
                           cache_id, pull_cache_param.batch_index, batch_size);
    num_tensors = it->second.num_tensors;
  }
  const auto ret = llm_flow_service_->PullCache(cache_id, cache_key, pull_cache_param, num_tensors);
  GE_CHK_STATUS(ret, "Request[%lu] [Pull] failed, cache_id = %ld, %s",
                cache_key.req_id, cache_id, LLMUtils::DebugString(cache_key).c_str());
  GE_CHK_STATUS_RET_NOLOG(ret);
  GELOGI("Request[%lu] [Pull] success, cache_id = %ld, %s",
         cache_key.req_id, cache_id, LLMUtils::DebugString(cache_key).c_str());
  return ge::SUCCESS;
}

ge::Status CacheEngine::CopyCache(const CopyCacheParam &copy_cache_param) {
  const auto src_batch_index = copy_cache_param.src_batch_index;
  const auto dst_batch_index = copy_cache_param.dst_batch_index;
  const auto src_id = copy_cache_param.src_cache_id;
  const auto dst_id = copy_cache_param.dst_cache_id;
  {
    std::lock_guard<std::mutex> lk(mu_);
    const auto it_src = cache_id_to_desc_.find(src_id);
    GE_CHK_BOOL_RET_STATUS(it_src != cache_id_to_desc_.cend(),
                           ge::LLM_PARAM_INVALID,
                           "[Copy][%ld->%ld] failed, src_cache_id not found", src_id, dst_id);
    const auto it_dst = cache_id_to_desc_.find(dst_id);
    GE_CHK_BOOL_RET_STATUS(it_dst != cache_id_to_desc_.cend(),
                           ge::LLM_PARAM_INVALID,
                           "[Copy][%ld->%ld] failed, dst_cache_id not found", src_id, dst_id);
    const auto &src_desc = it_src->second;
    const auto src_batch_size = static_cast<uint32_t>(src_desc.shape.front());
    GE_CHK_BOOL_RET_STATUS(src_batch_index < src_batch_size,
                           ge::LLM_PARAM_INVALID,
                           "[Copy][%ld->%ld] failed, src_batch_index (%d) out of range [0, %u)",
                           src_id, dst_id, src_batch_index, src_batch_size);
    const auto &dst_desc = it_dst->second;
    const auto dst_batch_size = static_cast<uint32_t>(dst_desc.shape.front());
    GE_CHK_BOOL_RET_STATUS(dst_batch_index < dst_batch_size,
                           ge::LLM_PARAM_INVALID,
                           "[Copy][%ld->%ld] failed, dst_batch_index (%d) out of range [0, %u)",
                           src_id, dst_id, dst_batch_index, dst_batch_size);
    GE_CHK_BOOL_RET_STATUS(src_desc.num_tensors == dst_desc.num_tensors,
                           ge::LLM_PARAM_INVALID,
                           "[Copy][%ld->%ld] failed, num_tensors mismatches, "
                           "src_tensor_num = %u, dst_tensor_num = %u",
                           src_id, dst_id, src_desc.num_tensors, dst_desc.num_tensors);
  }
  const auto ret = llm_flow_service_->CopyCache(copy_cache_param);
  GE_CHK_STATUS(ret, "Request[%s] [Copy][%ld->%ld] failed",
                copy_cache_param.req_id == UINT64_MAX ? "-1" : std::to_string(copy_cache_param.req_id).c_str(),
                copy_cache_param.src_cache_id,
                copy_cache_param.dst_cache_id);
  GE_CHK_STATUS_RET_NOLOG(ret);
  GELOGI("[Copy][%ld->%ld] success, dst_batch_index = %u", src_id, dst_id, dst_batch_index);
  return ge::SUCCESS;
}

ge::Status CacheEngine::GetCacheTensors(int64_t cache_id,
                                        std::vector<ge::Tensor> &outputs,
                                        int32_t tensor_index) {
  {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = cache_id_to_desc_.find(cache_id);
    GE_CHK_BOOL_RET_STATUS(it != cache_id_to_desc_.cend(),
                           ge::LLM_KV_CACHE_NOT_EXIST, "cache not exist, cache_id = %ld", cache_id);
    const auto &cache_desc = it->second;
    GE_CHK_BOOL_RET_STATUS(tensor_index < static_cast<int32_t>(cache_desc.num_tensors),
                           ge::LLM_PARAM_INVALID,
                           "[cache_id:%ld][GetTensor] failed, tensor_index (%d) out of range [0, %u)",
                           cache_id, tensor_index, cache_desc.num_tensors);
  }
  const auto ret = llm_flow_service_->GetCacheTensors(cache_id, outputs, tensor_index);
  GE_CHK_STATUS(ret, "[cache_id:%ld][GetTensor] failed", cache_id);
  GE_CHK_STATUS_RET_NOLOG(ret);
  return ge::SUCCESS;
}

ge::Status CacheEngine::SwapOutBlocks(const std::vector<uintptr_t> &src_addrs, const std::vector<uintptr_t> &dst_addrs,
                                      const uint64_t block_size,
                                      const std::vector<std::pair<int64_t, int64_t>> &block_mapping) {
  std::vector<std::vector<std::pair<int64_t, int64_t>>> ordered_block_mapping;
  FindContiguousBlockIndexPair(block_mapping, ordered_block_mapping);
  const auto start = std::chrono::steady_clock::now();
  ge::ThreadPool swap_out_pool(kHbmBufferNum);
  rtContext_t rt_context = nullptr;
  GE_CHK_RT_RET(rtCtxGetCurrent(&rt_context));
  std::vector<std::future<ge::Status>> rets;
  size_t rt_copy_time = 0UL;
  for (size_t i = 0U; i < src_addrs.size(); ++i) {
    auto src_addr = src_addrs[i];
    auto dst_addr = dst_addrs[i];
    std::future<ge::Status> f = swap_out_pool.commit([src_addr, dst_addr, &ordered_block_mapping, &block_size,
                                                      &rt_context, &rt_copy_time]() -> ge::Status {
      GE_CHK_RT_RET(rtCtxSetCurrent(rt_context));
      for (const auto &ordered_block : ordered_block_mapping) {
        const int64_t src_index = ordered_block.front().first;
        const int64_t dst_index = ordered_block.front().second;
        const bool is_contiguous =
            ((ordered_block.back().first - src_index) == static_cast<int64_t>(ordered_block.size() - 1)) &&
            ((ordered_block.back().second - dst_index) == static_cast<int64_t>(ordered_block.size() - 1));
        GE_CHK_BOOL_RET_STATUS(is_contiguous, ge::LLM_PARAM_INVALID, "contiguous block pair is error");
        const uint64_t copy_size = block_size * ordered_block.size();
        auto src = src_addr + src_index * block_size;
        auto dst = dst_addr + dst_index * block_size;
        GELOGI("Begin rtMemcpyEx, src index:%ld, dst index:%ld, copy size:%lu, contiguous block num:%lu", src_index,
               dst_index, copy_size, ordered_block.size());
        const auto copy_start = std::chrono::steady_clock::now();
        GE_CHK_RT_RET(rtMemcpyEx(reinterpret_cast<void *>(dst), copy_size, reinterpret_cast<void *>(src), copy_size,
                                 RT_MEMCPY_DEVICE_TO_HOST));
        const auto copy_end = std::chrono::steady_clock::now();
        rt_copy_time += std::chrono::duration_cast<std::chrono::microseconds>(copy_end - copy_start).count();
      }
      return ge::SUCCESS;
    });
    GE_CHK_BOOL_RET_STATUS(f.valid(), ge::FAILED, "commit blocks rtMemcpyEx task failed");
    rets.emplace_back(std::move(f));
  }
  for (size_t i = 0U; i < rets.size(); ++i) {
    GE_CHK_BOOL_RET_STATUS(rets[i].get() == ge::SUCCESS, ge::FAILED, "the %zuth blocks rtMemcpyEx failed", i);
  }
  const auto end = std::chrono::steady_clock::now();
  GELOGI("[LlmPerf] rtMemcpyEx cost time:%zu us, swap out blocks cost time:%zu us", rt_copy_time,
         std::chrono::duration_cast<std::chrono::microseconds>(end - start).count());
  return ge::SUCCESS;
}

ge::Status CacheEngine::SwapInBlocks(const std::vector<uintptr_t> &src_addrs, const std::vector<uintptr_t> &dst_addrs,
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

ge::Status CacheEngine::SwapBlocks(const Cache &src, const Cache &dst, const uint64_t block_size, const uint32_t type,
                                   const std::vector<std::pair<int64_t, int64_t>> &block_mapping) {
  const auto &src_addrs = src.per_device_tensor_addrs;
  const auto &dst_addrs = dst.per_device_tensor_addrs;
  GE_CHK_BOOL_RET_STATUS(((src_addrs.size() == 1) && (src_addrs.size() == dst_addrs.size())), ge::LLM_PARAM_INVALID,
                         "currently support kv cache in one device");
  GE_CHK_BOOL_RET_STATUS((src_addrs.front().size() == dst_addrs.front().size()), ge::LLM_PARAM_INVALID,
                         "src adrrs size:%zu not equal dst addrs size:%zu", src_addrs.front().size(),
                         dst_addrs.front().size());
  GELOGI("Begin swap blocks, cache num:%zu, swap block num:%zu", src_addrs.front().size(), block_mapping.size());
  GE_CHK_RT_RET(rtSetDevice(device_id_));
  GE_MAKE_GUARD(reset_device, [this]() { GE_CHK_RT(rtDeviceReset(device_id_)); });
  if (type == kSwapOut) {
    GE_CHK_STATUS_RET(SwapOutBlocks(src_addrs.front(), dst_addrs.front(), block_size, block_mapping),
                      "swap out blocks failed");
  } else {
    GE_CHK_STATUS_RET(SwapInBlocks(src_addrs.front(), dst_addrs.front(), block_size, block_mapping));
  }

  return ge::SUCCESS;
}
}  // namespace llm
