/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "graph/load/model_manager/va_pool_manager.h"

#include <algorithm>
#include "acl/acl_rt.h"
#include "framework/common/debug/ge_log.h"
#include "graph/utils/math_util.h"

namespace ge {

VaPoolManager::~VaPoolManager() { Release(); }

Status VaPoolManager::Init(uint32_t device_id, size_t built_in_total_len, size_t initial_pool_size) {
  if (segments_.empty()) {
    void *va_base = nullptr;
    aclError acl_ret = aclrtReserveMemAddress(&va_base, initial_pool_size, kDefaultAlignment, nullptr, 0U);
    if (acl_ret != ACL_SUCCESS) {
      GELOGE(FAILED, "[Call][aclrtReserveMemAddress] failed, size:%zu, ret:%d", initial_pool_size, acl_ret);
      return FAILED;
    }

    auto host_args = std::make_unique<uint8_t[]>(initial_pool_size);
    uint8_t *host_args_ptr = host_args.get();

    VaPoolSegment seg;
    seg.va_base = va_base;
    seg.va_size = initial_pool_size;
    seg.va_used_offset = built_in_total_len;
    seg.host_args = std::move(host_args);
    seg.host_args_ptr = host_args_ptr;
    seg.host_args_size = initial_pool_size;
    seg.host_used_offset = built_in_total_len;
    seg.physical_mem = nullptr;
    seg.bound = false;

    segments_.push_back(std::move(seg));
    device_id_ = device_id;
    GELOGI("VaPoolManager Init success, device_id:%u, va_base:%p, pool_size:%zu, built_in_offset:%zu",
           device_id, va_base, initial_pool_size, built_in_total_len);
  }
  return SUCCESS;
}

VaPoolManager::AllocationResult VaPoolManager::Allocate(size_t size) {
  if (segments_.empty()) {
    GELOGE(FAILED, "[Check][State] VaPoolManager not initialized");
    return AllocationResult{nullptr, nullptr};
  }

  size_t aligned_size = size;
  Status ret = MathUtil::AlignUp(aligned_size, kDefaultAlignment);
  if (ret != SUCCESS) {
    GELOGE(FAILED, "[AlignUp][Size] failed, size:%zu", size);
    return AllocationResult{nullptr, nullptr};
  }

  VaPoolSegment &cur_seg = segments_.back();
  if (cur_seg.va_used_offset + aligned_size > cur_seg.va_size) {
    Status expand_ret = ExpandWithNewSegment(aligned_size);
    if (expand_ret != SUCCESS) {
      GELOGE(FAILED, "[Expand][Segment] failed, min_size:%zu", aligned_size);
      return AllocationResult{nullptr, nullptr};
    }
    cur_seg = segments_.back();
  }

  void *va_ptr = static_cast<uint8_t *>(cur_seg.va_base) + cur_seg.va_used_offset;
  void *host_addr = cur_seg.host_args_ptr + cur_seg.host_used_offset;

  cur_seg.va_used_offset += aligned_size;
  cur_seg.host_used_offset += aligned_size;

  GELOGI("VaPoolManager Allocate success, size:%zu, va_ptr:%p, host_addr:%p, segment_idx:%zu",
         size, va_ptr, host_addr, segments_.size() - 1U);
  return AllocationResult{va_ptr, host_addr};
}

VaPoolManager::SegDefaultInfo VaPoolManager::GetDefaultSegInfo() {
  if (segments_.empty()) {
    GELOGE(FAILED, "[Check][State] VaPoolManager not initialized");
    return SegDefaultInfo{nullptr, 0U};
  }

  VaPoolSegment &seg = segments_.front();
  SegDefaultInfo info;
  info.host_args = std::move(seg.host_args);
  info.va_base = reinterpret_cast<uint64_t>(seg.va_base);
  seg.host_args_ptr = nullptr;
  GELOGI("VaPoolManager GetDefaultSegInfo, va_base:0x%lx", info.va_base);
  return info;
}

size_t VaPoolManager::GetSegDefaultUsedOffset() const {
  if (segments_.empty()) {
    return 0U;
  }
  return segments_.front().va_used_offset;
}

Status VaPoolManager::ExpandWithNewSegment(size_t min_size) {
  size_t new_seg_size = std::max(min_size * 2U, 16UL * 1024UL * 1024UL);

  void *new_va_base = nullptr;
  aclError acl_ret = aclrtReserveMemAddress(&new_va_base, new_seg_size, kDefaultAlignment, nullptr, 0U);
  if (acl_ret != ACL_SUCCESS) {
    GELOGE(FAILED, "[Call][aclrtReserveMemAddress] expand failed, size:%zu, ret:%d", new_seg_size, acl_ret);
    return FAILED;
  }

  auto new_host_args = std::make_unique<uint8_t[]>(new_seg_size);
  uint8_t *new_host_args_ptr = new_host_args.get();

  VaPoolSegment new_seg;
  new_seg.va_base = new_va_base;
  new_seg.va_size = new_seg_size;
  new_seg.va_used_offset = 0U;
  new_seg.host_args = std::move(new_host_args);
  new_seg.host_args_ptr = new_host_args_ptr;
  new_seg.host_args_size = new_seg_size;
  new_seg.host_used_offset = 0U;
  new_seg.physical_mem = nullptr;
  new_seg.bound = false;

  segments_.push_back(std::move(new_seg));
  GELOGI("VaPoolManager ExpandWithNewSegment success, new_seg_size:%zu, new_va_base:%p, segment_idx:%zu",
         new_seg_size, new_va_base, segments_.size() - 1U);
  return SUCCESS;
}

Status VaPoolManager::BindAllPhysicalMemory() {
  for (size_t idx = 0U; idx < segments_.size(); idx++) {
    VaPoolSegment &seg = segments_[idx];
    if (seg.bound) {
      continue;
    }

    aclrtPhysicalMemProp prop = {};
    prop.handleType = ACL_MEM_HANDLE_TYPE_NONE;
    prop.memoryType = ACL_MEMORY_TYPE_HBM;
    prop.location.type = ACL_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = static_cast<int32_t>(device_id_);
    prop.flags = 0U;

    size_t actual_used = seg.va_used_offset;
    if (actual_used == 0U) {
      GELOGI("Segment %zu has no used memory, skip binding", idx);
      continue;
    }

    aclError acl_ret = aclrtMallocPhysical(&seg.physical_mem, actual_used, &prop, 0U);
    if (acl_ret != ACL_SUCCESS) {
      GELOGE(FAILED, "[Call][aclrtMallocPhysical] failed, segment:%zu, size:%zu, ret:%d", idx, actual_used, acl_ret);
      return FAILED;
    }

    acl_ret = aclrtMapMem(seg.va_base, actual_used, 0U, seg.physical_mem, 0U);
    if (acl_ret != ACL_SUCCESS) {
      GELOGE(FAILED, "[Call][aclrtMapMem] failed, segment:%zu, va_base:%p, size:%zu, ret:%d",
             idx, seg.va_base, actual_used, acl_ret);
      aclrtFreePhysical(seg.physical_mem);
      seg.physical_mem = nullptr;
      return FAILED;
    }

    seg.bound = true;
    GELOGI("VaPoolManager BindAllPhysicalMemory success, segment:%zu, va_base:%p, size:%zu, device_id:%u",
           idx, seg.va_base, actual_used, device_id_);
  }
  return SUCCESS;
}

Status VaPoolManager::H2DExtendedSegments(void *stream) {
  if (segments_.size() <= 1U) {
    return SUCCESS;
  }

  for (size_t idx = 1U; idx < segments_.size(); idx++) {
    VaPoolSegment &seg = segments_[idx];
    if (seg.va_used_offset == 0U) {
      continue;
    }

    aclError acl_ret = aclrtMemcpyAsync(seg.va_base, seg.va_used_offset,
                                        seg.host_args_ptr, seg.va_used_offset,
                                        ACL_MEMCPY_HOST_TO_DEVICE,
                                        static_cast<aclrtStream>(stream));
    if (acl_ret != ACL_SUCCESS) {
      GELOGE(FAILED, "[Call][aclrtMemcpyAsync] H2D failed, segment:%zu, size:%zu, ret:%d",
             idx, seg.va_used_offset, acl_ret);
      return FAILED;
    }
    GELOGI("VaPoolManager H2DExtendedSegments success, segment:%zu, size:%zu", idx, seg.va_used_offset);
  }
  return SUCCESS;
}

void VaPoolManager::Release() {
  for (size_t idx = 0U; idx < segments_.size(); idx++) {
    VaPoolSegment &seg = segments_[idx];

    if (seg.bound && (seg.physical_mem != nullptr)) {
      aclError acl_ret = aclrtUnmapMem(seg.va_base);
      if (acl_ret != ACL_SUCCESS) {
        GELOGW("[Call][aclrtUnmapMem] failed, segment:%zu, va_base:%p, ret:%d", idx, seg.va_base, acl_ret);
      }

      acl_ret = aclrtFreePhysical(seg.physical_mem);
      if (acl_ret != ACL_SUCCESS) {
        GELOGW("[Call][aclrtFreePhysical] failed, segment:%zu, ret:%d", idx, acl_ret);
      }
      seg.physical_mem = nullptr;
      seg.bound = false;
    }

    if (seg.va_base != nullptr) {
      aclError acl_ret = aclrtReleaseMemAddress(seg.va_base);
      if (acl_ret != ACL_SUCCESS) {
        GELOGW("[Call][aclrtReleaseMemAddress] failed, segment:%zu, va_base:%p, ret:%d", idx, seg.va_base, acl_ret);
      }
      seg.va_base = nullptr;
    }

    seg.host_args.reset();
    seg.host_args_ptr = nullptr;
    GELOGI("VaPoolManager Release segment:%zu done", idx);
  }
  segments_.clear();
  device_id_ = 0U;
}

}  // namespace ge