/**
* Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GE_ACLRT_MALLOC_HELPER_H
#define GE_ACLRT_MALLOC_HELPER_H

#include "acl/acl_rt.h"
#include "runtime/rt.h"

namespace ge {

// Convert rtMemType_t to aclrtMemMallocPolicy
// Note: rtMemType_t represents memory type (HBM/DDR/etc), while aclrtMemMallocPolicy
// combines both memory type (LOW/HIGH bandwidth) and page size policy.
// Since rtMemType_t doesn't contain page size policy info, we only map the memory type part.
// For P2P memory types, use P2P-specific policies.
inline aclrtMemMallocPolicy ConvertMemTypeToPolicy(rtMemType_t mem_type) {
  switch (mem_type) {
    // Low bandwidth memory (DDR)
    case RT_MEMORY_DDR:
    case RT_MEMORY_DDR_NC:
      return ACL_MEM_TYPE_LOW_BAND_WIDTH;

    // P2P DDR memory
    case RT_MEMORY_P2P_DDR:
      return ACL_MEM_MALLOC_HUGE_FIRST_P2P;

    // High bandwidth memory (HBM)
    case RT_MEMORY_HBM:
    case RT_MEMORY_DEFAULT:
    case RT_MEMORY_RDMA_HBM:
    case RT_MEMORY_SPM:
      return ACL_MEM_TYPE_HIGH_BAND_WIDTH;

    // P2P HBM memory
    case RT_MEMORY_P2P_HBM:
      return ACL_MEM_MALLOC_HUGE_FIRST_P2P;

    // Unsupported types - return default (HBM)
    // These should be handled separately:
    // - RT_MEMORY_TS: use aclrtMallocForTaskScheduler
    // - RT_MEMORY_SVM/RT_MEMORY_ATTACH_GLOBAL: use aclrtMemAllocManaged
    // - RT_MEMORY_HOST: use aclrtMallocHost
    // - RT_MEMORY_L1/RT_MEMORY_L2: cache memory, not supported
    case RT_MEMORY_L1:
    case RT_MEMORY_L2:
    case RT_MEMORY_HOST:
    case RT_MEMORY_SVM:
    case RT_MEMORY_ATTACH_GLOBAL:
    default:
      return ACL_MEM_TYPE_HIGH_BAND_WIDTH;
  }
}

// Helper inline function for device memory allocation (HBM/DDR/P2P)
inline aclError AclrtMallocDevice(void **ptr, size_t size, rtMemType_t mem_type, uint16_t module_id) {
  *ptr = nullptr;
  aclrtMallocAttribute attr;
  attr.attr = ACL_RT_MEM_ATTR_MODULE_ID;
  attr.value.moduleId = module_id;
  aclrtMallocConfig cfg;
  cfg.attrs = &attr;
  cfg.numAttrs = 1;

  const aclrtMemMallocPolicy policy = ConvertMemTypeToPolicy(mem_type);
  const aclError ret = aclrtMallocWithCfg(ptr, size, policy, &cfg);
  if (ret != ACL_SUCCESS) {
    *ptr = nullptr;
  }
  return ret;
}

// Helper inline function for Task Scheduler memory allocation
inline aclError AclrtMallocTs(void **ptr, size_t size, uint16_t module_id) {
  *ptr = nullptr;
  aclrtMallocAttribute attr;
  attr.attr = ACL_RT_MEM_ATTR_MODULE_ID;
  attr.value.moduleId = module_id;
  aclrtMallocConfig cfg;
  cfg.attrs = &attr;
  cfg.numAttrs = 1;
  const aclError ret = aclrtMallocForTaskScheduler(ptr, size, ACL_MEM_TYPE_HIGH_BAND_WIDTH, &cfg);
  if (ret != ACL_SUCCESS) {
    *ptr = nullptr;
  }
  return ret;
}

// Helper inline function for aclrtMalloc with module ID
// Dispatches to specific handlers based on mem_type
inline aclError AclrtMalloc(void **ptr, size_t size, rtMemType_t mem_type, uint16_t module_id) {
  switch (mem_type) {
    case RT_MEMORY_TS:
      return AclrtMallocTs(ptr, size, module_id);
    case RT_MEMORY_SVM:
    case RT_MEMORY_ATTACH_GLOBAL:
      *ptr = nullptr;
      return ACL_ERROR_INVALID_PARAM;
    default:
      return AclrtMallocDevice(ptr, size, mem_type, module_id);
  }
}

// Helper inline function for aclrtMallocHost with module ID
inline aclError AclrtMallocHost(void **ptr, size_t size, uint16_t module_id) {
  *ptr = nullptr;
  aclrtMallocAttribute attr;
  attr.attr = ACL_RT_MEM_ATTR_MODULE_ID;
  attr.value.moduleId = module_id;
  aclrtMallocConfig cfg;
  cfg.attrs = &attr;
  cfg.numAttrs = 1;
  const aclError ret = aclrtMallocHostWithCfg(ptr, size, &cfg);
  if (ret != ACL_SUCCESS) {
    *ptr = nullptr;
  }
  return ret;
}

// Helper inline function for aclrtMallocForTaskScheduler with module ID
inline aclError AclrtMallocForTaskScheduler(void **ptr, size_t size, aclrtMemMallocPolicy policy, uint16_t module_id) {
  *ptr = nullptr;
  aclrtMallocAttribute attr;
  attr.attr = ACL_RT_MEM_ATTR_MODULE_ID;
  attr.value.moduleId = module_id;
  aclrtMallocConfig cfg;
  cfg.attrs = &attr;
  cfg.numAttrs = 1;
  const aclError ret = aclrtMallocForTaskScheduler(ptr, size, policy, &cfg);
  if (ret != ACL_SUCCESS) {
    *ptr = nullptr;
  }
  return ret;
}

}  // namespace ge

#endif  // GE_ACLRT_MALLOC_HELPER_H
