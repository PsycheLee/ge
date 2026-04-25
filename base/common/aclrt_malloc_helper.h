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
#include <unordered_map>

namespace ge {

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

// Handler for standard device memory (HBM/DDR/P2P)
inline aclError HandleDevice(void **ptr, size_t size, uint16_t module_id, aclrtMemMallocPolicy policy) {
  aclrtMallocAttribute attr;
  attr.attr = ACL_RT_MEM_ATTR_MODULE_ID;
  attr.value.moduleId = module_id;
  aclrtMallocConfig cfg;
  cfg.attrs = &attr;
  cfg.numAttrs = 1;
  const aclError ret = aclrtMallocWithCfg(ptr, size, policy, &cfg);
  if (ret != ACL_SUCCESS) {
    *ptr = nullptr;
  }
  return ret;
}

// Handler for Task Scheduler memory
inline aclError HandleTs(void **ptr, size_t size, uint16_t module_id, aclrtMemMallocPolicy) {
  return AclrtMallocForTaskScheduler(ptr, size, ACL_MEM_TYPE_HIGH_BAND_WIDTH, module_id);
}

// Handler for SVM memory
inline aclError HandleSvm(void **ptr, size_t size, uint16_t, aclrtMemMallocPolicy) {
  return aclrtMemAllocManaged(ptr, size, ACL_RT_MEM_ATTACH_GLOBAL);
}

// Handler for Host memory
inline aclError HandleHost(void **ptr, size_t size, uint16_t module_id, aclrtMemMallocPolicy) {
  return AclrtMallocHost(ptr, size, module_id);
}

// Table-driven mapping for memory types
struct MemTypeInfo {
    aclrtMemMallocPolicy policy;
    aclError (*handler)(void**, size_t, uint16_t, aclrtMemMallocPolicy);
};

// Helper inline function for aclrtMalloc with module ID
// Uses hash map for efficient dispatch
inline aclError AclrtMalloc(void **ptr, size_t size, rtMemType_t mem_type, uint16_t module_id) {
  *ptr = nullptr;
  
  // Note: Duplicate values (e.g., RT_MEMORY_TS_4G == RT_MEMORY_TS) are handled by using the primary key.
  static const std::unordered_map<rtMemType_t, MemTypeInfo> kMemTypeMap = {
      // TS types (0x40U)
      {RT_MEMORY_TS, {ACL_MEM_TYPE_HIGH_BAND_WIDTH, HandleTs}},
      
      // SVM types (0x90U)
      {RT_MEMORY_SVM, {ACL_MEM_TYPE_HIGH_BAND_WIDTH, HandleSvm}},
      
      // Host types
      {RT_MEMORY_HOST, {ACL_MEM_TYPE_HIGH_BAND_WIDTH, HandleHost}},
      
      // Device types (HBM/Default)
      {RT_MEMORY_HBM, {ACL_MEM_TYPE_HIGH_BAND_WIDTH, HandleDevice}},
      {RT_MEMORY_DEFAULT, {ACL_MEM_TYPE_HIGH_BAND_WIDTH, HandleDevice}},
      {RT_MEMORY_RDMA_HBM, {ACL_MEM_TYPE_HIGH_BAND_WIDTH, HandleDevice}},
      {RT_MEMORY_SPM, {ACL_MEM_TYPE_HIGH_BAND_WIDTH, HandleDevice}},
      
      // Device types (P2P HBM)
      {RT_MEMORY_P2P_HBM, {ACL_MEM_MALLOC_HUGE_FIRST_P2P, HandleDevice}},
      
      // Device types (DDR)
      {RT_MEMORY_DDR, {ACL_MEM_TYPE_LOW_BAND_WIDTH, HandleDevice}},
      {RT_MEMORY_DDR_NC, {ACL_MEM_TYPE_LOW_BAND_WIDTH, HandleDevice}},
      
      // Device types (P2P DDR)
      {RT_MEMORY_P2P_DDR, {ACL_MEM_MALLOC_HUGE_FIRST_P2P, HandleDevice}},
  };

  auto it = kMemTypeMap.find(mem_type);
  if (it != kMemTypeMap.end()) {
    return it->second.handler(ptr, size, module_id, it->second.policy);
  }
  
  // Default fallback for unknown types
  return HandleDevice(ptr, size, module_id, ACL_MEM_TYPE_HIGH_BAND_WIDTH);
}

// Helper to lookup policy
inline aclrtMemMallocPolicy ConvertMemTypeToPolicy(rtMemType_t mem_type) {
  static const std::unordered_map<rtMemType_t, aclrtMemMallocPolicy> kPolicyMap = {
      {RT_MEMORY_TS, ACL_MEM_TYPE_HIGH_BAND_WIDTH},
      {RT_MEMORY_SVM, ACL_MEM_TYPE_HIGH_BAND_WIDTH},
      {RT_MEMORY_HOST, ACL_MEM_TYPE_HIGH_BAND_WIDTH},
      {RT_MEMORY_HBM, ACL_MEM_TYPE_HIGH_BAND_WIDTH},
      {RT_MEMORY_DEFAULT, ACL_MEM_TYPE_HIGH_BAND_WIDTH},
      {RT_MEMORY_RDMA_HBM, ACL_MEM_TYPE_HIGH_BAND_WIDTH},
      {RT_MEMORY_SPM, ACL_MEM_TYPE_HIGH_BAND_WIDTH},
      {RT_MEMORY_P2P_HBM, ACL_MEM_MALLOC_HUGE_FIRST_P2P},
      {RT_MEMORY_DDR, ACL_MEM_TYPE_LOW_BAND_WIDTH},
      {RT_MEMORY_DDR_NC, ACL_MEM_TYPE_LOW_BAND_WIDTH},
      {RT_MEMORY_P2P_DDR, ACL_MEM_MALLOC_HUGE_FIRST_P2P},
  };

  auto it = kPolicyMap.find(mem_type);
  if (it != kPolicyMap.end()) {
    return it->second;
  }
  return ACL_MEM_TYPE_HIGH_BAND_WIDTH;
}

}  // namespace ge

#endif  // GE_ACLRT_MALLOC_HELPER_H
