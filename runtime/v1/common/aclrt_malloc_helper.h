#ifndef GE_ACLRT_MALLOC_HELPER_H
#define GE_ACLRT_MALLOC_HELPER_H

#include "acl/acl_rt.h"

namespace ge {

// Convert rtMemType_t to aclrtMemMallocPolicy
inline aclrtMemMallocPolicy ConvertMemTypeToPolicy(rtMemType_t mem_type) {
  switch (mem_type) {
    case RT_MEMORY_DDR:
    case RT_MEMORY_DDR_NC:
      return ACL_MEM_TYPE_LOW_BAND_WIDTH;
    case RT_MEMORY_HBM:
    case RT_MEMORY_DEFAULT:
    default:
      return ACL_MEM_TYPE_HIGH_BAND_WIDTH;
  }
}

// Helper inline function for aclrtMalloc with module ID
// Accepts original rtMemType_t and converts internally
inline rtError_t AclrtMalloc(void **ptr, size_t size, rtMemType_t mem_type, uint16_t module_id) {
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
    return static_cast<rtError_t>(ret);
  }
  return RT_ERROR_NONE;
}

// Helper inline function for aclrtMallocHost with module ID
inline rtError_t AclrtMallocHost(void **ptr, size_t size, uint16_t module_id) {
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
    return static_cast<rtError_t>(ret);
  }
  return RT_ERROR_NONE;
}

// Helper inline function for aclrtMallocForTaskScheduler with module ID
inline aclError AclrtMallocForTaskScheduler(void **ptr, size_t size, rtMemType_t mem_type, uint16_t module_id) {
  *ptr = nullptr;
  aclrtMallocAttribute attr;
  attr.attr = ACL_RT_MEM_ATTR_MODULE_ID;
  attr.value.moduleId = module_id;
  aclrtMallocConfig cfg;
  cfg.attrs = &attr;
  cfg.numAttrs = 1;
  const aclrtMemMallocPolicy policy = ConvertMemTypeToPolicy(mem_type);
  const aclError ret = aclrtMallocForTaskScheduler(ptr, size, policy, &cfg);
  if (ret != ACL_SUCCESS) {
    *ptr = nullptr;
    return ret;
  }
  return ACL_SUCCESS;
}

}  // namespace ge

#endif  // GE_ACLRT_MALLOC_HELPER_H
