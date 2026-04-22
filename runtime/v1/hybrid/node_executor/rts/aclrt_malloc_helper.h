#ifndef GE_ACLRT_MALLOC_HELPER_H
#define GE_ACLRT_MALLOC_HELPER_H

#include "acl/acl_rt.h"
#include "runtime/rt.h"

// Helper macro for aclrtMalloc with module ID, returns rtError_t
#define ACLRT_MALLOC_WITH_MODULE_ID(ptr, size, policy, module_id)                                                      \
  [&]() -> rtError_t {                                                                                                 \
    aclrtMallocAttribute _acl_malloc_attr;                                                                             \
    _acl_malloc_attr.attr = ACL_RT_MEM_ATTR_MODULE_ID;                                                                 \
    _acl_malloc_attr.value.moduleId = (module_id);                                                                     \
    aclrtMallocConfig _acl_malloc_cfg;                                                                                 \
    _acl_malloc_cfg.attrs = &_acl_malloc_attr;                                                                         \
    _acl_malloc_cfg.numAttrs = 1;                                                                                      \
    (ptr) = nullptr;                                                                                                   \
    const aclError _acl_ret = aclrtMallocWithCfg(&(ptr), (size), (policy), &_acl_malloc_cfg);                          \
    if (_acl_ret != ACL_SUCCESS) {                                                                                     \
      (ptr) = nullptr;                                                                                                 \
      return static_cast<rtError_t>(_acl_ret);                                                                         \
    }                                                                                                                  \
    return RT_ERROR_NONE;                                                                                              \
  }()

// Helper macro for aclrtMallocHost with module ID, returns rtError_t
#define ACLRT_MALLOC_HOST_WITH_MODULE_ID(ptr, size, module_id)                                                         \
  [&]() -> rtError_t {                                                                                                 \
    aclrtMallocAttribute _acl_malloc_attr;                                                                             \
    _acl_malloc_attr.attr = ACL_RT_MEM_ATTR_MODULE_ID;                                                                 \
    _acl_malloc_attr.value.moduleId = (module_id);                                                                     \
    aclrtMallocConfig _acl_malloc_cfg;                                                                                 \
    _acl_malloc_cfg.attrs = &_acl_malloc_attr;                                                                         \
    _acl_malloc_cfg.numAttrs = 1;                                                                                      \
    (ptr) = nullptr;                                                                                                   \
    const aclError _acl_ret = aclrtMallocHostWithCfg(&(ptr), (size), &_acl_malloc_cfg);                                \
    if (_acl_ret != ACL_SUCCESS) {                                                                                     \
      (ptr) = nullptr;                                                                                                 \
      return static_cast<rtError_t>(_acl_ret);                                                                         \
    }                                                                                                                  \
    return RT_ERROR_NONE;                                                                                              \
  }()

#endif  // GE_ACLRT_MALLOC_HELPER_H
