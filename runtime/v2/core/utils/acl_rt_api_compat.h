/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef AIR_CXX_RUNTIME_V2_CORE_UTILS_ACL_RT_API_COMPAT_H_
#define AIR_CXX_RUNTIME_V2_CORE_UTILS_ACL_RT_API_COMPAT_H_

#include <dlfcn.h>
#include "acl/acl_rt.h"
#include "runtime/rt.h"
#include "rts/rts_stream.h"

namespace ge {
namespace aclrtcompat {
namespace detail {
using AclrtSetStreamResLimitFn = aclError (*)(aclrtStream, aclrtDevResLimitType, uint32_t);
using AclrtUseStreamResInCurrentThreadFn = aclError (*)(aclrtStream);
using AclrtUnuseStreamResInCurrentThreadFn = aclError (*)(aclrtStream);
using AclrtStreamGetIdFn = aclError (*)(aclrtStream, int32_t *);

template <typename FuncType>
inline FuncType LoadSymbol(const char *symbol_name) {
  return reinterpret_cast<FuncType>(dlsym(RTLD_DEFAULT, symbol_name));
}

struct OptionalAclRtApis {
  AclrtSetStreamResLimitFn set_stream_res_limit = nullptr;
  AclrtUseStreamResInCurrentThreadFn use_stream_res_in_current_thread = nullptr;
  AclrtUnuseStreamResInCurrentThreadFn unuse_stream_res_in_current_thread = nullptr;
  AclrtStreamGetIdFn stream_get_id = nullptr;
};

inline const OptionalAclRtApis &GetOptionalAclRtApis() {
  static const OptionalAclRtApis apis = {
      LoadSymbol<AclrtSetStreamResLimitFn>("aclrtSetStreamResLimit"),
      LoadSymbol<AclrtUseStreamResInCurrentThreadFn>("aclrtUseStreamResInCurrentThread"),
      LoadSymbol<AclrtUnuseStreamResInCurrentThreadFn>("aclrtUnuseStreamResInCurrentThread"),
      LoadSymbol<AclrtStreamGetIdFn>("aclrtStreamGetId")};
  return apis;
}
}  // namespace detail

inline rtError_t SetStreamResLimit(const aclrtStream stream, const aclrtDevResLimitType type, const uint32_t value) {
  const auto &apis = detail::GetOptionalAclRtApis();
  if (apis.set_stream_res_limit != nullptr) {
    return static_cast<rtError_t>(apis.set_stream_res_limit(stream, type, value));
  }
  return rtsSetStreamResLimit(reinterpret_cast<rtStream_t>(stream), static_cast<rtDevResLimitType_t>(type), value);
}

inline rtError_t UseStreamResInCurrentThread(const aclrtStream stream) {
  const auto &apis = detail::GetOptionalAclRtApis();
  if (apis.use_stream_res_in_current_thread != nullptr) {
    return static_cast<rtError_t>(apis.use_stream_res_in_current_thread(stream));
  }
  return rtsUseStreamResInCurrentThread(reinterpret_cast<rtStream_t>(stream));
}

inline rtError_t UnuseStreamResInCurrentThread(const aclrtStream stream) {
  const auto &apis = detail::GetOptionalAclRtApis();
  if (apis.unuse_stream_res_in_current_thread != nullptr) {
    return static_cast<rtError_t>(apis.unuse_stream_res_in_current_thread(stream));
  }
  return RT_ERROR_NONE;
}

inline rtError_t StreamGetId(const aclrtStream stream, int32_t *stream_id) {
  const auto &apis = detail::GetOptionalAclRtApis();
  if (apis.stream_get_id != nullptr) {
    return static_cast<rtError_t>(apis.stream_get_id(stream, stream_id));
  }
  return rtsStreamGetId(reinterpret_cast<rtStream_t>(stream), stream_id);
}
}  // namespace aclrtcompat
}  // namespace ge

#endif  // AIR_CXX_RUNTIME_V2_CORE_UTILS_ACL_RT_API_COMPAT_H_
