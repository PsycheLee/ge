/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You can not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "exe_graph/runtime/eager_op_execution_context.h"

#include <cstring>
#include "acl/acl_rt.h"
#include "framework/common/debug/ge_log.h"

namespace ge {
class VaPoolManager;
}

namespace gert {

rtStream EagerOpExecutionContext::GetStream() const {
  auto *stream_ptr = GetInputPointer<void>(static_cast<size_t>(AdditionalInputIndex::kStream));
  return stream_ptr != nullptr ? *stream_ptr : nullptr;
}

ge::VaPoolManager *EagerOpExecutionContext::GetVaPoolManager() const {
  auto *va_pool_ptr = GetInputPointer<ge::VaPoolManager>(static_cast<size_t>(AdditionalInputIndex::kVaPoolManager));
  return va_pool_ptr != nullptr ? *va_pool_ptr : nullptr;
}

ge::graphStatus EagerOpExecutionContext::LaunchKernel(aclrtFuncHandle func, uint32_t block_dim,
                                                        AnnotatedKernelArgs &args) {
  if (func == nullptr) {
    GELOGE(ge::FAILED, "[Check][Param] func handle is null");
    return ge::FAILED;
  }

  size_t buf_size = args.GetBufferSize();
  const void *buf = args.GetBuffer();
  if (buf == nullptr || buf_size == 0U) {
    GELOGE(ge::FAILED, "[Check][Param] args buffer is null or size is 0");
    return ge::FAILED;
  }

  auto *va_pool_manager = GetVaPoolManager();
  rtStream stream = GetStream();

  if (va_pool_manager != nullptr) {
    auto alloc_result = va_pool_manager->Allocate(buf_size);
    if (alloc_result.host_addr == nullptr || alloc_result.va_ptr == nullptr) {
      GELOGE(ge::FAILED, "[Allocate][VA] failed, size:%zu", buf_size);
      return ge::FAILED;
    }

    std::memcpy(alloc_result.host_addr, buf, buf_size);

    size_t slot_count = 0U;
    const auto *slot_descs = args.GetSlotDescs(slot_count);
    GELOGI("LaunchKernel with AnnotatedKernelArgs, size:%zu, slots:%zu, va_ptr:%p",
           buf_size, slot_count, alloc_result.va_ptr);

    aclError acl_ret = aclrtLaunchKernelWithConfig(func, block_dim, alloc_result.va_ptr, buf_size, nullptr,
                                                    static_cast<aclrtStream>(stream));
    if (acl_ret != ACL_SUCCESS) {
      GELOGE(ge::FAILED, "[Call][aclrtLaunchKernelWithConfig] failed, ret:%d", acl_ret);
      return ge::FAILED;
    }
    return ge::SUCCESS;
  } else {
    void *device_buf = nullptr;
    aclError acl_ret = aclrtMalloc(&device_buf, buf_size, ACL_MEM_MALLOC_HUGE_FIRST);
    if (acl_ret != ACL_SUCCESS || device_buf == nullptr) {
      GELOGE(ge::FAILED, "[Call][aclrtMalloc] failed, size:%zu, ret:%d", buf_size, acl_ret);
      return ge::FAILED;
    }

    acl_ret = aclrtMemcpy(device_buf, buf_size, buf, buf_size, ACL_MEMCPY_HOST_TO_DEVICE);
    if (acl_ret != ACL_SUCCESS) {
      aclrtFree(device_buf);
      GELOGE(ge::FAILED, "[Call][aclrtMemcpy] failed, ret:%d", acl_ret);
      return ge::FAILED;
    }

    acl_ret = aclrtLaunchKernelWithConfig(func, block_dim, device_buf, buf_size, nullptr,
                                          static_cast<aclrtStream>(stream));
    aclrtFree(device_buf);
    if (acl_ret != ACL_SUCCESS) {
      GELOGE(ge::FAILED, "[Call][aclrtLaunchKernelWithConfig] failed, ret:%d", acl_ret);
      return ge::FAILED;
    }
    return ge::SUCCESS;
  }
}

ge::graphStatus EagerOpExecutionContext::LaunchKernel(aclrtFuncHandle func, uint32_t block_dim,
                                                        void *host_buf, size_t args_size) {
  if (func == nullptr) {
    GELOGE(ge::FAILED, "[Check][Param] func handle is null");
    return ge::FAILED;
  }

  if (host_buf == nullptr || args_size == 0U) {
    GELOGE(ge::FAILED, "[Check][Param] host_buf is null or args_size is 0");
    return ge::FAILED;
  }

  auto *va_pool_manager = GetVaPoolManager();
  rtStream stream = GetStream();

  if (va_pool_manager != nullptr) {
    auto alloc_result = va_pool_manager->Allocate(args_size);
    if (alloc_result.host_addr == nullptr || alloc_result.va_ptr == nullptr) {
      GELOGE(ge::FAILED, "[Allocate][VA] failed, size:%zu", args_size);
      return ge::FAILED;
    }

    std::memcpy(alloc_result.host_addr, host_buf, args_size);

    GELOGI("LaunchKernel with void* buffer, size:%zu, va_ptr:%p", args_size, alloc_result.va_ptr);

    aclError acl_ret = aclrtLaunchKernelWithConfig(func, block_dim, alloc_result.va_ptr, args_size, nullptr,
                                                    static_cast<aclrtStream>(stream));
    if (acl_ret != ACL_SUCCESS) {
      GELOGE(ge::FAILED, "[Call][aclrtLaunchKernelWithConfig] failed, ret:%d", acl_ret);
      return ge::FAILED;
    }
    return ge::SUCCESS;
  } else {
    void *device_buf = nullptr;
    aclError acl_ret = aclrtMalloc(&device_buf, args_size, ACL_MEM_MALLOC_HUGE_FIRST);
    if (acl_ret != ACL_SUCCESS || device_buf == nullptr) {
      GELOGE(ge::FAILED, "[Call][aclrtMalloc] failed, size:%zu, ret:%d", args_size, acl_ret);
      return ge::FAILED;
    }

    acl_ret = aclrtMemcpy(device_buf, args_size, host_buf, args_size, ACL_MEMCPY_HOST_TO_DEVICE);
    if (acl_ret != ACL_SUCCESS) {
      aclrtFree(device_buf);
      GELOGE(ge::FAILED, "[Call][aclrtMemcpy] failed, ret:%d", acl_ret);
      return ge::FAILED;
    }

    acl_ret = aclrtLaunchKernelWithConfig(func, block_dim, device_buf, args_size, nullptr,
                                          static_cast<aclrtStream>(stream));
    aclrtFree(device_buf);
    if (acl_ret != ACL_SUCCESS) {
      GELOGE(ge::FAILED, "[Call][aclrtLaunchKernelWithConfig] failed, ret:%d", acl_ret);
      return ge::FAILED;
    }
    return ge::SUCCESS;
  }
}

}  // namespace gert