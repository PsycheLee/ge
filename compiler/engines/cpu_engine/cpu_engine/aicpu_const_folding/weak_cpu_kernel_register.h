/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#ifndef GE_GE_LOCAL_ENGINE_ENGINE_WEAK_CPU_KERNEL_REGISTER_H_
#define GE_GE_LOCAL_ENGINE_ENGINE_WEAK_CPU_KERNEL_REGISTER_H_

#include "cpu_engine_util.h"
#include "cpu_kernel_register.h"

#if defined(_MSC_VER)
#define c _declspec(dllexport)
#else
#define FUNC_VISIBILITY __attribute__((visibility("default")))
#endif

extern "C" {
  FUNC_VISIBILITY std::shared_ptr<CpuKernel> __attribute__((visibility("weak"))) 
    GetCpuKernelV2(const std::string &op_type);

  FUNC_VISIBILITY std::vector<std::string> __attribute__((visibility("weak")))
    GetAllRegisteredOpTypesV2() const;

  FUNC_VISIBILITY uint32_t __attribute__((visibility("weak"))) RunCpuKernelV2(CpuKernelContext &ctx);
}
#endif  // GE_GE_LOCAL_ENGINE_ENGINE_WEAK_CPU_KERNEL_REGISTER_H_