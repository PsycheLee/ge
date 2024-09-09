/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_CXX_RUNTIME_V2_CACHE_UTILITY_H
#define AIR_CXX_RUNTIME_V2_CACHE_UTILITY_H

#include <new>

namespace gert {
#ifdef __cpp_lib_hardware_interference_size
constexpr std::size_t kHardwareConstructiveInterferenceSize = std::hardware_constructive_interference_size;
constexpr std::size_t kHardwareDestructiveInterferenceSize = std::hardware_destructive_interference_size;
#else
constexpr std::size_t kHardwareConstructiveInterferenceSize = 64;
constexpr std::size_t kHardwareDestructiveInterferenceSize = 64;
#endif
}  // namespace gert

#endif // AIR_CXX_RUNTIME_V2_CACHE_UTILITY_H
