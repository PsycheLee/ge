/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_CXX_RUNTIME_V2_CORE_UTILS_EXECUTOR_UTILS_H_
#define AIR_CXX_RUNTIME_V2_CORE_UTILS_EXECUTOR_UTILS_H_
#include "runtime/model_v2_executor.h"
namespace gert {
inline size_t CalcArgIndex(size_t total_num, ExecuteArgIndex arg_index) {
  size_t tensor_num = total_num - static_cast<size_t>(ExecuteArgIndex::kNum);
  return tensor_num + static_cast<size_t>(static_cast<int64_t>(arg_index) * -1 - 1);
}
}
#endif  // AIR_CXX_RUNTIME_V2_CORE_UTILS_EXECUTOR_UTILS_H_
