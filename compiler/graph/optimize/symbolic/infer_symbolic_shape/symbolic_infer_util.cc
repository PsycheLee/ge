/* Copyright (c) Huawei Technologies Co., Ltd. 2024-2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "graph/symbolic.h"
#include "symbolic_infer_util.h"

namespace ge {
constexpr static size_t kByteBitCount = 8UL;

graphStatus SymbolicInferUtil::GetConstInt(const gert::SymbolTensor *tensor, DataType dt, int64_t &value) {
  if (dt == DT_INT32) {
    int32_t tmp_value = 0;
    GE_ASSERT_TRUE(tensor->GetSymbolicValue()->at(0).GetConstValue<int32_t>(tmp_value),"error info GetConstValue failed");
    value = static_cast<int64_t>(tmp_value);
  } else if (dt == DT_INT64) {
    GE_ASSERT_TRUE(tensor->GetSymbolicValue()->at(0).GetConstValue<int64_t>(value),"error info GetConstValue failed");
  } else {
    GELOGE(PARAM_INVALID, "dt must in [int32, int64]");
    return ge::PARAM_INVALID;
  }
  return ge::GRAPH_SUCCESS;
}


}  // namespace ge