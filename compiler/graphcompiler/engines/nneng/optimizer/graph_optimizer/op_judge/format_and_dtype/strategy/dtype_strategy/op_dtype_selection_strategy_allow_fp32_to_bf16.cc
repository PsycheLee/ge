/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "op_dtype_selection_strategy_allow_fp32_to_bf16.h"

namespace fe {
OpDtypeSelectionStrategyAllowFp32ToBf16::OpDtypeSelectionStrategyAllowFp32ToBf16(
    FormatDtypeQuerierPtr format_dtype_querier_ptr, OpDtypeRiseMatcherPtr op_dtype_rise_matcher_ptr,
    OpDtypeReduceMatcherPtr op_dtype_reduce_matcher_ptr)
    : OpDtypeSeletionStrategyBase(format_dtype_querier_ptr),
      op_dtype_rise_matcher_ptr_(op_dtype_rise_matcher_ptr),
      op_dtype_reduce_matcher_ptr_(op_dtype_reduce_matcher_ptr) {}

OpDtypeSelectionStrategyAllowFp32ToBf16::~OpDtypeSelectionStrategyAllowFp32ToBf16() {}

Status OpDtypeSelectionStrategyAllowFp32ToBf16::Run(SelectionBasicInfo &basic_info, ForbiddenDtype forbidden_dtype) {
  AllowFp32ToFp16Selector allow_fp32_to_bf16_mode(new(std::nothrow)OpDtypeSelectionStrategyAllowFp32ToFp16(
      format_dtype_querier_ptr_, op_dtype_rise_matcher_ptr_, op_dtype_reduce_matcher_ptr_));
  if (allow_fp32_to_bf16_mode == nullptr) {
    return FAILED;
  }
  return allow_fp32_to_bf16_mode->Run(basic_info, forbidden_dtype);
}
}  // namespace fe
