/* Copyright (c) Huawei Technologies Co., Ltd. 2024-2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef __ASCENDC_API_REDUCE_H__
#define __ASCENDC_API_REDUCE_H__

#include "kernel_operator.h"

template <class T, class pattern, bool isReuseSource = false>
__aicore__ inline void ReduceSumInt32(const LocalTensor<T> &dst, const LocalTensor<T> &src,
                                      const LocalTensor<uint8_t> &tmp, const uint32_t src_shape[], bool src_inner_pad) {
  static_assert(SupportType<pattern, Pattern::Reduce::AR, Pattern::Reduce::RA>(),
                "failed to check the reduce pattern, it only supports AR/RA pattern");
  static_assert(SupportType<T, int32_t>(), "failed to check the data type, current api supports data type is int32_t");

  ReduceSum<T, pattern, isReuseSource>(dst, src, tmp, src_shape, src_inner_pad);
}

#endif  // __ASCENDC_API_REDUCE_H__