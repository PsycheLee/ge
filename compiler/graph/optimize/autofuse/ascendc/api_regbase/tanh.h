/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef __ASCENDC_API_REGBASE_TANH_H__
#define __ASCENDC_API_REGBASE_TANH_H__

#include "kernel_operator.h"

static constexpr AscendC::TanhAlgo algo = AscendC::TanhAlgo::SUBSECTION_POLYNOMIAL_APPROXIMATION;
static constexpr AscendC::TanhConfig config = {algo};

template <typename T>
inline __aicore__ void TanhExtend(const AscendC::LocalTensor<T> &dst, const AscendC::LocalTensor<T> &src1,
                                 AscendC::LocalTensor<uint8_t> &tmp_buf, const uint32_t calCount) {
  Tanh<T, false, config>(dst, src1, tmp_buf, calCount);
}

template <typename T>
inline __aicore__ void TanhExtend(const AscendC::LocalTensor<T> &dst, const AscendC::LocalTensor<T> &src1,
                                 AscendC::LocalTensor<uint8_t> &tmp_buf) {
  Tanh<T, false, config>(dst, src1, tmp_buf);
}

#endif  // __ASCENDC_API_REGBASE_TANH_H__