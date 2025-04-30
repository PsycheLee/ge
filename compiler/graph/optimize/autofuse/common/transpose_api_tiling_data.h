/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef TRANSPOSE_API_TILING_DATA_H
#define TRANSPOSE_API_TILING_DATA_H

enum class AutoFuseTransposeType : uint8_t {
  // scene 7 shape[s0,s1] -> shape[s1,s0]
  TRANSPOSE_ND2ND_ONLY,

  // scene 8 shape[s0,s1,s2] -> shape[s1,s0,s2]
  TRANSPOSE_ND2ND_102,

  // scene9 shape[s0,s1,s2,s3]-> shape[s0,s2,s1,s3]
  TRANSPOSE_ND2ND_0213,

  // scene10 shape[s0,s1,s2,s3]->shape[s2,s1,s0,s3]
  TRANSPOSE_ND2ND_2103,

  // scene11 shape[s0,s1,s2]->shape[s0,s2,s1]
  TRANSPOSE_ND2ND_021,

  // scene12 shape[s0,s1,s2]->shape[s2,s1,s0]
  TRANSPOSE_ND2ND_210,

  // scene13 shape[s0, s1, s2, s3]->shape[s0, s3, s2, s1]
  TRANSPOSE_ND2ND_0321
};

#endif  // COMMON_CODE_PRINTER_H_
