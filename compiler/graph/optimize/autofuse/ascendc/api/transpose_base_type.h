/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef __TRANSPOSE_BASE_TYPE_H
#define __TRANSPOSE_BASE_TYPE_H
enum class AutoFuseTransposeType: uint8_t {
  TRANSPOSE_ND2ND_ONLY = 0,
  TRANSPOSE_ND2ND_102 = 1,
  TRANSPOSE_ND2ND_0213 = 2,
  TRANSPOSE_ND2ND_2103 = 3,
  TRANSPOSE_ND2ND_021 = 4,
  TRANSPOSE_ND2ND_210 = 5,
  TRANSPOSE_ND2ND_0321 = 6,
  TRANSPOSE_INVALID = 7
};
#endif