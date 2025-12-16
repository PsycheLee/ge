/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "register/op_impl_registry.h"
#include "common/checker.h"
using namespace gert;
namespace ops {
ge::graphStatus InferShapeRange4NonZero(InferShapeRangeContext *context) {
  return ge::GRAPH_SUCCESS;
}
ge::graphStatus InferShape4NonZero(InferShapeContext *context) {
  return ge::GRAPH_SUCCESS;
}
IMPL_OP(NonZero).InferShape(InferShape4NonZero).InferShapeRange(InferShapeRange4NonZero);
}  // namespace ops
