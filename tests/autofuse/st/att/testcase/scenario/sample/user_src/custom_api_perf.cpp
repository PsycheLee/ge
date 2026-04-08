/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "ascendc_api_perf.h"
namespace att {
// 内置性能公式列表（按需取消注释使用）：
// kMoveGmToL1, kMoveL2ToL1, kMoveL1ToL0a, kMoveL1ToL0b, kMoveL0cToL2, kMoveL0cToGm
// kComputeVector, kComputeCube, kAbs, kMoveUbToGm, kMoveGmToUb, kExp, kSub, kDiv
// kMax, kSum, kCast, kBroadcast, kMul, kNeg, kAdd, kWhere, kRsqrt, kConstant
// kReduction, kStoreReduce, kToType, kSigmoid, kMuls, kFlashSoftmax, kDropOut
// kSelect, kMatMul
//
// 自定义性能公式示例:
constexpr char kVfCall1[] = "VfCall1";
ge::Status VfCall1Compute(const std::vector<TensorShapeInfo> &input_shapes,
                          const std::vector<TensorShapeInfo> &output_shapes, const ge::AscNodePtr &node,
                          std::map<PipeType, Expr> &res, std::map<Expr, TernaryOp, ExprCmp> &ternary_ops) {
  (void)input_shapes;
  (void)output_shapes;
  (void)node;
  return ge::SUCCESS;
}
REGISTER_EVAL_FUNC(kVfCall1, VfCall1Compute);

}  // namespace att
