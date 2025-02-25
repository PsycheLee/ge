/* Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_CXX_COMPILER_GRAPH_OPTIMIZE_AUTOFUSE_LOWERING_LOOP_API_H_
#define AIR_CXX_COMPILER_GRAPH_OPTIMIZE_AUTOFUSE_LOWERING_LOOP_API_H_

#include <cstddef>
#include <functional>
#include <memory>
#include <utility>
#include <vector>

#include "common/checker.h"
#include "graph/node.h"
#include "graph/symbolic.h"
#include "kernel_box.h"
#include "loop_common.h"
#include "loop_ops.h"

namespace ge {
namespace loop {
#define MAKE_POINTWISE_INST1(OP)                                                                                   \
  inline LoopVar OP(const LoopVar &x) {                                                                            \
    GE_WARN_ASSERT(x.IsValid());                                                                                   \
    const static LoopKernel kernel = [](const std::vector<CseVar> &vars) -> CseVar { return Ops()->OP(vars[0]); }; \
    std::vector<LoopOpPtr> inputs = {x.Op()};                                                                      \
    return LoopVar(std::make_shared<PointwiseOp>(kernel, std::move(inputs), "ops." #OP));                          \
  }                                                                                                                \
  inline LoopVar OP(const std::vector<loop::LoopVar> &vars) {                                                      \
    GE_ASSERT(vars.size() == 1);                                                                                   \
    return OP(vars[0]);                                                                                            \
  }

#define MAKE_POINTWISE_INST2(OP)                                                          \
  inline LoopVar OP(const LoopVar &x1, const LoopVar &x2) {                               \
    GE_WARN_ASSERT(x1.IsValid());                                                         \
    GE_WARN_ASSERT(x2.IsValid());                                                         \
    const static LoopKernel kernel = [](const std::vector<CseVar> &vars) -> CseVar {      \
      return Ops()->OP(vars[0], vars[1]);                                                 \
    };                                                                                    \
    std::vector<LoopOpPtr> inputs = {x1.Op(), x2.Op()};                                   \
    return LoopVar(std::make_shared<PointwiseOp>(kernel, std::move(inputs), "ops." #OP)); \
  }                                                                                       \
  inline LoopVar OP(const std::vector<loop::LoopVar> &vars) {                             \
    GE_ASSERT(vars.size() == 2);                                                          \
    return OP(vars[0], vars[1]);                                                          \
  }

#define MAKE_POINTWISE_INST3(OP)                                                          \
  inline LoopVar OP(const LoopVar &x1, const LoopVar &x2, const LoopVar &x3) {            \
    GE_WARN_ASSERT(x1.IsValid());                                                         \
    GE_WARN_ASSERT(x2.IsValid());                                                         \
    GE_WARN_ASSERT(x3.IsValid());                                                         \
    const static LoopKernel kernel = [](const std::vector<CseVar> &vars) -> CseVar {      \
      return Ops()->OP(vars[0], vars[1], vars[2]);                                        \
    };                                                                                    \
    std::vector<LoopOpPtr> inputs = {x1.Op(), x2.Op(), x3.Op()};                          \
    return LoopVar(std::make_shared<PointwiseOp>(kernel, std::move(inputs), "ops." #OP)); \
  }                                                                                       \
  inline LoopVar OP(const std::vector<loop::LoopVar> &vars) {                             \
    GE_ASSERT(vars.size() == 3);                                                          \
    return OP(vars[0], vars[1], vars[2]);                                                 \
  }

LoopVar Load(const ge::InDataAnchorPtr &src);
KernelBox Store(const ge::OutDataAnchorPtr &dst, const LoopVar &src);
KernelBox StoreReduction(ReduceType type, const ge::OutDataAnchorPtr &dst, const LoopVar &src,
                         const std::vector<Expression> &src_dims, const std::vector<size_t> &reduced_axis);
KernelBox StoreConcat(const ge::OutDataAnchorPtr &dst, const std::vector<ge::InDataAnchorPtr> &inputs,
                      size_t concat_dim);
KernelBox StoreExtern(const ge::OutDataAnchorPtr &dst);
KernelBox GetKernelBox(const ge::OutDataAnchorPtr &dst);

LoopVar Scalar(std::string face, ge::DataType dtype);
LoopVar Broadcast(const LoopVar &op, std::vector<BroadcastOp::DimKind> status);
LoopVar Broadcast(const LoopVar &op, std::vector<Expression> src, std::vector<Expression> dst);
LoopVar Cast(const LoopVar &x, ge::DataType data_type);

MAKE_POINTWISE_INST2(Add);
MAKE_POINTWISE_INST2(Div);
MAKE_POINTWISE_INST2(Mul);
MAKE_POINTWISE_INST2(LogicalAnd);
MAKE_POINTWISE_INST2(LogicalOr);
MAKE_POINTWISE_INST2(LessEqual);
MAKE_POINTWISE_INST2(Sub);
MAKE_POINTWISE_INST2(TrueDiv);
MAKE_POINTWISE_INST2(EQ);
MAKE_POINTWISE_INST2(NE);
MAKE_POINTWISE_INST2(GT);
MAKE_POINTWISE_INST2(Maximum);
MAKE_POINTWISE_INST2(Minimum);

MAKE_POINTWISE_INST1(Relu);
MAKE_POINTWISE_INST1(Tanh);
MAKE_POINTWISE_INST1(Log);
MAKE_POINTWISE_INST1(Exp);
MAKE_POINTWISE_INST1(Abs);
MAKE_POINTWISE_INST1(IsNan);
MAKE_POINTWISE_INST1(Rsqrt);
MAKE_POINTWISE_INST1(Sigmoid);
MAKE_POINTWISE_INST1(Sign);
MAKE_POINTWISE_INST1(LogicalNot);
MAKE_POINTWISE_INST1(Neg);
MAKE_POINTWISE_INST1(Sqrt);

MAKE_POINTWISE_INST3(Where);
}  // namespace loop
}  // namespace ge

#endif  // AIR_CXX_COMPILER_GRAPH_OPTIMIZE_AUTOFUSE_LOWERING_LOOP_API_H_
