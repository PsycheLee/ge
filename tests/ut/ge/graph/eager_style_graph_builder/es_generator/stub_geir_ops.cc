/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/
#include "operator_reg.h"
namespace ge {
REG_OP(phony_1i1o)
    .INPUT(x, TensorType::All())
    .OUTPUT(y, TensorType::All())
    .ATTR(index, Int, 0)
    .OP_END_FACTORY_REG(phony_1i1o);

REG_OP(phony_1i1dyi1o)
    .INPUT(x, TensorType::All())
    .DYNAMIC_INPUT(dx, TensorType::All())
    .OUTPUT(y, TensorType::All())
    .ATTR(index, ListInt, {10, 10, 10})
    .OP_END_FACTORY_REG(phony_1i1dyi1o);

REG_OP(phony_1opi1i1o)
    .INPUT(x, TensorType::All())
    .OPTIONAL_INPUT(dx, TensorType::All())
    .OUTPUT(y, TensorType::All())
    .ATTR(dt, Type, DT_FLOAT)
    .REQUIRED_ATTR(flag, Bool)
    .OP_END_FACTORY_REG(phony_1opi1i1o);

REG_OP(phony_1i1dyo)
    .INPUT(x, TensorType::All())
    .DYNAMIC_OUTPUT(dy, TensorType::All())
    .ATTR(index, ListInt, {10, 10, 10})
    .OP_END_FACTORY_REG(phony_1i1dyo);

REG_OP(phony_1i1dyo1o)
    .INPUT(x, TensorType::All())
    .DYNAMIC_OUTPUT(dy, TensorType::All())
    .OUTPUT(y, TensorType::All())
    .ATTR(index, ListInt, {10, 10, 10})
    .OP_END_FACTORY_REG(phony_1i1dyo1o);

REG_OP(phony_1i1o1dyo)
    .INPUT(x, TensorType::All())
    .OUTPUT(y, TensorType::All())
    .DYNAMIC_OUTPUT(dy, TensorType::All())
    .ATTR(index, ListInt, {10, 10, 10})
    .OP_END_FACTORY_REG(phony_1i1o1dyo);

REG_OP(phony_1i2dyo)
    .INPUT(x, TensorType::All())
    .DYNAMIC_OUTPUT(dy1, TensorType::All())
    .DYNAMIC_OUTPUT(dy2, TensorType::All())
    .ATTR(index, ListInt, {10, 10, 10})
    .OP_END_FACTORY_REG(phony_1i2dyo);

REG_OP(phony_multi_attr)
    .ATTR(li, ListInt, {10, 10, 10})
    .ATTR(f, Float, 0.0)
    .ATTR(s, String, "s")
    .ATTR(b, Bool, true)
    .ATTR(lf, ListFloat, {0.1, 0.2})
    .ATTR(lb, ListBool, {false, true})
    .OP_END_FACTORY_REG(phony_multi_attr);

REG_OP(phony_1i2o)
    .INPUT(x, TensorType::All())
    .OUTPUT(y1, TensorType::All())
    .OUTPUT(y2, TensorType::All())
    .OP_END_FACTORY_REG(phony_1i2o);

// Op with dynamic and static subgraphs
REG_OP(phony_mix_subgraphs)
    .OPTIONAL_INPUT(x, TensorType::All())
    .DYNAMIC_INPUT(dx, TensorType::ALL())
    .DYNAMIC_OUTPUT(dy, TensorType::ALL())
    .DYNAMIC_GRAPH(branches)
    .GRAPH(cond)
    .OP_END_FACTORY_REG(phony_mix_subgraphs)

// 异常场景
REG_OP(phony_same_name)
    .INPUT(x, TensorType::All())
    .ATTR(x, ListInt, {10, 10, 10})
    .OP_END_FACTORY_REG(phony_same_name);
REG_OP(phony_invalid_attr_value)
    .INPUT(x, TensorType::All())
    .ATTR(dt, Type, ge::DataType(-1))
    .OP_END_FACTORY_REG(phony_invalid_attr_value);

REG_OP(Add)
    .INPUT(x1, TensorType::All())
    .INPUT(x2, TensorType::All())
    .OUTPUT(y, TensorType::All())
    .OP_END_FACTORY_REG(Add);
}  // namespace ge
