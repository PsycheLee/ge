/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

/*!
 * \file no_op.h
 * \brief
 */
#ifndef OPS_BUILT_IN_OP_PROTO_INC_NO_OP_H_
#define OPS_BUILT_IN_OP_PROTO_INC_NO_OP_H_

#include "graph/operator_reg.h"
#include "graph/operator.h"

namespace ge {

/**
*@brief Does nothing. Only useful as a placeholder for control edges . \n

*@par Third-party framework compatibility
*Compatible with the TensorFlow operator NoOp.
*/

REG_OP(NoOp)
    .OP_END_FACTORY_REG(NoOp)

}  // namespace ge

#endif  // OPS_BUILT_IN_OP_PROTO_INC_NO_OP_H_
