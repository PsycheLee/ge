/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

/*!
 * \file save_ops.h
 * \brief
 */
#ifndef OPS_BUILT_IN_OP_PROTO_INC_SAVE_OPS_H_
#define OPS_BUILT_IN_OP_PROTO_INC_SAVE_OPS_H_

#include "graph/operator_reg.h"

namespace ge {

/**
*@brief Mark which tensors need to be saved to the ckpt file.
*@par Inputs:
*tensors: A list of input tensor.It's a dynamic input.
*@par Restrictions:
*Warning: THIS FUNCTION IS EXPERIMENTAL. Please do not use.
*/
REG_OP(Save)
    .DYNAMIC_INPUT(tensors, TensorType:ALL())
    .OP_END_FACTORY_REG(Save)

} // namespace ge


#endif  // OPS_BUILT_IN_OP_PROTO_INC_SAVE_OPS_H_
