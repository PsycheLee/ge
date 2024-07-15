/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

/*!
 * \file get_data_ops.h
 * \brief
 */
#ifndef OPS_BUILT_IN_OP_PROTO_INC_GET_DATA_OPS_H_
#define OPS_BUILT_IN_OP_PROTO_INC_GET_DATA_OPS_H_

#include "graph/operator_reg.h"

namespace ge {

/**
*@brief Binding dataset and GetNext
*@par Attributes: None
*@par Inputs: Dataset and GetNext operator
*@par Restrictions:
*Warning: THIS FUNCTION IS EXPERIMENTAL. Please do not use.
*/
REG_OP(MakeIterator)
    .INPUT(x, TensorType::ALL())
    .INPUT(x1, TensorType::ALL())
    .ATTR(_kernel, String, "dp")
    .OP_END_FACTORY_REG(MakeIterator)

/**
*@brief Dataset iterator
*@par Attributes:
*output_types: Data type of output
*output_shapes: Shapes of output
*container: Iterator container name
*shared_name: Iterator id
*@par Inputs: None
*@par Outputs: Dataset
*@par Restrictions:
*Warning: THIS FUNCTION IS EXPERIMENTAL. Please do not use.
*/
REG_OP(IteratorV2)
    .OUTPUT(y, TensorType::ALL())
    .ATTR(output_types, ListInt, {})
    .ATTR(output_shapes,ListListInt, {{}, {}})
    .ATTR(container, String, "")
    .ATTR(shared_name, String, "")
    .OP_END_FACTORY_REG(IteratorV2)

/**
*@brief Dataset GetNext iterator
*@par Attributes:
*output_types: Data type of output
*output_shapes: Shapes of output
*output_num: Num of output
*@par Inputs: Queue data
*@par Outputs: Input of computer graph
*@par Restrictions:
*Warning: THIS FUNCTION IS EXPERIMENTAL. Please do not use.
*/
REG_OP(IteratorGetNext)
    .INPUT(x, TensorType::ALL())
    .DYNAMIC_OUTPUT(y, TensorType::ALL())
    .ATTR(output_types, ListInt, {})
    .ATTR(output_shapes, ListListInt, {{},{}})
    .ATTR(output_num, Int, 1)
    .ATTR(_kernel, String, "dp")
    .OP_END_FACTORY_REG(IteratorGetNext)

/**
*@brief Device queue data area.
*@par Attributes:
*output_types: Data type of output
*output_shapes: Shapes of output
*channel_name: Channel ID corresponding to TDT
*@par Inputs: None
*@par Outputs: Dataset GetNext iterator
*@par Restrictions:
*Warning: THIS FUNCTION IS EXPERIMENTAL. Please do not use.
*/
REG_OP(DeviceQueueDataset)
    .OUTPUT(y, TensorType::ALL())
    .ATTR(output_types, ListInt, {})
    .ATTR(output_shapes, ListListInt, {{},{}})
    .ATTR(channel_name, String, "")
    .ATTR(_iterator_name, String, "IteratorV2")
    .OP_END_FACTORY_REG(DeviceQueueDataset)

} // namespace ge


#endif  // OPS_BUILT_IN_OP_PROTO_INC_GET_DATA_OPS_H_
