/* Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
* This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_CXX_COMPILER_GRAPH_OPTIMIZE_AUTOFUSE_LOWERING_CUBE_H_
#define AIR_CXX_COMPILER_GRAPH_OPTIMIZE_AUTOFUSE_LOWERING_CUBE_H_

#include "graph/graph.h"
#include "graph/node.h"

namespace ge {
struct MatMulAttr {
  int64_t offset_x{0};
  ge::DataType output_dtype{ge::DataType::DT_MAX};
  bool transpose_x1{false};
  bool transpose_x2{false};
  bool enable_hf32{false};
  bool has_bias{false};
  bool has_offset_w{false};
  bool adj_x1{false};
  bool adj_x2{false};
  bool is_batch{false};
};
}  // namespace ge

#endif  // AIR_CXX_COMPILER_GRAPH_OPTIMIZE_AUTOFUSE_LOWERING_CUBE_H_