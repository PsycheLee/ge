/* Copyright (c) Huawei Technologies Co., Ltd. 2024-2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_CXX_COMPILER_GRAPH_OPTIMIZE_SYMBOLIC_UTILS_AUTOFUSE_UTILS_H_
#define AIR_CXX_COMPILER_GRAPH_OPTIMIZE_SYMBOLIC_UTILS_AUTOFUSE_UTILS_H_
#include <sstream>
#include "ge_common/ge_api_types.h"
#include "graph/symbolic.h"
#include "graph/utils/op_type_utils.h"
#include "graph/node.h"
#include "exe_graph/runtime/symbolic_tensor.h"

namespace ge {
const Expression kSymbolZero{Symbol(0)};
const Expression kSymbolOne{Symbol(1)};
const Expression kSymbolTwo{Symbol(2)};
class SymbolicInfoUtils {
 public:
  static std::string VectorExpressionToStr(const std::vector<ge::Expression> &vec) {
    std::string result = "[";
    for (size_t i = 0; i < vec.size(); ++i) {
      result += (vec[i].Str().get());
      if (i < vec.size() - 1) {
        result += ", ";
      }
    }
    result += "]";
    return result;
  }

  static std::string VectorToStr(const std::vector<int64_t> &vec) {
    std::string result = "[";
    for (size_t i = 0; i < vec.size(); ++i) {
      result += std::to_string(vec[i]);
      if (i < vec.size() - 1) {
        result += ", ";
      }
    }
    result += "]";
    return result;
  }
  /**
  * 广播`shapes`，生成`b_shape`，并标记`need_broadcast`。
  * @param shapes 输入的shape，每个元素是一个shape，每个shape是一个维度数组
  * @param b_shape 广播后输出的shape，如果不需要广播，那么`b_shape`为空
  * @return SUCCESS为成功
  */
  static Status Broadcast(const std::vector<std::vector<Expression>> &shapes,
                          std::vector<Expression> &b_shape);
  static std::string DumpSymbolTensor(const gert::SymbolTensor &symbolic_tensor);
};
}  // namespace ge

#endif  // AIR_CXX_COMPILER_GRAPH_OPTIMIZE_AUTOFUSE_UTILS_AUTOFUSE_UTILS_H_
