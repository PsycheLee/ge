/* Copyright (c) Huawei Technologies Co., Ltd. 2024-2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "symbolic_utils.h"
#include <stdexcept>
#include <queue>
#include "checker.h"

namespace ge {
namespace {
void SetNeedBroadCast(const std::vector<std::vector<Expression>> &shapes, const int64_t offset,
                      std::vector<bool> &need_broadcasts) {
  for (size_t i = 0U; i < shapes.size(); ++i) {
    const auto &shape = shapes[i];
    auto true_idx = static_cast<int64_t>(offset + shape.size());
    if (true_idx >= 0) {
      if (shape[true_idx] == 1) {
        need_broadcasts[i] = true;  // This dimension needs broadcasting
      }
    } else {
      need_broadcasts[i] = true;  // Extending to the b_shape dimension
    }
  }
}
}

Status SymbolicInfoUtils::Broadcast(const std::vector<std::vector<Expression>> &shapes, std::vector<Expression> &b_shape,
                                    std::vector<bool> &need_broadcasts) {
  if (shapes.empty()) {
    b_shape.clear();
    need_broadcasts.clear();
    return SUCCESS;
  }
  // 1. 挑选rank最大值
  size_t max_rank = 0;
  for (const auto &shape : shapes) {
    max_rank = std::max(max_rank, shape.size());
  }
  // 2. 初始化输出结果和广播标志
  b_shape.clear();
  b_shape.resize(max_rank, ge::Symbol(1));
  need_broadcasts.resize(shapes.size(), false);
  for (size_t i = 0U; i < shapes.size(); ++i) {
    need_broadcasts[i] = shapes[i].size() < max_rank;
  }
  // 3. 右对齐方式计算broadcast，比如[4, 2, 3]和[2, 3]，输出为[4, 2, 3]
  for (size_t dim = 0U; dim < max_rank; ++dim) {
    size_t found = 0U; // Count how many shapes give non-1 dimensions
    for (const auto &shape : shapes) {
      int32_t true_idx = dim + shape.size() - max_rank;
      if (true_idx >= 0) {
        const Expression &s = shape[true_idx];
        if (s == 1) {
          continue;
        }
        if (found == 0) {
          b_shape[dim] = s;
        } else if (b_shape[dim] != s) {
          GE_ASSERT_TRUE(!(b_shape[dim].IsConstExpr() && s.IsConstExpr()),
              "Broadcast failed, can not broadcast two constant expr while left[%s] is not equal to right[%s]",
              b_shape[dim].Str().get(), s.Str().get());
          b_shape[dim] = s; // todo: 添加guard_check，添加GUARD_EQ(b_shape[current_dim], s)
        }
        ++found;
      }
    }
    // 这个时候如果出现found > 0，那么说明当前这个dim存在>=1个不等于1的dim，需要check是否broadcast
    if (found > static_cast<size_t>(0)) {
      SetNeedBroadCast(shapes, static_cast<int64_t>(dim - max_rank), need_broadcasts);
    }
  }
  return SUCCESS;
}

}  // namespace ge
