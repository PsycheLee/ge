/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef AUTOFUSE_TRANSPOSE_SQUEEZE_INSERT_PASS_H
#define AUTOFUSE_TRANSPOSE_SQUEEZE_INSERT_PASS_H

#include "graph/node.h"

namespace ge {

///
/// 该Pass用于在Transpose节点之前插入Squeeze节点来优化计算
/// 当Transpose的输入shape中包含大小为1的轴时，在Transpose之前插入Squeeze节点删除这些轴
/// 支持符号化和非符号化场景
///
class TransposeSqueezeInsertPass {
 public:
  graphStatus Run(const ComputeGraphPtr &graph, bool &changed);

 private:
  // 检查transpose节点是否需要优化，返回需要squeeze的轴和squeeze后的输出shape
  bool GetSqueezeAxes(const NodePtr &transpose_node,
                      std::vector<int64_t> &squeeze_axes,
                      GeShape &squeeze_output_shape);

  // 根据原始perm和被squeeze的轴，计算调整后的perm
  std::vector<int64_t> AdjustPermAfterSqueeze(const std::vector<int64_t> &original_perm,
                                              const std::vector<int64_t> &squeeze_axes);

  // 创建Squeeze节点
  NodePtr CreateSqueezeNode(const ComputeGraphPtr &graph,
                           const NodePtr &transpose_node,
                           const std::vector<int64_t> &squeeze_axes,
                           const GeShape &output_shape);

  // 在transpose之前插入squeeze节点
  graphStatus InsertSqueezeBeforeTranspose(const NodePtr &transpose_node,
                                          const std::vector<int64_t> &squeeze_axes,
                                          const GeShape &squeeze_output_shape,
                                          bool &changed);
};

}  // namespace ge

#endif  // AUTOFUSE_TRANSPOSE_SQUEEZE_INSERT_PASS_H
