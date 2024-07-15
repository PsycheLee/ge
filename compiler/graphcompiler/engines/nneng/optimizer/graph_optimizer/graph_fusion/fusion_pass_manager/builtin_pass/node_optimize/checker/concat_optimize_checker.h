/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef FUSION_ENGINE_OPTIMIZER_GRAPH_OPTIMIZER_GRAPH_FUSION_FUSION_PASS_MANAGER_BUILTIN_PASS_NODE_OPTIMIZE_CHECKER_CONCAT_OPTIMIZE_CHECKER_H_
#define FUSION_ENGINE_OPTIMIZER_GRAPH_OPTIMIZER_GRAPH_FUSION_FUSION_PASS_MANAGER_BUILTIN_PASS_NODE_OPTIMIZE_CHECKER_CONCAT_OPTIMIZE_CHECKER_H_
#include "graph_optimizer/graph_fusion/fusion_pass_manager/builtin_pass/node_optimize/checker/node_optimize_checker_base.h"

namespace fe {
const size_t CONCAT_SHAPE_DIM_DEFAULT = 4;
class ConcatOptimizeChecker : public NodeOptimizeCheckerBase {
 public:
  bool Check(const ge::NodePtr &node_ptr) const;
  bool CheckWithQuant(const ge::NodePtr &node_ptr) const;
  bool IsDimCAlignedWithQuant(const ge::NodePtr &node_ptr) const;

 private:
  /**
   * Check if all inputs comes from the same node.
   * @param node_ptr node
   * @return true or false
   */
  bool IsInputFromSameNode(const ge::NodePtr &node_ptr) const;

  /**
   * Check if the dim C of all inputs is aligned by 16(float16), 32(int8) or 64(int4).
   * @param node_ptr node
   * @return true or false
   */
  bool IsDimCAligned(const ge::NodePtr &node_ptr) const;

  /**
   * Check if the previous node is valid.
   * @param node_ptr node
   * @return true or false
   */
  bool is_pre_node_valid(const ge::NodePtr &node_ptr) const;

  bool is_next_node_valid(ge::NodePtr concat_node, uint32_t depth, bool has_relu) const;

  bool IsNCHWOrNHWC(const ge::NodePtr &node_ptr) const;

  const string LEAKYRELU = "LeakyRelu";
};
}  // namespace fe
#endif  // FUSION_ENGINE_OPTIMIZER_GRAPH_OPTIMIZER_GRAPH_FUSION_FUSION_PASS_MANAGER_BUILTIN_PASS_NODE_OPTIMIZE_CHECKER_CONCAT_OPTIMIZE_CHECKER_H_
