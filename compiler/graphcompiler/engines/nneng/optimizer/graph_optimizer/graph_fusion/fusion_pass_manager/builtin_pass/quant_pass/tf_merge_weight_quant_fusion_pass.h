/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef FUSION_ENGINE_OPTIMIZER_GRAPH_OPTIMIZER_GRAPH_FUSION_FUSION_PASS_MANAGER_BUILTIN_PASS_QUANT_PASS_TF_MERGE_WEIGHT_QUANT_FUSION_PASS_H_
#define FUSION_ENGINE_OPTIMIZER_GRAPH_OPTIMIZER_GRAPH_FUSION_FUSION_PASS_MANAGER_BUILTIN_PASS_QUANT_PASS_TF_MERGE_WEIGHT_QUANT_FUSION_PASS_H_

#include <vector>
#include "graph_optimizer/fusion_common/pattern_fusion_base_pass.h"

namespace fe {

class TfMergeWeightQuantFusionPass : public PatternFusionBasePass {
 protected:
  vector<FusionPattern *> DefinePatterns() override;
  Status Fusion(ge::ComputeGraph &graph, Mapping &mapping, vector<ge::NodePtr> &fusion_nodes) override;

 private:
  Status MergeWeight(ge::ComputeGraph &graph, const ge::NodePtr &cube_node,
                     const ge::NodePtr &weight_quant_node) const;
  /*
  [case1]
    cube don't have third input, graph is cube + biasadd, usually in tf case

   *                       \     /
   *                     WeightQuant        bias
   *                          |              /
   *                          V             /
   *  --> AscendQuant --> CUBE_NODE --> bias_add --> AscendDequant -->
   *
   * in this case is_bias_and_cube_direct_link = false

  [case2]
    cube has third input as its bias, usually in onnx case

   *                       \     /
   *                     WeightQuant
   *                          |
   *                          V
   *  --> AscendQuant --> CUBE_NODE --> AscendDequant -->
   *                          ^
   *                          |
   *                         bias
   *
   * in this case bias_add = nullptr, is_bias_and_cube_direct_link = true
  */
  Status MergeBias(ge::ComputeGraph &graph, ge::NodePtr &cube_node,
    const ge::NodePtr &bias_add, ge::NodePtr &bias, bool is_bias_and_cube_direct_link) const;
  Status MergeBiasWithCast(const ge::NodePtr &cube_node, const ge::NodePtr &cast_node) const;
  Status MergeBiasNoCast(const ge::NodePtr &cube_node, const ge::NodePtr &bias_const, bool is_bias_and_cube_direct_link) const;
  Status remove_nodes_from_map(ge::ComputeGraph &graph, vector<ge::NodePtr> &del_nodes) const;
  Status HandleCase1(ge::ComputeGraph &graph, const ge::NodePtr &bias_add, ge::NodePtr &cube_node) const;
  Status HandleCase2(ge::ComputeGraph &graph, ge::NodePtr &cube_node) const;
};

}  // namespace fe
#endif  // FUSION_ENGINE_OPTIMIZER_GRAPH_OPTIMIZER_GRAPH_FUSION_FUSION_PASS_MANAGER_BUILTIN_PASS_QUANT_PASS_TF_MERGE_WEIGHT_QUANT_FUSION_PASS_H_
