/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef FUSION_ENGINE_OPTIMIZER_GRAPH_OPTIMIZER_GRAPH_FUSION_FUSION_PASS_MANAGER_BUILTIN_PASS_CONCAT_QUANT_FUSION_PASS_H_
#define FUSION_ENGINE_OPTIMIZER_GRAPH_OPTIMIZER_GRAPH_FUSION_FUSION_PASS_MANAGER_BUILTIN_PASS_CONCAT_QUANT_FUSION_PASS_H_

#include <vector>
#include "graph_optimizer/fusion_common/pattern_fusion_base_pass.h"

namespace fe {
class ConcatQuantFusionPass : public PatternFusionBasePass {
 protected:
  vector<FusionPattern *> DefinePatterns() override;
  Status Fusion(ge::ComputeGraph &graph, Mapping &mapping, vector<ge::NodePtr> &fusion_nodes) override;

 private:
  bool HasQuantToBeMerged(const ge::NodePtr &concat_node, const ge::NodePtr &quant_node) const;
  bool CanForwardQuant(const ge::NodePtr &concat_node) const;
  Status CheckConcatOpAligned(const ge::NodePtr &concat_node, const ge::DataType &quant_data_type) const;
  bool IsSameQuant(ge::NodePtr original_node, ge::NodePtr new_node) const;
  bool CanFusionWithQuantwithoutFixpipe(const ge::NodePtr &node) const;
  bool CanFusionWithQuant(const ge::NodePtr &node,
                          const std::map<std::string, std::vector<std::string>>::const_iterator &intr_iter) const;
  Status InsertAndMergeQuantNode(ge::ComputeGraph &graph, ge::NodePtr &quant_node, ge::NodePtr &concat_node,
                                 vector<ge::NodePtr> &fusion_nodes) const;
  Status MergeQuantNode(ge::ComputeGraph &graph, vector<ge::NodePtr> &quant_nodes) const;
  Status AnchorsCheck(ge::NodePtr &concat_node, ge::NodePtr &quant_node,
                      ge::ComputeGraph &graph, vector<ge::NodePtr> &fusion_nodes) const;
};
}  // namespace fe
#endif  // FUSION_ENGINE_OPTIMIZER_GRAPH_OPTIMIZER_GRAPH_FUSION_FUSION_PASS_MANAGER_BUILTIN_PASS_CONCAT_QUANT_FUSION_PASS_H_
