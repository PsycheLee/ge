/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef FUSION_ENGINE_OPTIMIZER_GRAPH_OPTIMIZER_GRAPH_FUSION_FUSION_PASS_MANAGER_BUILTIN_PASS_QUANT_PASS_REQUANT_FUSION_PASS_V100_REQUANT_FUSION_PASS_H
#define FUSION_ENGINE_OPTIMIZER_GRAPH_OPTIMIZER_GRAPH_FUSION_FUSION_PASS_MANAGER_BUILTIN_PASS_QUANT_PASS_REQUANT_FUSION_PASS_V100_REQUANT_FUSION_PASS_H

#include <vector>
#include "graph_optimizer/fusion_common/pattern_fusion_base_pass.h"

namespace fe {

class V100RequantFusionPass : public PatternFusionBasePass {
 protected:
  vector<FusionPattern *> DefinePatterns() override;
  Status Fusion(ge::ComputeGraph &graph, Mapping &mapping, vector<ge::NodePtr> &fusion_nodes) override;
 private:
  Status DealQuant(vector<ge::NodePtr> &quant_nodes) const ;
  Status CheckQuantOp(const ge::NodePtr &node_ptr, vector<ge::NodePtr> &quants,
                      int &quant_num, float &scale_base) const;
  Status Pattern0Parse(ge::NodePtr dequant_node, vector<ge::NodePtr> &dequants,
                       vector<ge::NodePtr> &quants, vector<ge::NodePtr> &relus, float &scale_quant) const;
  Status HandlePattern0(ge::ComputeGraph &graph, ge::NodePtr dequant_node, vector<ge::NodePtr> &new_nodes) const;
  bool IsConstToAttrInput(const ge::NodePtr &concat_node, const ge::NodePtr &const_node) const;
  Status CheckConcatOpInput(const ge::NodePtr &concat_node, vector<ge::NodePtr> &dequants,
                            vector<ge::NodePtr> &relus) const;
  Status CHeckReluOpInput(const ge::NodePtr &node_ptr, vector<ge::NodePtr> &dequants, vector<ge::NodePtr> &relus) const;
  Status Pattern1Parse(ge::NodePtr quant_node, vector<ge::NodePtr> &dequants,
                       vector<ge::NodePtr> &quants, vector<ge::NodePtr> &relus, float &scale_quant) const;
  Status HandlePattern1(ge::ComputeGraph &graph, ge::NodePtr quant_node, vector<ge::NodePtr> &new_nodes) const;

};
}  // namespace fe
#endif  // FUSION_ENGINE_OPTIMIZER_GRAPH_OPTIMIZER_GRAPH_FUSION_FUSION_PASS_MANAGER_BUILTIN_PASS_QUANT_PASS_REQUANT_FUSION_PASS_V100_REQUANT_FUSION_PASS_H
