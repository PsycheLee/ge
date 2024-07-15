/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef FUSION_ENGINE_OPTIMIZER_GRAPH_OPTIMIZER_GRAPH_FUSION_FUSION_PASS_MANAGER_BUILTIN_PASS_QUANT_PASS_TF_MERGE_CONV2DBACKPROPINPUT_FUSION_PASS_H_
#define FUSION_ENGINE_OPTIMIZER_GRAPH_OPTIMIZER_GRAPH_FUSION_FUSION_PASS_MANAGER_BUILTIN_PASS_QUANT_PASS_TF_MERGE_CONV2DBACKPROPINPUT_FUSION_PASS_H_

#include <vector>
#include "graph/tensor.h"

#include "graph_optimizer/fusion_common/pattern_fusion_base_pass.h"

namespace fe {
class TfMergeConv2DBackpropInputFusionPass : public PatternFusionBasePass {
 protected:
  vector<FusionPattern *> DefinePatterns() override;
  Status Fusion(ge::ComputeGraph &graph, Mapping &mapping, vector<ge::NodePtr> &fusion_nodes) override;

 private:
  void SetConstValueToAttr(ge::OpDescPtr op_desc, const ge::Tensor &const_tensor, const ge::DataType &dtype,
                           std::string attr_name) const;
  void SetInputOpAndAttr(const ge::OpDescPtr &conv_op, ge::OpDescPtr &Conv2DTransposeDOp) const;
  Status RemoveConstNode(ge::ComputeGraph &graph, const ge::NodePtr &conv_node) const;
  Status ConnectEdges(const ge::NodePtr &conv_node, const ge::NodePtr &Conv2DTransposeD) const;
  Status Conv2DBPIToConv2DTD(ge::ComputeGraph &graph, Mapping &mapping, vector<ge::NodePtr> &fusion_nodes) const;
};
}  // namespace fe
#endif  // FUSION_ENGINE_OPTIMIZER_GRAPH_OPTIMIZER_GRAPH_FUSION_FUSION_PASS_MANAGER_BUILTIN_PASS_QUANT_PASS_TF_MERGE_CONV2DBACKPROPINPUT_FUSION_PASS_H_
