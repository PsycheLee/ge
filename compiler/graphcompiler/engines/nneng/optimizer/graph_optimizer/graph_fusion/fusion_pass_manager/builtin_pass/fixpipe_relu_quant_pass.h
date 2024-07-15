/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_COMPILER_GRAPHCOMPILER_ENGINES_NNENG_OPTIMIZER_GRAPH_OPTIMIZER_GRAPH_FUSION_FUSION_PASS_MANAGER_BUILTIN_PASS_FIXPIPE_RELU_QUANT_PASS_H_
#define AIR_COMPILER_GRAPHCOMPILER_ENGINES_NNENG_OPTIMIZER_GRAPH_OPTIMIZER_GRAPH_FUSION_FUSION_PASS_MANAGER_BUILTIN_PASS_FIXPIPE_RELU_QUANT_PASS_H_

#include <vector>
#include "common/fe_log.h"
#include "fixpipe_common.h"
#include "graph/anchor.h"
#include "graph/compute_graph.h"
#include "graph/node.h"
#include "graph/utils/graph_utils.h"
#include "graph/op_desc.h"
#include "graph/range_vistor.h"
#include "graph/utils/attr_utils.h"
#include "graph/utils/node_utils.h"
#include "graph/utils/op_desc_utils.h"
#include "graph/utils/tensor_utils.h"
#include "fixpipe_pre_quant_pass.h"

namespace fe {

class FixPipeReluQuantPass : public FixPipePreQuantPass {
 protected:
  std::vector<FusionPattern *> DefinePatterns() override;
  Status Fusion(ge::ComputeGraph &graph, Mapping &mapping, std::vector<ge::NodePtr> &new_nodes) override;

 private:
  ge::NodePtr CreateReluNode(ge::ComputeGraph &graph,
                             const ge::NodePtr &relu_node,
                             const ge::NodePtr &quant_node,
                             std::vector<ge::NodePtr> &new_nodes) const;
  Status FusionImpl(ge::ComputeGraph &graph,
                    const ge::NodePtr &cube_node,
                    const ge::NodePtr &relu_node,
                    std::vector<ge::NodePtr> &new_nodes) const;
  ge::OutDataAnchorPtr FindQuantOutAnchor(const ge::NodePtr &quant_node,
      const std::unordered_map<ge::NodePtr, ge::OutDataAnchorPtr> &anchor_map) const;
  Status RelinkEdge(const ge::NodePtr &cube_node, const ge::NodePtr &relu_node,
      const ge::NodePtr &quant_node, const ge::NodePtr &new_relu_node,
      std::unordered_map<ge::NodePtr, ge::OutDataAnchorPtr> &anchor_map) const;
  Status DeleteQuantNode(ge::ComputeGraph &graph,
                         const ge::NodePtr &node,
                         ge::OutDataAnchorPtr &quant_out_anchor) const;
  Status JudgeQuantReluValue(const ge::NodePtr &relu_node, const ge::NodePtr &quant_node) const;
};
}  // namespace fe

#endif  // AIR_COMPILER_GRAPHCOMPILER_ENGINES_NNENG_OPTIMIZER_GRAPH_OPTIMIZER_GRAPH_FUSION_FUSION_PASS_MANAGER_BUILTIN_PASS_FIXPIPE_RELU_QUANT_PASS_H_
