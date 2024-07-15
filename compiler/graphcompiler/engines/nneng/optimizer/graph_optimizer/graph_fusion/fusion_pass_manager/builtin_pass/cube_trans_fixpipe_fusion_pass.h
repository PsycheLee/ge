/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_COMPILER_GRAPH_COMPILER_ENGINES_NNENG_OPTIMIZER_GRAPH_OPTIMIZER_GRAPH_FUSION_FUSION_PASS_MANAGER_BUILTIN_PASS_CUBE_TRANS_FIXPIPE_FUSION_PASS_H
#define AIR_COMPILER_GRAPH_COMPILER_ENGINES_NNENG_OPTIMIZER_GRAPH_OPTIMIZER_GRAPH_FUSION_FUSION_PASS_MANAGER_BUILTIN_PASS_CUBE_TRANS_FIXPIPE_FUSION_PASS_H

#include "fixpipe_common.h"
#include "fixpipe_pass.h"

namespace fe {
class CubeTransFixpipeFusionPass : public FixPipePass {
 protected:
  std::vector<FusionPattern *> DefinePatterns() override;
  Status Fusion(ge::ComputeGraph &graph, Mapping &mapping, std::vector<ge::NodePtr> &new_nodes) override;

 private:
  bool CheckInOtherPass(const ge::NodePtr &node, const uint32_t &pass_index) const;
  Status RelinkAndChangeShape(ge::ComputeGraph &graph, const ge::NodePtr &cube_node,
                              const FixPipePassInfo &fixpipe_pass) const;
  void RelinkTransNode(const ge::NodePtr &last_node, const ge::NodePtr &trans_node, const uint32_t &pass_index) const;
  Status ChangeShape(ge::ComputeGraph &graph, const ge::GeShape &new_shape, const ge::Format &new_format,
                     const std::vector<ge::NodePtr> &fixpipe_nodes) const;
  void InsertTransNode(ge::ComputeGraph &graph, const ge::NodePtr &dst_node, const bool &insert_squeezeV2,
                       const ge::GeShape &shape_after_pad) const;
};
}  // namespace fe

#endif  // AIR_COMPILER_GRAPH_COMPILER_ENGINES_NNENG_OPTIMIZER_GRAPH_OPTIMIZER_GRAPH_FUSION_FUSION_PASS_MANAGER_BUILTIN_PASS_CUBE_TRANS_FIXPIPE_FUSION_PASS_H
