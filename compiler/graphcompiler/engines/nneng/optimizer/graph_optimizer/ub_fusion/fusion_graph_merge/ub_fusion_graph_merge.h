/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef FUSION_ENGINE_OPTIMIZER_GRAPH_OPTIMIZER_UB_FUSION_UB_FUSION_GRAPH_MERGE_H_
#define FUSION_ENGINE_OPTIMIZER_GRAPH_OPTIMIZER_UB_FUSION_UB_FUSION_GRAPH_MERGE_H_

#include "graph_optimizer/ub_fusion/fusion_graph_merge/fusion_graph_merge.h"
#include "register/graph_optimizer/buffer_fusion/buffer_fusion_pass_registry.h"

namespace fe {
class UBFusionGraphMerge : public FusionGraphMerge {
 public:
  UBFusionGraphMerge(const std::string &scope_attr, const GraphCommPtr &graph_comm_ptr);
  ~UBFusionGraphMerge() override;

 private:
  void PostUbFusion(const ge::NodePtr &fused_node,
                    const std::map<string, BufferFusionPassRegistry::CreateFn> &create_fns) const;
  Status AfterMergeFusionGraph(ge::ComputeGraph &graph) override;
};
}

#endif  // FUSION_ENGINE_OPTIMIZER_GRAPH_OPTIMIZER_UB_FUSION_UB_FUSION_GRAPH_MERGE_H_
