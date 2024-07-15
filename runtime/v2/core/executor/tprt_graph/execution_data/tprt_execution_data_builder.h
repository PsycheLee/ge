/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_CXX_TPRT_EXECUTION_DATA_BUILDER_H
#define AIR_CXX_TPRT_EXECUTION_DATA_BUILDER_H
#include "core/executor/priority_topological/execution_data/priority_topological_execution_data_builder.h"
namespace gert {
class TprtExecutionDataBuilder : public ExecutionDataBuilder {
 public:
  explicit TprtExecutionDataBuilder(GraphExecutorBuilder &executor_builder);
  ResourceGuardPtr Build() override;
  ResourceGuardPtr Build(GraphNode &graph_nodes);

  std::vector<std::pair<ge::FastNode *, Node *>> &GetOrderedGraphToExeNodes() override {
    return priority_topo_ed_builder_.GetOrderedGraphToExeNodes();
  }

 protected:
  ge::graphStatus CreateKernelOutputs(vector<std::pair<ge::FastNode *, Node *>> &graph_nodes_to_executor_node) const;

 private:
  PriorityTopologicalExecutionDataBuilder priority_topo_ed_builder_;
};
}  // namespace gert

#endif  // AIR_CXX_TPRT_EXECUTION_DATA_BUILDER_H
