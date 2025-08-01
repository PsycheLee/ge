/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "npu_process_node_engine_impl.h"
#include "graph/utils/graph_utils.h"
#include "dflow/inc/data_flow/model/flow_model_helper.h"

namespace ge {
NpuProcessNodeEngineImpl::NpuProcessNodeEngineImpl(GraphManager *graph_manager) : graph_manager_(graph_manager) {}

Status NpuProcessNodeEngineImpl::AddGraph(const ComputeGraphPtr &compute_graph,
                                          const std::map<std::string, std::string> &options) const {
  GE_CHK_STATUS_RET(graph_manager_->AddGraphForBuild(compute_graph->GetGraphID(), compute_graph, options, true),
                    "Failed to add graph");
  return SUCCESS;
}

Status NpuProcessNodeEngineImpl::RemoveGraph(const uint32_t inner_graph_id) const {
  return graph_manager_->RemoveGraph(inner_graph_id);
}

Status NpuProcessNodeEngineImpl::OptimizeGraph(const std::vector<GeTensor> &inputs, ComputeGraphPtr &compute_graph) {
  return graph_manager_->OptimizeGraph(inputs, compute_graph);
}

Status NpuProcessNodeEngineImpl::BuildGraph(ComputeGraphPtr &compute_graph, PneModelPtr &model) {
  GeRootModelPtr ge_root_model = nullptr;
  GE_CHK_STATUS_RET(graph_manager_->BuildGraph(compute_graph, ge_root_model), "Failed to build graph");
  // BUILD_MODE_TUNING return null is not error
  if (ge_root_model != nullptr) {
    model = FlowModelHelper::ToPneModel(ge_root_model);
  }
  return SUCCESS;
}
}  // namespace ge
