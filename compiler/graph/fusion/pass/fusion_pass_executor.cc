/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
* This file is a part of the CANN Open Software.
* Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
* Please refer to the License for details. You may not use this file except in compliance with the License.
* THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
* INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
* See LICENSE in the root of the software repository for the full text of the License.
* ===================================================================================================================*/
#include "fusion_pass_executor.h"
#include "pass_registry.h"
#include "common/debug/ge_log.h"
#include "common/ge_common/util.h"
#include "common/checker.h"
#include "common/util/trace_manager/trace_manager.h"
#include "common/compile_profiling/ge_trace_wrapper.h"
#include "graph/utils/graph_utils_ex.h"
#include "graph/utils/node_utils.h"
#include "register/custom_pass_helper.h"
#include "register/custom_pass_context_impl.h"
namespace ge {
namespace fusion {
namespace {
const size_t kMaxRepassTimes = 10U;
Status InitPassesIfNeed(std::vector<std::pair<std::string, FusionBasePass *>> &passes, CustomPassStage stage) {
  if (!passes.empty()) {
    return SUCCESS;
  }
  auto pass_creators = PassRegistry::GetInstance().GetFusionPassRegDataByStage(stage);
  for (const auto &pass_reg : pass_creators) {
    auto pass_creator = pass_reg.GetCreatePassFn();
    GE_ASSERT_NOTNULL(pass_creator);
    passes.emplace_back(pass_reg.GetPassName().GetString(), pass_creator());
    GELOGD("[FusionPass] add pass %s", pass_reg.ToString().GetString());
  }
  return SUCCESS;
}
} // namespace

Status FusionPassExecutor::RunPasses(const ComputeGraphPtr &compute_graph, CustomPassStage stage) {
  GE_ASSERT_SUCCESS(InitPassesIfNeed(names_to_fusion_passes_, stage));
  auto graph = GraphUtilsEx::CreateGraphPtrFromComputeGraph(compute_graph);
  CustomPassContext context;
  // todo if changed, run it next time
  for (auto &pass_pair : names_to_fusion_passes_) {
    const auto &pass_name = pass_pair.first;
    const auto &pass = pass_pair.second;
    GELOGD("[Run][FusionPass] %s in stage %s", pass_name.c_str(), CustomPassStageToString(stage).c_str());
    GE_CHECK_NOTNULL(pass);
    TraceOwnerGuard guard("Fusion", pass_name, compute_graph->GetName());
    GE_TRACE_START(FusionPassRun);
    Status status = pass->Run(graph, context);
    if ((status != SUCCESS) && (status != NOT_CHANGED)) {
      GELOGE(status, "[%s][Run] failed on graph %s", pass_name.c_str(), compute_graph->GetName().c_str());
      return status;
    }

    for (const auto &sub_compute_graph :compute_graph->GetAllSubgraphs()) {
      GE_CHECK_NOTNULL(sub_compute_graph);
      std::string subgraph_pass_name = pass_name + "::" + compute_graph->GetName();
      GE_TRACE_START(PassRunSubgraph);
      auto subgraph = GraphUtilsEx::CreateGraphPtrFromComputeGraph(sub_compute_graph);
      TraceOwnerGuard sub_guard("GE_SUB", subgraph_pass_name, compute_graph->GetName());
      status = pass->Run(subgraph, context);
      GE_COMPILE_TRACE_TIMESTAMP_END(PassRunSubgraph, subgraph_pass_name.c_str());
      if ((status != SUCCESS) && (status != NOT_CHANGED)) {
        GELOGE(status, "[%s][Run] failed on subgraph %s", pass_name.c_str(), sub_compute_graph->GetName().c_str());
        return status;
      }
    }
    GE_COMPILE_TRACE_TIMESTAMP_END(FusionPassRun, pass_name.c_str());
  }
  return SUCCESS;
}

FusionPassExecutor::~FusionPassExecutor() {
  for (auto &pass_pair : names_to_fusion_passes_) {
    auto &pass = pass_pair.second;
    GE_DELETE_NEW_SINGLE(pass);
  }
}

Status FusionPassExecutor::RunPassesWithLegacyCustom(const ComputeGraphPtr &compute_graph, CustomPassStage stage) {
  CustomPassContext context;
  auto graph = GraphUtilsEx::CreateGraphPtrFromComputeGraph(compute_graph);
  GE_ASSERT_SUCCESS(CustomPassHelper::Instance().Run(graph, context, stage),
                    "Run custom pass for graph [%s] failed.", compute_graph->GetName().c_str());
  GE_ASSERT_SUCCESS(RunPasses(compute_graph, stage));
  return SUCCESS;
}
} // namespace fusion
}  // namespace ge