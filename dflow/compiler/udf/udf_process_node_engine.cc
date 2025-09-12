/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "udf_process_node_engine.h"

#include "common/util/error_manager/error_manager.h"
#include "common/compile_profiling/ge_call_wrapper.h"
#include "common/checker.h"
#include "common/util/trace_manager/trace_manager.h"
#include "framework/common/debug/ge_log.h"
#include "graph/utils/graph_utils.h"
#include "graph/debug/ge_attr_define.h"
#include "dflow/base/manager/process_node_engine_manager.h"
#include "dflow/compiler/partition/flow_graph_partition/flow_graph_partitioner.h"
#include "udf_model.h"
#include "udf_model_builder.h"
#include "udf_optimizer.h"

namespace ge {
Status UdfProcessNodeEngine::Initialize(const std::map<std::string, std::string> &options) {
  (void)options;
  return SUCCESS;
}

Status UdfProcessNodeEngine::Finalize() {
  return SUCCESS;
}

Status UdfProcessNodeEngine::OptimizeGraph(const std::vector<GeTensor> &inputs, ComputeGraphPtr &compute_graph) {
  (void)inputs;
  GE_CHK_STATUS_RET(UdfOptimizer::GetInstance().OptimizeGraph(compute_graph), "Failed to optimize graph.");
  return SUCCESS;
}

Status UdfProcessNodeEngine::BuildGraph(ComputeGraphPtr &compute_graph, PneModelPtr &model) {
  UdfModelPtr udf_model = MakeShared<UdfModel>(compute_graph);
  GE_CHECK_NOTNULL(udf_model);
  GE_CHK_STATUS_RET(UdfModelBuilder::GetInstance().Build(*udf_model), "Failed to build udf model.");
  model = udf_model;
  return SUCCESS;
}

Status UdfProcessNodeEngine::ParallelPartition(ComputeGraphPtr &compute_graph) {
  GE_TIMESTAMP_START(FlowGraphPartition);
  TraceOwnerGuard guard1("GE", "FlowGraphPartitioner", compute_graph->GetName());
  GE_CHK_STATUS_RET(FlowGraphPartitioner(compute_graph).Partition(),
                    "[Call][Partition] for Graph:%s by flow graph Failed", compute_graph->GetName().c_str());
  GE_TIMESTAMP_EVENT_END(FlowGraphPartition, "OptimizeSubgraph::FlowGraphPartition");
  GE_DUMP(compute_graph, "AfterFlowGraphPartition");
  bool partitioned = false;
  GE_ASSERT_TRUE(AttrUtils::GetBool(compute_graph, ATTR_NAME_PARALLEL_SHARDED, partitioned),
                 "[Get][Attr] parallel partitioned flag on root graph:%s failed.", compute_graph->GetName().c_str());
  if (!partitioned) {
    GELOGD("graph %s is not flow graph partitioned.", compute_graph->GetName().c_str());
    return NOT_CHANGED;
  }
  GELOGD("graph %s has been flow graph partitioned.", compute_graph->GetName().c_str());
  return SUCCESS;
}

REGISTER_PROCESS_NODE_ENGINE(PNE_ID_UDF, UdfProcessNodeEngine);
}  // namespace ge
