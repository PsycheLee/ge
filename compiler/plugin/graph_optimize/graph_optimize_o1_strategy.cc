/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "plugin/graph_optimize/graph_optimize_o1_strategy.h"
#include "plugin/graph_optimize/mdat_graph_optimize_plugin.h"
#include "dflow/compiler/partition/parallel_partition/tensor_parallel/tensor_parallel_partitioner.h"
#include "dflow/compiler/partition/parallel_partition/tensor_parallel/tensor_parallel_utils.h"
#include "framework/common/debug/log.h"
namespace ge {
Status GraphOptimizeO1Strategy::ParallelOptimize(const map<std::string, std::string> &input_info,
                                                 GraphParallelOption &graph_options, ComputeGraphPtr &graph) {
  const auto ret = MdatGraphOptimizePlugin().MdeParallelOptimize(input_info, graph_options, graph);
  GE_CHK_BOOL_RET_SPECIAL_STATUS(ret == SUSPEND,
                                 SUSPEND,
                                 "[Call][GraphParallelOptimize] returned SUSPEND, graph[%s]",
                                 graph->GetName().c_str());
  GE_CHK_BOOL_RET_SPECIAL_STATUS(ret == NOT_CHANGED,
                                 NOT_CHANGED,
                                 "[Call][GraphParallelOptimize] returned NOT_CHANGED, graph[%s]",
                                 graph->GetName().c_str());
  GE_CHK_STATUS_RET(ret, "[Check][MdeParallelOptimize] graph = %s failed, ret = %u", graph->GetName().c_str(), ret);
  GE_ASSERT_SUCCESS(graph->TopologicalSorting());
  GE_ASSERT_SUCCESS(tp::TensorParallelUtils::NormalizeDeviceMapping(graph));
  tp::TensorParallelPartitioner partitioner(graph);
  ComputeGraphPtr sharded_graph;
  GE_CHK_STATUS_RET(partitioner.BuildShardedGraph(sharded_graph));
  graph = sharded_graph;
  return SUCCESS;
}

Status GraphOptimizeO1Strategy::InferInitGraph(GraphParallelOption &graph_options, ComputeGraphPtr &graph) {
  std::map<std::string, std::string> options;
  options.emplace("init", "true");
  return MdatGraphOptimizePlugin().MdeParallelOptimize(options, graph_options, graph);
}
}
