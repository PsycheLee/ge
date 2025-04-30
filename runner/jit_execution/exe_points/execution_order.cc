/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "execution_order.h"
#include "graph/utils/graph_utils.h"
#include "common/checker.h"
#include "runner/jit_execution/utils/jit_infer_utils.h"
#include "runner/jit_execution/utils/partitioner/binary_partitioner.h"

namespace ge {
namespace {
Status SetOutputSizeIfNeed(const ComputeGraphPtr &graph) {
  auto netout_node = graph->GetOrUpdateNetOutputNode();
  GE_ASSERT_NOTNULL(netout_node);
  if (graph->GetOutputSize() != netout_node->GetInDataNodesSize()) {
    const size_t max_output_size = graph->GetOutputSize() > netout_node->GetInDataNodesSize()
                                       ? graph->GetOutputSize()
                                       : netout_node->GetInDataNodesSize();
    GELOGI("Graph %s output_size[%u] not equal with netoutput[%u] shows in graph, follow max one[%u]",
           graph->GetName().c_str(), graph->GetOutputSize(), netout_node->GetInDataNodesSize(), max_output_size);
    graph->SetOutputSize(max_output_size);
  }
  return SUCCESS;
}
} // namespace
Status ExecutionOrder::FirstPoint(const std::vector<gert::Tensor> &inputs, ExecutionPoint *&first_ep) {
  std::lock_guard<std::mutex> locker(mutex_);
  if (!slice_graphs_.empty()) {
    first_ep = slice_graphs_[0].get();
    return SUCCESS;
  }
  GE_ASSERT_SUCCESS(AddNewSlice(user_graph_.compute_graph, inputs, first_ep));
  GE_ASSERT_TRUE(!slice_graphs_.empty());
  first_ep = slice_graphs_[0].get();
  return SUCCESS;
}

Status ExecutionOrder::NextPoint(const ExecutionPoint &ep, const std::vector<gert::Tensor> &inputs,
                                 ExecutionPoint *&next_ep) {
  std::lock_guard<std::mutex> locker(mutex_);
  GE_ASSERT_TRUE(!slice_graphs_.empty());
  ComputeGraphPtr graph_to_slice = nullptr;
  if (HasNext(ep)) {
    next_ep = slice_graphs_[ep.GetId() + 1].get();
    return SUCCESS;
  }
  if (ep.IsLast()) {
    next_ep = nullptr;
    return SUCCESS;
  }
  GE_ASSERT_SUCCESS(AddNewSlice(ep.GetRemainingGraph(), inputs, next_ep));
  return SUCCESS;
}

Status ExecutionOrder::AddNewSlice(const ComputeGraphPtr &graph, const std::vector<gert::Tensor> &inputs,
                                   ExecutionPoint *&new_ep) {
  std::vector<NodePtr> infered_nodes;
  GE_ASSERT_SUCCESS(JitInferUtils::InferSymbolForGraph(graph, inputs, infered_nodes));
  PartionResult partition_result;
  if (!infered_nodes.empty()) {
    GE_ASSERT_SUCCESS(BinaryPartitioner::Partition(graph, infered_nodes, partition_result));
  } else {
    partition_result.sliced_graph = graph;
  }
  GE_ASSERT_NOTNULL(partition_result.sliced_graph);
  GE_ASSERT_SUCCESS(SetOutputSizeIfNeed(partition_result.sliced_graph));
  GE_DUMP(partition_result.sliced_graph, "SlicedGraph_"+std::to_string(slice_graphs_.size()));
  // use vector index as ep id
  slice_graphs_.emplace_back(MakeUnique<ExecutionPoint>(slice_graphs_.size(), partition_result.sliced_graph,
                                                        partition_result.remaining_graph));
  GE_ASSERT_NOTNULL(slice_graphs_.back());
  new_ep = slice_graphs_.back().get();
  GE_ASSERT_NOTNULL(new_ep);
  GELOGI("Add new slice graph[%ld] of user graph [%u]", new_ep->GetId(), user_graph_.user_graph_id);
  return SUCCESS;
}

bool ExecutionOrder::HasNext(const ExecutionPoint &ep) const {
  return (ep.GetId() < static_cast<int64_t>((slice_graphs_.size() - 1))); // todo check
}
}  // namespace ge