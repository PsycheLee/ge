/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef D_GE_COMPILE_PNE_PARTITION_PIPELINE_PARTITION_PIPELINE_PARTITIONER_H
#define D_GE_COMPILE_PNE_PARTITION_PIPELINE_PARTITION_PIPELINE_PARTITIONER_H

#include "graph/partition/graph_partitioner.h"
#include "graph/partition/graph_partitioner_builder.h"
#include "dflow/compiler/partition/pipeline_partition/pipeline_merge_policy.h"
#include "dflow/compiler/partition/pipeline_partition/pipeline_build_policy.h"
#include "dflow/compiler/partition/parallel_partition/parallel_strategy_parser.h"

namespace ge {
// PipelinePartitioner acts on the root graph and splits the graph through the pipeline attribute
class PipelinePartitioner {
 public:
  explicit PipelinePartitioner(ge::ComputeGraphPtr graph) : root_graph_(graph), partitioner_builder_(graph) {}
  graphStatus Partition();

 private:
  std::unique_ptr<GraphPartitioner> GeneratePartitioner();
  bool IsPipelineNeeded();
  static graphStatus CopyTensorAttrs(const OpDescPtr &dst_desc, const NodePtr &src_node);
  graphStatus CheckPipelinePartitionResult() const;
  graphStatus MarkNodesModelIndex();
  graphStatus AdjustInputNodes() const;
  graphStatus AddConstNodeAndRelinkEdges(
      const NodePtr &node, const std::map<int32_t, vector<InDataAnchorPtr>> &sub_model_index_to_anchors) const;

  // Preprocess for pipeline graphs
  graphStatus PreProcessGraph();

  // Postprocess for pipeline graphs
  graphStatus PostProcessGraph();
  const ge::ComputeGraphPtr root_graph_;
  GraphPartitionerBuilder partitioner_builder_;
};
}  // namespace ge
#endif  // D_GE_COMPILE_PNE_PARTITION_PIPELINE_PARTITION_PIPELINE_PARTITIONER_H
