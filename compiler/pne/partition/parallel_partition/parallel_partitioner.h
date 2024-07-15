/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef D_COMPILER_PNE_PARTITION_PARALLEL_PARTITION_H
#define D_COMPILER_PNE_PARTITION_PARALLEL_PARTITION_H

#include "graph/compute_graph.h"
#include "framework/common/ge_inner_error_codes.h"
#include "nlohmann/json.hpp"
#include "parallel_option_parser.h"
namespace ge {
class ParallelPartitioner {
 public:
  explicit ParallelPartitioner(const ge::ComputeGraphPtr &graph) : root_graph_(graph){};
  ~ParallelPartitioner() = default;
  Status Partition();
  static Status GraphParallelPartition(const std::map<std::string, std::string> &input_option,
                                       ComputeGraphPtr &compute_graph, bool &is_partitioned);
  const ComputeGraphPtr &GetRootGraph() const;

 private:
  Status DoParallelPartition();
  Status PartitionForPipelineParallel(bool &is_partitioned);
  static Status CloneParallelPartitionAttr(const ComputeGraphPtr &graph);
  // partition
  static Status DoPipelinePartition(const ComputeGraphPtr &root_graph, bool &partitioned);
  static Status DoFlowGraphPartition(const ComputeGraphPtr &root_graph, bool &partitioned);
  Status PipelinePartition(bool &is_pipeline_partitioned);
  Status FlowGraphPartition(bool is_pipeline_partitioned, bool &is_flow_graph_partitioned);
  ge::ComputeGraphPtr root_graph_;
  bool IsPartitioned() const;
  bool is_pp_partitioned_ = false;
};
} // namespace ge
#endif  // D_COMPILER_PNE_PARTITION_PARALLEL_PARTITION_H
