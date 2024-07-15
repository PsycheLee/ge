/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef D_COMPILE_PLUGIN_SEMI_AUTO_GRAPH_OPTIMIZE_STRATEGY_H
#define D_COMPILE_PLUGIN_SEMI_AUTO_GRAPH_OPTIMIZE_STRATEGY_H

#include "graph/compute_graph.h"
#include "external/ge_common/ge_api_types.h"
#include "graph/parallelism/graph_parallel_option.h"

namespace ge {
class SemiAutoGraphOptimizeStrategy {
 public:
  static std::unique_ptr<SemiAutoGraphOptimizeStrategy> Create(const std::string &opt_level);
  static Status PipelineOptimize(const std::map<std::string, std::string> &input_info,
                                 GraphParallelOption &graph_options, ComputeGraphPtr &graph);
  virtual Status ParallelOptimize(const std::map<std::string, std::string> &input_info,
                                  GraphParallelOption &graph_options, ComputeGraphPtr &graph) = 0;
  virtual Status InferInitGraph(GraphParallelOption &graph_options, ComputeGraphPtr &graph) = 0;
};
}  // namespace ge

#endif  // D_COMPILE_PLUGIN_SEMI_AUTO_GRAPH_OPTIMIZE_STRATEGY_H
