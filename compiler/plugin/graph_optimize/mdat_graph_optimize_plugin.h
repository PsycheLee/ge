/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef D_COMPILE_PLUGIN_MDAT_GRAPH_OPTIMIZE_PLUGIN_H
#define D_COMPILE_PLUGIN_MDAT_GRAPH_OPTIMIZE_PLUGIN_H

#include <mutex>
#include "graph/compute_graph.h"
#include "external/ge_common/ge_api_types.h"
#include "graph/parallelism/graph_parallel_option.h"
#include "common/plugin/plugin_caller.h"

namespace ge {
class MdatGraphOptimizePlugin {
 public:
  MdatGraphOptimizePlugin() : plugin_caller_("libmdat.so") {}
  ~MdatGraphOptimizePlugin() = default;
  // semi auto deploy tp/ts/offload func
  Status MdeParallelOptimize(const std::map<std::string, std::string> &input_options,
                             GraphParallelOption &graph_parallel_option, ComputeGraphPtr &graph);
  // auto recompute func
  Status MdeRecomputeOptimizeV2(ComputeGraphPtr &graph, const uint64_t free_graph_size);
  Status MdeOptimizeGraph(ComputeGraphPtr &graph);
  bool IsEnableMdeTopoSort(ComputeGraphPtr &graph);

 private:
  PluginCaller plugin_caller_;
};
}  // namespace ge

#endif  // D_COMPILE_PLUGIN_MDAT_GRAPH_OPTIMIZE_PLUGIN_H
