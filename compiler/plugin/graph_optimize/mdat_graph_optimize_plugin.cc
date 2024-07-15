/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "plugin/graph_optimize/mdat_graph_optimize_plugin.h"
namespace ge {
namespace {
const char_t kMdeParallelOptimizeFuncName[] = "MdeParallelOptimize";
const char_t kMdeRecomputeOptimizeV2FuncName[] = "MdeRecomputeOptimizeV2";
const char_t kMdeTopoSortFuncName[] = "MdeTopoSort";
const char_t kIsEnableMdeTopoSort[] = "IsEnableMdeTopoSortV2";
using MdeRecomputeOptimizeFuncV2 = Status (*)(ComputeGraphPtr &, const uint64_t);
using GraphParallelOptimizeFunc = Status (*)(const std::map<std::string, std::string> &, GraphParallelOption &,
                                             ComputeGraphPtr &);
using MdeTopoSortFunc = Status(*)(ge::ComputeGraphPtr &ori_graph);
using IsEnableFunc = bool(*)(ge::ComputeGraphPtr &);
}  // namespace

Status MdatGraphOptimizePlugin::MdeParallelOptimize(const map<std::string, std::string> &input_options,
                                                    GraphParallelOption &graph_parallel_option,
                                                    ComputeGraphPtr &graph) {
  return plugin_caller_.CallFunction<Status, GraphParallelOptimizeFunc>(
      kMdeParallelOptimizeFuncName, std::ref(input_options), std::ref(graph_parallel_option), std::ref(graph));
}

Status MdatGraphOptimizePlugin::MdeRecomputeOptimizeV2(ComputeGraphPtr &graph, const uint64_t free_graph_size) {
  return plugin_caller_.CallFunction<Status, MdeRecomputeOptimizeFuncV2>(kMdeRecomputeOptimizeV2FuncName,
                                                                         std::ref(graph), free_graph_size);
}

Status MdatGraphOptimizePlugin::MdeOptimizeGraph(ComputeGraphPtr &graph) {
  return plugin_caller_.CallFunction<Status, MdeTopoSortFunc>(kMdeTopoSortFuncName, std::ref(graph));
}

bool MdatGraphOptimizePlugin::IsEnableMdeTopoSort(ComputeGraphPtr &graph) {
  return plugin_caller_.CallFunction<bool, IsEnableFunc>(kIsEnableMdeTopoSort, std::ref(graph));
}
}  // namespace ge
