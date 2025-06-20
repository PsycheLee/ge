/* Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/
#include "asc_graph_dumper_context.h"
#include "ascir_utils.h"
namespace ascir {
AscGraphDumperContext &AscGraphDumperContext::GetThreadLocalCtx() {
  static thread_local AscGraphDumperContext ctx;
  return ctx;
}
void AscGraphDumperContext::ClearAllWatchGraphs() {
  orderd_graphs_.clear();
}
void AscGraphDumperContext::AddWatchGraph(const string &suffix, const ge::AscGraph &graph) {
  orderd_graphs_.emplace_back(suffix, graph);
}
void AscGraphDumperContext::DumpWatchedGraphs() {
  for (const auto &suffix_2_graph : orderd_graphs_) {
    utils::AlwaysDumpGraph(suffix_2_graph.second, suffix_2_graph.first);
  }
}
}  // namespace ascir