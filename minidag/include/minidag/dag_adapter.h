/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MINIDAG_DAG_ADAPTER_H_
#define MINIDAG_DAG_ADAPTER_H_

#include <memory>
#include <string>
#include <unordered_map>

#include "graph/graph.h"
#include "graph/gnode.h"
#include "register/register_custom_pass.h"
#include "minidag/graph.h"
#include "minidag/types.h"

namespace minidag {

class DAGAdapter {
public:
    DAGAdapter() = delete;
    ~DAGAdapter() = delete;

    static std::shared_ptr<DAGGraph> FromGEGraph(const ge::Graph &ge_graph);

    static graphStatus RefreshStreamIdsToGE(
        const DAGGraph &dag_graph,
        const std::unordered_map<std::string, ge::GNode> &ge_node_map,
        ge::StreamPassContext &context);

private:
    static void ConvertNodes(
        const ge::Graph &ge_graph,
        DAGGraph &dag_graph,
        std::unordered_map<std::string, std::shared_ptr<DAGNode>> &node_map);

    static void ConvertEdges(
        const ge::Graph &ge_graph,
        DAGGraph &dag_graph,
        const std::unordered_map<std::string, std::shared_ptr<DAGNode>> &node_map);

    static void IdentifyInputOutputNodes(
        const ge::Graph &ge_graph,
        DAGGraph &dag_graph,
        const std::unordered_map<std::string, std::shared_ptr<DAGNode>> &node_map);
};

}  // namespace minidag

#endif  // MINIDAG_DAG_ADAPTER_H_
