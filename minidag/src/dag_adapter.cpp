/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "minidag/dag_adapter.h"
#include "graph/ascend_string.h"

namespace minidag {

std::shared_ptr<DAGGraph> DAGAdapter::FromGEGraph(const ge::Graph &ge_graph) {
    ge::AscendString name;
    ge_graph.GetName(name);
    auto dag_graph = std::make_shared<DAGGraph>(name.GetString());

    std::unordered_map<std::string, std::shared_ptr<DAGNode>> node_map;

    ConvertNodes(ge_graph, *dag_graph, node_map);
    ConvertEdges(ge_graph, *dag_graph, node_map);
    IdentifyInputOutputNodes(ge_graph, *dag_graph, node_map);

    return dag_graph;
}

graphStatus DAGAdapter::RefreshStreamIdsToGE(
    const DAGGraph &dag_graph,
    const std::unordered_map<std::string, ge::GNode> &ge_node_map,
    ge::StreamPassContext &context) {

    for (const auto &dag_node : dag_graph.GetAllNodes()) {
        auto it = ge_node_map.find(dag_node->GetName());
        if (it == ge_node_map.end()) {
            continue;
        }

        int64_t stream_id = dag_node->GetStreamId();
        graphStatus status = context.SetStreamId(it->second, stream_id);
        if (status != ge::GRAPH_SUCCESS) {
            return status;
        }
    }

    return GRAPH_SUCCESS;
}

void DAGAdapter::ConvertNodes(
    const ge::Graph &ge_graph,
    DAGGraph &dag_graph,
    std::unordered_map<std::string, std::shared_ptr<DAGNode>> &node_map) {

    auto gnodes = ge_graph.GetAllNodes();
    for (const auto &gnode : gnodes) {
        ge::AscendString name, type;
        gnode.GetName(name);
        gnode.GetType(type);

        auto node = dag_graph.AddNode(name.GetString(), type.GetString());

        int64_t compute_cycles = 0;
        if (gnode.GetAttr(ge::AscendString("compute_cycles"), compute_cycles) == ge::GRAPH_SUCCESS) {
            NodeCost cost;
            cost.compute_cycles = static_cast<size_t>(compute_cycles);
            node->SetCost(cost);
        }

        int64_t memory_usage = 0;
        if (gnode.GetAttr(ge::AscendString("memory_usage"), memory_usage) == ge::GRAPH_SUCCESS) {
            auto cost = node->GetCost();
            cost.memory_usage = static_cast<size_t>(memory_usage);
            node->SetCost(cost);
        }

        node_map[name.GetString()] = node;
    }
}

void DAGAdapter::ConvertEdges(
    const ge::Graph &ge_graph,
    DAGGraph &dag_graph,
    const std::unordered_map<std::string, std::shared_ptr<DAGNode>> &node_map) {

    auto gnodes = ge_graph.GetAllNodes();
    for (const auto &gnode : gnodes) {
        ge::AscendString name;
        gnode.GetName(name);

        auto it = node_map.find(name.GetString());
        if (it == node_map.end()) {
            continue;
        }
        auto &src_node = it->second;

        for (size_t i = 0; i < gnode.GetOutputsSize(); ++i) {
            auto dst_pairs = gnode.GetOutDataNodesAndPortIndexs(static_cast<int32_t>(i));
            for (const auto &pair : dst_pairs) {
                auto &dst_gnode = pair.first;
                int32_t dst_port = pair.second;

                ge::AscendString dst_name;
                dst_gnode->GetName(dst_name);

                auto dst_it = node_map.find(dst_name.GetString());
                if (dst_it == node_map.end()) {
                    continue;
                }

                dag_graph.AddEdge(src_node, static_cast<int32_t>(i),
                                  dst_it->second, dst_port);
            }
        }
    }
}

void DAGAdapter::IdentifyInputOutputNodes(
    const ge::Graph &ge_graph,
    DAGGraph &dag_graph,
    const std::unordered_map<std::string, std::shared_ptr<DAGNode>> &node_map) {

    std::vector<std::shared_ptr<DAGNode>> input_nodes;
    std::vector<std::shared_ptr<DAGNode>> output_nodes;

    auto gnodes = ge_graph.GetAllNodes();
    for (const auto &gnode : gnodes) {
        ge::AscendString name, type;
        gnode.GetName(name);
        gnode.GetType(type);

        auto it = node_map.find(name.GetString());
        if (it == node_map.end()) {
            continue;
        }

        if (type.GetString() == std::string("Data")) {
            input_nodes.push_back(it->second);
        }

        if (type.GetString() == std::string("NetOutput")) {
            output_nodes.push_back(it->second);
        }
    }

    dag_graph.SetInputNodes(input_nodes);
    dag_graph.SetOutputNodes(output_nodes);
}

}  // namespace minidag
