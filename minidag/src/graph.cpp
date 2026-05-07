/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "minidag/graph.h"
#include "minidag/edge.h"
#include <algorithm>

namespace minidag {

DAGGraph::DAGGraph(const std::string &name) : name_(name) {}

std::string DAGGraph::GetName() const {
    return name_;
}

void DAGGraph::SetName(const std::string &name) {
    name_ = name;
}

size_t DAGGraph::GetNodeCount() const {
    return nodes_.size();
}

size_t DAGGraph::GetEdgeCount() const {
    return edges_.size();
}

std::shared_ptr<DAGNode> DAGGraph::AddNode(const std::string &name, const std::string &type) {
    auto it = nodes_.find(name);
    if (it != nodes_.end()) {
        return it->second;
    }
    auto node = std::make_shared<DAGNode>(name, type);
    nodes_[name] = node;
    return node;
}

std::shared_ptr<DAGNode> DAGGraph::FindNode(const std::string &name) const {
    auto it = nodes_.find(name);
    if (it != nodes_.end()) {
        return it->second;
    }
    return nullptr;
}

bool DAGGraph::RemoveNode(const std::string &name) {
    auto it = nodes_.find(name);
    if (it == nodes_.end()) {
        return false;
    }

    auto node = it->second;

    auto in_edges = node->GetInputEdges();
    for (const auto &edge : in_edges) {
        RemoveEdge(edge->GetSrcNode(), edge->GetSrcPort(), node, edge->GetDstPort());
    }

    auto out_edges = node->GetOutputEdges();
    for (const auto &edge : out_edges) {
        RemoveEdge(node, edge->GetSrcPort(), edge->GetDstNode(), edge->GetDstPort());
    }

    input_nodes_.erase(
        std::remove_if(input_nodes_.begin(), input_nodes_.end(),
                       [&name](const std::weak_ptr<DAGNode> &weak_node) {
                           auto n = weak_node.lock();
                           return n && n->GetName() == name;
                       }),
        input_nodes_.end());

    output_nodes_.erase(
        std::remove_if(output_nodes_.begin(), output_nodes_.end(),
                       [&name](const std::weak_ptr<DAGNode> &weak_node) {
                           auto n = weak_node.lock();
                           return n && n->GetName() == name;
                       }),
        output_nodes_.end());

    nodes_.erase(it);
    return true;
}

std::vector<std::shared_ptr<DAGNode>> DAGGraph::GetAllNodes() const {
    std::vector<std::shared_ptr<DAGNode>> result;
    result.reserve(nodes_.size());
    for (const auto &pair : nodes_) {
        result.push_back(pair.second);
    }
    return result;
}

graphStatus DAGGraph::AddEdge(const std::shared_ptr<DAGNode> &src_node, int32_t src_port,
                              const std::shared_ptr<DAGNode> &dst_node, int32_t dst_port) {
    if (!src_node || !dst_node) {
        return GRAPH_FAILED;
    }

    auto edge = std::make_shared<DAGEdge>(src_node, src_port, dst_node, dst_port);
    src_node->AddOutputEdge(edge);
    dst_node->AddInputEdge(edge);
    edges_.push_back(edge);

    return GRAPH_SUCCESS;
}

bool DAGGraph::RemoveEdge(const std::shared_ptr<DAGNode> &src_node, int32_t src_port,
                          const std::shared_ptr<DAGNode> &dst_node, int32_t dst_port) {
    if (!src_node || !dst_node) {
        return false;
    }

    auto it = std::find_if(edges_.begin(), edges_.end(),
                           [&](const std::shared_ptr<DAGEdge> &edge) {
                               auto s = edge->GetSrcNode();
                               auto d = edge->GetDstNode();
                               return s && d && s->GetName() == src_node->GetName() &&
                                      edge->GetSrcPort() == src_port &&
                                      d->GetName() == dst_node->GetName() &&
                                      edge->GetDstPort() == dst_port;
                           });

    if (it == edges_.end()) {
        return false;
    }

    edges_.erase(it);
    return true;
}

std::vector<std::shared_ptr<DAGEdge>> DAGGraph::GetAllEdges() const {
    return edges_;
}

std::vector<std::shared_ptr<DAGNode>> DAGGraph::GetInputNodes() const {
    std::vector<std::shared_ptr<DAGNode>> result;
    result.reserve(input_nodes_.size());
    for (const auto &weak_node : input_nodes_) {
        auto node = weak_node.lock();
        if (node) {
            result.push_back(node);
        }
    }
    return result;
}

std::vector<std::shared_ptr<DAGNode>> DAGGraph::GetOutputNodes() const {
    std::vector<std::shared_ptr<DAGNode>> result;
    result.reserve(output_nodes_.size());
    for (const auto &weak_node : output_nodes_) {
        auto node = weak_node.lock();
        if (node) {
            result.push_back(node);
        }
    }
    return result;
}

void DAGGraph::SetInputNodes(const std::vector<std::shared_ptr<DAGNode>> &nodes) {
    input_nodes_.clear();
    for (const auto &node : nodes) {
        input_nodes_.push_back(node);
    }
}

void DAGGraph::SetOutputNodes(const std::vector<std::shared_ptr<DAGNode>> &nodes) {
    output_nodes_.clear();
    for (const auto &node : nodes) {
        output_nodes_.push_back(node);
    }
}

void DAGGraph::TopologicalSort() {
    std::unordered_map<std::string, bool> visited;
    std::unordered_map<std::string, bool> in_stack;
    std::vector<std::shared_ptr<DAGNode>> result;

    for (const auto &pair : nodes_) {
        visited[pair.first] = false;
        in_stack[pair.first] = false;
    }

    for (const auto &pair : nodes_) {
        if (!visited[pair.first]) {
            TopologicalSortVisit(pair.second, visited, in_stack, result);
        }
    }

    int64_t topo_id = 0;
    for (auto it = result.rbegin(); it != result.rend(); ++it) {
        (*it)->SetTopoId(topo_id++);
    }
}

bool DAGGraph::TopologicalSortVisit(const std::shared_ptr<DAGNode> &node,
                                    std::unordered_map<std::string, bool> &visited,
                                    std::unordered_map<std::string, bool> &in_stack,
                                    std::vector<std::shared_ptr<DAGNode>> &result) {
    const std::string &name = node->GetName();

    if (in_stack[name]) {
        return false;
    }

    if (visited[name]) {
        return true;
    }

    visited[name] = true;
    in_stack[name] = true;

    auto out_nodes = node->GetOutputNodes();
    for (const auto &out_node : out_nodes) {
        if (!TopologicalSortVisit(out_node, visited, in_stack, result)) {
            return false;
        }
    }

    in_stack[name] = false;
    result.push_back(node);
    return true;
}

bool DAGGraph::IsValid() const {
    return !nodes_.empty();
}

}  // namespace minidag
