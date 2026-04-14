/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MINIDAG_GRAPH_H_
#define MINIDAG_GRAPH_H_

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "minidag/types.h"
#include "minidag/node.h"
#include "minidag/edge.h"

namespace minidag {

class DAGGraph {
public:
    explicit DAGGraph(const std::string &name);
    ~DAGGraph() = default;

    DAGGraph(const DAGGraph &) = delete;
    DAGGraph &operator=(const DAGGraph &) = delete;
    DAGGraph(DAGGraph &&) = default;
    DAGGraph &operator=(DAGGraph &&) = default;

    std::string GetName() const;
    void SetName(const std::string &name);
    size_t GetNodeCount() const;
    size_t GetEdgeCount() const;

    std::shared_ptr<DAGNode> AddNode(const std::string &name, const std::string &type);
    std::shared_ptr<DAGNode> FindNode(const std::string &name) const;
    bool RemoveNode(const std::string &name);
    std::vector<std::shared_ptr<DAGNode>> GetAllNodes() const;

    graphStatus AddEdge(const std::shared_ptr<DAGNode> &src_node, int32_t src_port,
                        const std::shared_ptr<DAGNode> &dst_node, int32_t dst_port);
    bool RemoveEdge(const std::shared_ptr<DAGNode> &src_node, int32_t src_port,
                    const std::shared_ptr<DAGNode> &dst_node, int32_t dst_port);
    std::vector<std::shared_ptr<DAGEdge>> GetAllEdges() const;

    std::vector<std::shared_ptr<DAGNode>> GetInputNodes() const;
    std::vector<std::shared_ptr<DAGNode>> GetOutputNodes() const;
    void SetInputNodes(const std::vector<std::shared_ptr<DAGNode>> &nodes);
    void SetOutputNodes(const std::vector<std::shared_ptr<DAGNode>> &nodes);

    void TopologicalSort();
    bool IsValid() const;

private:
    std::string name_;
    std::unordered_map<std::string, std::shared_ptr<DAGNode>> nodes_;
    std::vector<std::shared_ptr<DAGEdge>> edges_;
    std::vector<std::weak_ptr<DAGNode>> input_nodes_;
    std::vector<std::weak_ptr<DAGNode>> output_nodes_;

    bool TopologicalSortVisit(const std::shared_ptr<DAGNode> &node,
                              std::unordered_map<std::string, bool> &visited,
                              std::unordered_map<std::string, bool> &in_stack,
                              std::vector<std::shared_ptr<DAGNode>> &result);
};

}  // namespace minidag

#endif  // MINIDAG_GRAPH_H_
