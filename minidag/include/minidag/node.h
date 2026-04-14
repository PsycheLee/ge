/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MINIDAG_NODE_H_
#define MINIDAG_NODE_H_

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "minidag/types.h"
#include "minidag/cost.h"

namespace minidag {

class DAGEdge;

class DAGNode : public std::enable_shared_from_this<DAGNode> {
public:
    explicit DAGNode(const std::string &name, const std::string &type);
    ~DAGNode() = default;

    DAGNode(const DAGNode &) = delete;
    DAGNode &operator=(const DAGNode &) = delete;
    DAGNode(DAGNode &&) = default;
    DAGNode &operator=(DAGNode &&) = default;

    std::string GetName() const;
    void SetName(const std::string &name);
    std::string GetType() const;
    void SetType(const std::string &type);

    int64_t GetStreamId() const;
    void SetStreamId(int64_t stream_id);

    int64_t GetTopoId() const;
    void SetTopoId(int64_t topo_id);

    const NodeCost &GetCost() const;
    void SetCost(const NodeCost &cost);

    size_t GetInputCount() const;
    size_t GetOutputCount() const;
    std::vector<std::shared_ptr<DAGEdge>> GetInputEdges() const;
    std::vector<std::shared_ptr<DAGEdge>> GetOutputEdges() const;

    std::vector<std::shared_ptr<DAGNode>> GetInputNodes() const;
    std::vector<std::shared_ptr<DAGNode>> GetOutputNodes() const;

private:
    std::string name_;
    std::string type_;
    int64_t stream_id_;
    int64_t topo_id_;
    NodeCost cost_;
    std::vector<std::weak_ptr<DAGEdge>> in_edges_;
    std::vector<std::weak_ptr<DAGEdge>> out_edges_;

    friend class DAGGraph;
    void AddInputEdge(const std::shared_ptr<DAGEdge> &edge);
    void AddOutputEdge(const std::shared_ptr<DAGEdge> &edge);
};

}  // namespace minidag

#endif  // MINIDAG_NODE_H_
