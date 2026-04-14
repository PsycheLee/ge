/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "minidag/node.h"
#include "minidag/edge.h"

namespace minidag {

DAGNode::DAGNode(const std::string &name, const std::string &type)
    : name_(name),
      type_(type),
      stream_id_(INVALID_STREAM_ID),
      topo_id_(0),
      cost_() {}

std::string DAGNode::GetName() const {
    return name_;
}

void DAGNode::SetName(const std::string &name) {
    name_ = name;
}

std::string DAGNode::GetType() const {
    return type_;
}

void DAGNode::SetType(const std::string &type) {
    type_ = type;
}

int64_t DAGNode::GetStreamId() const {
    return stream_id_;
}

void DAGNode::SetStreamId(int64_t stream_id) {
    stream_id_ = stream_id;
}

int64_t DAGNode::GetTopoId() const {
    return topo_id_;
}

void DAGNode::SetTopoId(int64_t topo_id) {
    topo_id_ = topo_id;
}

const NodeCost &DAGNode::GetCost() const {
    return cost_;
}

void DAGNode::SetCost(const NodeCost &cost) {
    cost_ = cost;
}

size_t DAGNode::GetInputCount() const {
    return in_edges_.size();
}

size_t DAGNode::GetOutputCount() const {
    return out_edges_.size();
}

std::vector<std::shared_ptr<DAGEdge>> DAGNode::GetInputEdges() const {
    std::vector<std::shared_ptr<DAGEdge>> result;
    result.reserve(in_edges_.size());
    for (const auto &weak_edge : in_edges_) {
        auto edge = weak_edge.lock();
        if (edge) {
            result.push_back(edge);
        }
    }
    return result;
}

std::vector<std::shared_ptr<DAGEdge>> DAGNode::GetOutputEdges() const {
    std::vector<std::shared_ptr<DAGEdge>> result;
    result.reserve(out_edges_.size());
    for (const auto &weak_edge : out_edges_) {
        auto edge = weak_edge.lock();
        if (edge) {
            result.push_back(edge);
        }
    }
    return result;
}

std::vector<std::shared_ptr<DAGNode>> DAGNode::GetInputNodes() const {
    std::vector<std::shared_ptr<DAGNode>> result;
    for (const auto &weak_edge : in_edges_) {
        auto edge = weak_edge.lock();
        if (edge) {
            auto src_node = edge->GetSrcNode();
            if (src_node) {
                result.push_back(src_node);
            }
        }
    }
    return result;
}

std::vector<std::shared_ptr<DAGNode>> DAGNode::GetOutputNodes() const {
    std::vector<std::shared_ptr<DAGNode>> result;
    for (const auto &weak_edge : out_edges_) {
        auto edge = weak_edge.lock();
        if (edge) {
            auto dst_node = edge->GetDstNode();
            if (dst_node) {
                result.push_back(dst_node);
            }
        }
    }
    return result;
}

void DAGNode::AddInputEdge(const std::shared_ptr<DAGEdge> &edge) {
    in_edges_.push_back(edge);
}

void DAGNode::AddOutputEdge(const std::shared_ptr<DAGEdge> &edge) {
    out_edges_.push_back(edge);
}

}  // namespace minidag
