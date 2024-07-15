/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "graph/partition/nodes_cluster.h"
#include <queue>
#include <sstream>
namespace ge {
void NodesCluster::AddInput(NodesCluster &input) {
  if (std::find(inputs_.cbegin(), inputs_.cend(), &input) != inputs_.cend()) {
    return;
  }
  inputs_.insert(&input);
  if (std::find(input.outputs_.cbegin(), input.outputs_.cend(), this) != input.outputs_.cend()) {
    return;
  }
  input.outputs_.insert(this);
}

void NodesCluster::AddOutput(NodesCluster &output) {
  if (std::find(outputs_.cbegin(), outputs_.cend(), &output) != outputs_.cend()) {
    return;
  }
  outputs_.insert(&output);
  if (std::find(output.inputs_.cbegin(), output.inputs_.cend(), this) != output.inputs_.cend()) {
    return;
  }
  output.inputs_.insert(this);
}

void NodesCluster::MergeFrom(NodesCluster &from) {
  nodes_.insert(nodes_.cend(), from.nodes_.cbegin(), from.nodes_.cend());
  from.inputs_.erase(this);
  from.outputs_.erase(this);
  inputs_.erase(&from);
  outputs_.erase(&from);
  auto in_clusters = from.inputs_;
  for (const auto &cluster : in_clusters) {
    cluster->RemoveOutput(from);
    cluster->AddOutput(*this);
  }
  auto out_clusters = from.outputs_;
  for (const auto &cluster : out_clusters) {
    cluster->RemoveInput(from);
    cluster->AddInput(*this);
  }
}

void NodesCluster::RemoveInput(NodesCluster &input) {
  inputs_.erase(&input);
  input.outputs_.erase(this);
}

void NodesCluster::RemoveOutput(NodesCluster &output) {
  outputs_.erase(&output);
  output.inputs_.erase(this);
}

const std::list<NodePtr> &NodesCluster::Nodes() const {
  return nodes_;
}

std::string NodesCluster::DebugString() const {
  std::stringstream ss;
  ss << "id:" << id_ << ", node_size:" << nodes_.size() << ",";
  ss << " inputs:[";
  for (const auto &cluster : inputs_) {
    ss << cluster->id_ << ",";
  }
  ss << "] outputs:[";
  for (const auto &cluster : outputs_) {
    ss << cluster->id_ << ",";
  }
  ss << "] nodes:|";
  for (const auto &node : nodes_) {
    ss << (node->GetName() + "|");
  }
  return ss.str();
}
} // namespace ge