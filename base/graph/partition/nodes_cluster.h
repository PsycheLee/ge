/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef D_BASE_GRAPH_PARTITION_NODES_CLUSTER_H
#define D_BASE_GRAPH_PARTITION_NODES_CLUSTER_H

#include "graph/node.h"
#include "ge/ge_api_types.h"
#include "ge/ge_api_error_codes.h"

namespace ge {
// abstract of subgraph
class NodesCluster {
 public:
  struct NodesClusterCmp {
    bool operator()(const NodesCluster *a, const NodesCluster *b) const {
      // AddInput & AddOutput has ensure a and b are not nullptr.
      return a->Id() < b->Id();
    }
  };
  NodesCluster(const NodePtr &node, const size_t id) : nodes_{node}, id_(id) {}
  virtual ~NodesCluster() = default;
  void MergeFrom(NodesCluster &from);
  void AddInput(NodesCluster &input);
  void AddOutput(NodesCluster &output);
  void RemoveInput(NodesCluster &input);
  void RemoveOutput(NodesCluster &output);
  const std::list<NodePtr> &Nodes() const;
  size_t Id() const {
    return id_;
  }
  const std::set<NodesCluster *, NodesClusterCmp> &Inputs() const {
    return inputs_;
  }
  const std::set<NodesCluster *, NodesClusterCmp> &Outputs() const {
    return outputs_;
  }
  std::string DebugString() const;
 private:
  std::list<NodePtr> nodes_; // including all nodes of this cluster
  std::set<NodesCluster *, NodesClusterCmp> inputs_; // including all inputs cluster of this cluster
  std::set<NodesCluster *, NodesClusterCmp> outputs_; // including all outputs cluster of this cluster
  size_t id_; // unique id of cluster
};
using NodesClusterPtr = std::shared_ptr<NodesCluster>;
} // namespace ge
#endif  // D_BASE_GRAPH_PARTITION_NODES_CLUSTER_H
