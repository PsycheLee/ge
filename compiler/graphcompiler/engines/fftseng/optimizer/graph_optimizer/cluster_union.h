/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef FFTS_ENGINE_OPTIMIZER_GRAPH_OPTIMIZER_CLUSTER_UNION_H_
#define FFTS_ENGINE_OPTIMIZER_GRAPH_OPTIMIZER_CLUSTER_UNION_H_

#include <list>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>
#include "inc/ffts_utils.h"
#include "common/sgt_slice_type.h"
#include "inc/ffts_type.h"
#include "inc/ffts_error_codes.h"

namespace ffts {
struct Cluster {
  explicit Cluster(size_t idx) : index(idx) {
    (void)nodes.insert(idx);
  }
  size_t index = 0;
  std::set<size_t> in_cluster;
  std::set<size_t> out_cluster;
  std::set<size_t> nodes;
  int64_t union_tensor_size = 0;
  bool is_unsupported = false;
};
using ClusterPtr = std::shared_ptr<Cluster>;

class ClusterUnion {
 public:
  ClusterUnion() {}
  virtual ~ClusterUnion() = default;
  ClusterUnion(const ClusterUnion &) = delete;
  ClusterUnion &operator = (const ClusterUnion &) = delete;
  Status UnionClusters();

 protected:
  virtual bool IsMergeable(const size_t parent_cluster, const size_t child_cluster, const size_t upper_bound) = 0;
  Status TransformResult(std::vector<std::vector<ge::NodePtr>> &node_groups) const;
  bool IsCycle(const size_t parent_cluster, const size_t child_cluster, const size_t upper_bound);

 protected:
  std::vector<ge::NodePtr> nodes_;
  std::vector<ClusterPtr> clusters_;

 private:
  void InsertEdge(const size_t parent_cluster, const size_t child_cluster);
  void RemoveEdge(const size_t parent_cluster, const size_t child_cluster);
  void MergeClusters(size_t parent_cluster, size_t child_cluster);
  bool HasSecondPath(const size_t parent_cluster, const size_t child_cluster, const size_t upper_bound) const;
};
}
#endif
