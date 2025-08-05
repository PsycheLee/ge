/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "cluster_union.h"
#include "inc/ffts_log.h"

namespace ffts {
bool ClusterUnion::IsCycle(const size_t parent_cluster, const size_t child_cluster, const size_t upper_bound) {
  if (clusters_[parent_cluster]->nodes.empty() || clusters_[child_cluster]->nodes.empty()) {
    return true;
  }
  RemoveEdge(parent_cluster, child_cluster);
  if (HasSecondPath(parent_cluster, child_cluster, upper_bound)) {
    FFTS_LOGI("Find second path from %zu to %zu.", parent_cluster, child_cluster);
    InsertEdge(parent_cluster, child_cluster);
    return true;
  }
  InsertEdge(parent_cluster, child_cluster);
  return false;
}

void ClusterUnion::InsertEdge(const size_t parent_cluster, const size_t child_cluster) {
  FFTS_CHECK(parent_cluster == child_cluster, FFTS_LOGW("Parent cluster is identical to child cluster: %zu!",
                                                        parent_cluster), return);
  FFTS_CHECK(!clusters_[parent_cluster]->out_cluster.insert(child_cluster).second,
             FFTS_LOGW("Child cluster %zu is already in the outer cluster of parent cluster %zu!",
                       child_cluster, parent_cluster), return);
  FFTS_CHECK(!clusters_[child_cluster]->in_cluster.insert(parent_cluster).second,
             FFTS_LOGW("Child cluster %zu is already in the outer cluster of parent cluster %zu!",
                       parent_cluster, child_cluster), return);
}

void ClusterUnion::RemoveEdge(const size_t parent_cluster, const size_t child_cluster) {
  FFTS_CHECK(parent_cluster == child_cluster, FFTS_LOGW("Parent cluster is identical to child cluster: %zu!",
                                                      parent_cluster), return);
  FFTS_CHECK(clusters_[parent_cluster]->out_cluster.find(child_cluster) ==
                 clusters_[parent_cluster]->out_cluster.cend(),
             FFTS_LOGW("Can not find %zu in out cluster of parent cluster %zu!",
                       child_cluster, parent_cluster), return);
  FFTS_CHECK(clusters_[child_cluster]->out_cluster.find(parent_cluster) ==
                 clusters_[parent_cluster]->in_cluster.cend(),
             FFTS_LOGW("Cannot find %zu in the child cluster %zu!",
                       parent_cluster, child_cluster), return);

  (void)clusters_[parent_cluster]->out_cluster.erase(child_cluster);
  (void)clusters_[child_cluster]->in_cluster.erase(parent_cluster);
}

void ClusterUnion::MergeClusters(size_t parent_cluster, size_t child_cluster) {
  size_t child_cluster_ori = child_cluster;
  size_t big_cluster = std::max(parent_cluster, child_cluster);
  size_t small_cluster = std::min(parent_cluster, child_cluster);
	FFTS_LOGD("MergeClusters parent_cluster:%zu, child_cluster:%zu, small_cluster:%zu, big_cluster:%zu.",
            parent_cluster, child_cluster, small_cluster, big_cluster);

  // merge nodes
  clusters_[small_cluster]->nodes.insert(clusters_[big_cluster]->nodes.cbegin(),
                                         clusters_[big_cluster]->nodes.cend());
  clusters_[big_cluster]->nodes.clear();

  clusters_[small_cluster]->in_cluster.insert(clusters_[big_cluster]->in_cluster.cbegin(),
                                              clusters_[big_cluster]->in_cluster.cend());
  clusters_[small_cluster]->out_cluster.insert(clusters_[big_cluster]->out_cluster.cbegin(),
                                               clusters_[big_cluster]->out_cluster.cend());

  RemoveEdge(parent_cluster, child_cluster_ori);

  for (const size_t in_clu : clusters_[big_cluster]->in_cluster) {
    (void)clusters_[in_clu]->out_cluster.insert(small_cluster);
    (void)clusters_[in_clu]->out_cluster.erase(big_cluster);
  }

  for (const size_t out_clu : clusters_[big_cluster]->out_cluster) {
    FFTS_LOGD("MergeClusters out_clu: %zu, big_cluster: %zu, small_cluster: %zu.",
              out_clu, big_cluster, small_cluster);
    (void)clusters_[out_clu]->in_cluster.insert(small_cluster);
    (void)clusters_[out_clu]->in_cluster.erase(big_cluster);
  }

  clusters_[small_cluster]->union_tensor_size += clusters_[big_cluster]->union_tensor_size;
}

bool ClusterUnion::HasSecondPath(const size_t parent_cluster, const size_t child_cluster,
                                 const size_t upper_bound) const {
  if (clusters_[parent_cluster]->out_cluster.empty() || clusters_[child_cluster]->in_cluster.empty()) {
    return false;
  }

  std::vector<size_t> temp_stack;
  std::set<size_t> visited;
  temp_stack.push_back(parent_cluster);

  while (!temp_stack.empty()) {
    size_t cluster = temp_stack.back();
    temp_stack.pop_back();
    auto &cur_cluster = clusters_[cluster];
    if (!visited.insert(cluster).second) {
      continue;
    }
    FFTS_CHECK(cur_cluster == nullptr, FFTS_LOGW("Current cluster is nullptr!"), return false);

    for (const auto out : cur_cluster->out_cluster) {
      if (clusters_[out]->nodes.empty()) {
        continue;
      }
      if (out == child_cluster) {
        return true;
      }
      if (out < upper_bound) {
        temp_stack.push_back(out);
      }
    }
  }
  return true;
}
// no union ??
Status ClusterUnion::UnionClusters() {
  for (size_t child_cluster = 0; child_cluster < clusters_.size(); child_cluster++) {
    auto found_cluster = clusters_[child_cluster];
    FFTS_CHECK(found_cluster == nullptr,
               FFTS_LOGW("Clusters %zuth cluster is nullptr!", child_cluster),
               return FAILED);
    FFTS_CHECK(found_cluster->nodes.empty(),
               FFTS_LOGW("Nodes of child cluster: %zu is empty!", child_cluster),
               return FAILED);
    auto in_clusters = found_cluster->in_cluster;
    std::vector<size_t> ordered_cluster(in_clusters.cbegin(), in_clusters.cend());
    std::sort(ordered_cluster.begin(), ordered_cluster.end(),
              [this](size_t parent_cluster1, size_t parent_cluster2) -> bool {
                return clusters_[parent_cluster1]->out_cluster.size() < clusters_[parent_cluster2]->out_cluster.size();
              });
    size_t child_merged = child_cluster;
    FFTS_LOGD("UnionClusters child_merged %zu.", child_merged);
    for (size_t parent_cluster : ordered_cluster) {
      FFTS_LOGD("UnionClusters IsMergeable child_merged %zu, parent_cluster:%zu.",
                child_merged, parent_cluster);
      if (IsMergeable(parent_cluster, child_merged, child_cluster)) {
        MergeClusters(parent_cluster, child_merged);
      }
    }
  }
  return SUCCESS;
}

Status ClusterUnion::TransformResult(std::vector<std::vector<ge::NodePtr>> &node_groups) const {
  node_groups.clear();
  for (const auto &cluster : clusters_) {
    FFTS_CHECK(cluster == nullptr, FFTS_LOGW("Cluster pointer is nullptr!"), return FAILED);
    if (cluster->nodes.empty()) {
      continue;
    }
    std::vector<ge::NodePtr> one_struct;
    for (const auto iter : cluster->nodes) {
      one_struct.emplace_back(nodes_[iter]);
    }
    node_groups.emplace_back(one_struct);
  }
  return SUCCESS;
}
} // namespace ffts
