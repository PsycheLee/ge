/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "subgraph_union.h"
#include "cluster_union.h"
#include "inc/ffts_log.h"
#include "inc/ffts_utils.h"
#include "inc/ffts_utils.h"
#include "inc/ffts_configuration.h"
#include "graph/debug/ge_attr_define.h"
#include "rescope_utils.h"

namespace ffts {
namespace {
constexpr int64_t kHbmSize = 2147483648;
constexpr int64_t kOneHundred = 100;
constexpr size_t kMaxNodesSize = 2000;

bool IsKnownOutputEmptyNode(const ge::NodePtr &node) {
  FFTS_LOGD("Node: %s checking if all output tensors are empty.", node->GetName().c_str());
  for (const auto &output_desc_ptr : node->GetOpDesc()->GetAllOutputsDescPtr()) {
    if (output_desc_ptr == nullptr) {
      return false;
    }
    bool is_known_empty_tensor = false;
    for (auto dim : output_desc_ptr->GetShape().GetDims()) {
      if (dim == 0) {
        is_known_empty_tensor = true;
        break;
      }
    }
    if (!is_known_empty_tensor) {
      FFTS_LOGD("Node %s has a non-empty output tensor.", node->GetNamePtr());
      return false;
    }
  }
  FFTS_LOGD("Node %s has an empty output tensor.", node->GetNamePtr());
  return true;
}

bool IsNodeUnSupportFFTS(const ge::NodePtr &node) {
  FFTS_CHECK(node == nullptr, FFTS_LOGW("Node is nullptr."), return true);
  bool is_blocking_op = false;
  (void)ge::AttrUtils::GetBool(node->GetOpDesc(), ge::ATTR_NAME_IS_BLOCKING_OP, is_blocking_op);
  if (is_blocking_op) {
    return true;
  }
  bool is_ffts_unsupport_op = false;
  (void)ge::AttrUtils::GetBool(node->GetOpDesc(), ge::ATTR_NAME_IS_FFTS_UNSUPPORTED, is_ffts_unsupport_op);
  if (is_ffts_unsupport_op) {
    FFTS_LOGI("IsNodeUnSupportFFTS node: %s", node->GetName().c_str());
    return true;
  }
  int32_t unknown_shape_type_val = 0;
  int32_t aicpu_unknown_shape_type_val = 0;
  (void)ge::AttrUtils::GetInt(node->GetOpDesc(), ge::ATTR_NAME_UNKNOWN_SHAPE_TYPE, unknown_shape_type_val);
  (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kAicpuUnknownShapeType, aicpu_unknown_shape_type_val);

  if (unknown_shape_type_val == static_cast<int32_t>(ge::DEPEND_SHAPE_RANGE) ||
      unknown_shape_type_val == static_cast<int32_t>(ge::DEPEND_COMPUTE) ||
      aicpu_unknown_shape_type_val == static_cast<int32_t>(ge::DEPEND_SHAPE_RANGE) ||
      aicpu_unknown_shape_type_val == static_cast<int32_t>(ge::DEPEND_COMPUTE)) {
    return true; // third or fourth class op
  }
  if (IsKnownOutputEmptyNode(node)) {
    FFTS_LOGD("Node:%s is all outputs empty tensor.", node->GetName().c_str());
    return true;
  }
  static const std::unordered_set<std::string> op_type_list = {
      // V1 Control ops
      "LabelSet", "LabelGotoEx", "LabelSwitchByIndex",
      "StreamActive", "StreamSwitch", "MemCpyAsync", "StreamMerge", "NextIteration",
      // v2 control ops
      "While", "If", "Case", "PartitionedCall",
      // fusion op
      "FunctionOp"
  };
  return op_type_list.count(node->GetType()) > 0;
}
} // namespace

bool SubGraphUnion::IsMergeable(const size_t parent_cluster, const size_t child_cluster, const size_t upper_bound) {
  if (clusters_[parent_cluster]->nodes.empty() || clusters_[child_cluster]->nodes.empty()) {
    return false;
  }
  if (IsCycle(parent_cluster, child_cluster, upper_bound)) {
    FFTS_LOGD("IsMergeable IsCycle parent_cluster:%zu, child_cluster:%zu", parent_cluster, child_cluster);
    return false;
  }
  uint32_t hbm_ratio = Configuration::Instance().GetFftsMergeLimitHBMRatio();
  if ((clusters_[parent_cluster]->union_tensor_size + clusters_[child_cluster]->union_tensor_size >=
       hbm_ratio * kHbmSize / kOneHundred) ||
      (clusters_[parent_cluster]->nodes.size() + clusters_[child_cluster]->nodes.size() >= kMaxNodesSize)) {
    FFTS_LOGD("IsMergeable beyond hbm limit parent_cluster:%zu, child_cluster:%zu", parent_cluster, child_cluster);
    return false;
  }
  if (clusters_[parent_cluster]->is_unsupported || clusters_[child_cluster]->is_unsupported) {
    FFTS_LOGD("IsMergeable is unsupported parent_cluster:%zu, child_cluster:%zu", parent_cluster, child_cluster);
    return false;
  }
  return true;
}

Status SubGraphUnion::InitClusters()
{
  std::map<ge::NodePtr, size_t> node_map;
  size_t index = 0;

  for (const auto &node : sub_graph_->GetDirectNode()) {
    nodes_.push_back(node);
    node_map[node] = index;
    ClusterPtr cluster = nullptr;
    FFTS_MAKE_SHARED(cluster = std::make_shared<Cluster>(index), return FAILED);
    int64_t cache_size = 0;

    if (kFFTSUselessNodeTypes.count(node->GetType()) == 0) {
      CalcAllTensorSize(node, cache_size);
    }
    cluster->union_tensor_size = cache_size;
    cluster->is_unsupported = IsNodeUnSupportFFTS(node);
    clusters_.emplace_back(cluster);
    ++index;
    FFTS_LOGD("=====InitClusters cache_size:%ld index:%zu node:%s.",
              cache_size, index - 1, node->GetName().c_str());
  }

  for (const auto &node : nodes_) {
    FFTS_CHECK(node == nullptr, FFTS_LOGW("Node is nullptr!"), return FAILED);
    size_t parent_index = node_map[node];

    for (const auto &out : node->GetOutNodes()) {
      auto iter = node_map.find(out);
      if (iter == node_map.cend()) {
        continue;
      }
      size_t out_idx = iter->second;
      if (parent_index >= clusters_.size() || out_idx >= clusters_.size()) {
        return FAILED;
      }
      FFTS_CHECK(clusters_[parent_index] == nullptr,
                 FFTS_LOGW("clusters_ %zu is nullptr!", parent_index), return FAILED);
      FFTS_CHECK(clusters_[out_idx] == nullptr,
                 FFTS_LOGW("clusters_ %zu is nullptr!", out_idx), return FAILED);

      (void)clusters_[parent_index]->out_cluster.insert(out_idx);
      (void)clusters_[out_idx]->in_cluster.insert(parent_index);
    }
  }
  return SUCCESS;
}

Status SubGraphUnion::GetNodeGroups(std::vector<std::vector<ge::NodePtr>> &node_groups) {
  if (InitClusters() != SUCCESS) {
    FFTS_LOGW("Failed to construct clusters for SubGraphUnion");
    return FAILED;
  }
  if (UnionClusters() != SUCCESS) {
    FFTS_LOGW("Failed to union clusters for SubGraphUnion");
    return FAILED;
  }
  if (TransformResult(node_groups) != SUCCESS) {
    FFTS_LOGW("Failed to transform the result for SubGraphUnion");
    return FAILED;
  }
  return SUCCESS;
}
}
