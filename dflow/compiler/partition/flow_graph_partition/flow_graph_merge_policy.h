/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef D_GE_COMPILE_PNE_PARTITION_FLOW_GRAPH_MERGE_POLICY_H
#define D_GE_COMPILE_PNE_PARTITION_FLOW_GRAPH_MERGE_POLICY_H

#include "dflow/compiler/partition/base/merge_adjacent_policy.h"
#include "graph/debug/ge_attr_define.h"
#include "common/debug/log.h"
#include "common/checker.h"
namespace ge {
namespace {
const char_t *const kDefaultEnqueuePolicy = "FIFO";
const char_t *const kOverwritePolicy = "OVERWRITE";
constexpr int32_t kDefaultFifoDepth = 128;
constexpr int32_t kDefaultAlignedOffset = 0;
constexpr int32_t kDefaultAlignedInterval = -1;
constexpr int32_t kInvalidDepth = -1;
}  // namespace
class FlowGraphUtils {
 public:
  template <typename T>
  static graphStatus SetDefaultFlowAttr(T &obj, const int32_t def_fifo_depth, const std::string &def_enqueue_policy) {
    if (!ge::AttrUtils::SetBool(obj, ATTR_NAME_FLOW_ATTR, true)) {
      GELOGE(GRAPH_FAILED, "SetBool default attribute of _flow_attr failed.");
      return GRAPH_FAILED;
    }
    if (!ge::AttrUtils::SetInt(obj, ATTR_NAME_FLOW_ATTR_DEPTH, def_fifo_depth)) {
      GELOGE(GRAPH_FAILED, "SetInt default attribute of _flow_attr_depth failed.");
      return GRAPH_FAILED;
    }
    if (!ge::AttrUtils::SetStr(obj, ATTR_NAME_FLOW_ATTR_ENQUEUE_POLICY, def_enqueue_policy)) {
      GELOGE(GRAPH_FAILED, "SetStr default attribute of _flow_attr_enqueue_policy failed.");
      return GRAPH_FAILED;
    }
    GELOGD("Set default flow attr, depth = %d, policy = %s.", def_fifo_depth, def_enqueue_policy.c_str());
    return GRAPH_SUCCESS;
  }

  template <typename T>
  static graphStatus CheckFlowAttr(const T &obj) {
    int32_t depth = kDefaultFifoDepth;
    std::string policy(kDefaultEnqueuePolicy);
    (void)ge::AttrUtils::GetInt(obj, ATTR_NAME_FLOW_ATTR_DEPTH, depth);
    (void)ge::AttrUtils::GetStr(obj, ATTR_NAME_FLOW_ATTR_ENQUEUE_POLICY, policy);
    if (depth < 0) {
      GELOGE(GRAPH_FAILED, "[Check][FlowAttr] failed, depth=%d is invalid.", depth);
      return GRAPH_FAILED;
    }
    if ((policy != kDefaultEnqueuePolicy) && (policy != kOverwritePolicy)) {
      GELOGE(GRAPH_FAILED, "[Check][FlowAttr] failed, policy must be OVERWRITE or FIFO, but is %s.", policy.c_str());
      return GRAPH_FAILED;
    }
    return GRAPH_SUCCESS;
  }

template <typename T>
static graphStatus GetFlowAttrRaw(const T &obj, NamedAttrs &attrs, bool &has_attr) {
    (void)ge::AttrUtils::GetBool(obj, ATTR_NAME_FLOW_ATTR, has_attr);
    if (has_attr) {
        GE_ASSERT_GRAPH_SUCCESS(CheckFlowAttr(obj), "[Get][FlowAttr] failed.");
        int32_t depth = kInvalidDepth;
        std::string policy;
        bool has_depth = ge::AttrUtils::GetInt(obj, ATTR_NAME_FLOW_ATTR_DEPTH, depth);
        bool has_policy = ge::AttrUtils::GetStr(obj, ATTR_NAME_FLOW_ATTR_ENQUEUE_POLICY, policy);
        // value has check in CheckFlowAttr
        if (has_depth) {
            (void)ge::AttrUtils::SetInt(attrs, ATTR_NAME_FLOW_ATTR_DEPTH, depth);
        }
        if (has_policy) {
            (void)ge::AttrUtils::SetStr(attrs, ATTR_NAME_FLOW_ATTR_ENQUEUE_POLICY, policy);
        }
    }
    return GRAPH_SUCCESS;
}

  template <typename T>
  static graphStatus GetFlowAttr(const T &obj, NamedAttrs &attrs, bool &has_attr,
                                 const int32_t def_fifo_depth, const std::string &def_enqueue_policy) {
    (void)ge::AttrUtils::GetBool(obj, ATTR_NAME_FLOW_ATTR, has_attr);
    if (has_attr) {
      GE_ASSERT_GRAPH_SUCCESS(CheckFlowAttr(obj), "[Get][FlowAttr] failed.");
      int32_t depth = def_fifo_depth;
      std::string policy(def_enqueue_policy);
      (void)ge::AttrUtils::GetInt(obj, ATTR_NAME_FLOW_ATTR_DEPTH, depth);
      (void)ge::AttrUtils::GetStr(obj, ATTR_NAME_FLOW_ATTR_ENQUEUE_POLICY, policy);
      if (depth > 0) {
        GE_ASSERT_TRUE(ge::AttrUtils::SetInt(attrs, ATTR_NAME_FLOW_ATTR_DEPTH, depth),
                       "[Set][Int] attr = %s, val = %d failed", ATTR_NAME_FLOW_ATTR_DEPTH.c_str(), depth);
      }
      if (!policy.empty()) {
        GE_ASSERT_TRUE(ge::AttrUtils::SetStr(attrs, ATTR_NAME_FLOW_ATTR_ENQUEUE_POLICY, policy),
                       "[Set][Str] attr = %s, val = %s failed", ATTR_NAME_FLOW_ATTR_ENQUEUE_POLICY.c_str(),
                       policy.c_str());
      }
    }
    return GRAPH_SUCCESS;
  }

  template <typename T>
  static graphStatus SetFlowAttrRaw(const NamedAttrs &attrs, T &obj) {
    bool has_attr = false;
    (void)ge::AttrUtils::GetBool(obj, ATTR_NAME_FLOW_ATTR, has_attr);
    if (!has_attr) {
      (void)ge::AttrUtils::SetBool(obj, ATTR_NAME_FLOW_ATTR, true);
      int32_t depth = kInvalidDepth;
      std::string policy;
      bool has_depth = ge::AttrUtils::GetInt(attrs, ATTR_NAME_FLOW_ATTR_DEPTH, depth);
      bool has_policy = ge::AttrUtils::GetStr(attrs, ATTR_NAME_FLOW_ATTR_ENQUEUE_POLICY, policy);
      if (has_depth && (depth > 0)) {
        GE_ASSERT_TRUE(ge::AttrUtils::SetInt(obj, ATTR_NAME_FLOW_ATTR_DEPTH, depth),
                       "[Set][Int] attr = %s, val = %d failed", ATTR_NAME_FLOW_ATTR_DEPTH.c_str(), depth);
      }
      if (has_policy && !policy.empty()) {
        GE_ASSERT_TRUE(ge::AttrUtils::SetStr(obj, ATTR_NAME_FLOW_ATTR_ENQUEUE_POLICY, policy),
                       "[Set][Str] attr = %s, val = %s failed", ATTR_NAME_FLOW_ATTR_ENQUEUE_POLICY.c_str(),
                       policy.c_str());
      }
    }
    return GRAPH_SUCCESS;
  }

  template <typename T>
  static graphStatus SetFlowAttr(const NamedAttrs &attrs, T &obj,
                                 const int32_t def_fifo_depth, const std::string &def_enqueue_policy) {
    bool has_attr = false;
    (void)ge::AttrUtils::GetBool(obj, ATTR_NAME_FLOW_ATTR, has_attr);
    if (!has_attr) {
      (void)ge::AttrUtils::SetBool(obj, ATTR_NAME_FLOW_ATTR, true);
      int32_t depth = def_fifo_depth;
      std::string policy(def_enqueue_policy);
      (void)ge::AttrUtils::GetInt(attrs, ATTR_NAME_FLOW_ATTR_DEPTH, depth);
      (void)ge::AttrUtils::GetStr(attrs, ATTR_NAME_FLOW_ATTR_ENQUEUE_POLICY, policy);
      if (!ge::AttrUtils::SetBool(obj, ATTR_NAME_FLOW_ATTR, true)) {
        GELOGE(GRAPH_FAILED, "SetBool attribute of _flow_attr failed.");
        return GRAPH_FAILED;
      }
      if (!ge::AttrUtils::SetInt(obj, ATTR_NAME_FLOW_ATTR_DEPTH, depth)) {
        GELOGE(GRAPH_FAILED, "SetInt attribute of _flow_attr_depth failed.");
        return GRAPH_FAILED;
      }
      if (!ge::AttrUtils::SetStr(obj, ATTR_NAME_FLOW_ATTR_ENQUEUE_POLICY, policy)) {
        GELOGE(GRAPH_FAILED, "SetStr attribute of _flow_attr_enqueue_policy failed.");
        return GRAPH_FAILED;
      }
      GELOGD("Set flow attr, depth = %d, policy = %s.", depth, policy.c_str());
    }
    return GRAPH_SUCCESS;
  }
};

class DataFlowAlignAttr {
 public:
  DataFlowAlignAttr() = default;
  ~DataFlowAlignAttr() = default;
  DataFlowAlignAttr &SetInterval(const int32_t interval);
  DataFlowAlignAttr &SetOffset(const std::vector<int32_t> &offsets);
  bool operator==(const DataFlowAlignAttr &other) const;
 private:
  int32_t interval_ = -1;
  std::vector<int32_t> offsets_ = {0};
};

class FlowGraphMergePolicy : public MergeAdjacentPolicy {
 public:
  FlowGraphMergePolicy(const int32_t graph_queue_depth, const std::string &graph_queue_policy)
      : default_queue_depth_(graph_queue_depth), default_queue_policy_(graph_queue_policy) {};
  ~FlowGraphMergePolicy() override = default;
  // Define function on the begin of this merge turn
  graphStatus OnTurnBegin(const GraphPartitionerClusterDict &cluster_dict) override;
  // CanMerge + OnMergeCluster = TryMerge
  bool TryMerge(const NodesCluster &src, const NodesCluster &dst) override;
  std::string PolicyDebugString(const NodesCluster &cluster) override;

 private:
  struct LinkedAttrInfo {
    int32_t out_index;
    int32_t in_index;
    NamedAttrs out_attr;
    NamedAttrs in_attr;
  };
  void InitAlignAttrs(const GraphPartitionerClusterDict &cluster_dict);
  graphStatus RecordFlowLinks(const std::shared_ptr<NodesCluster> &cluster,
                              const GraphPartitionerClusterDict &cluster_dict);

  // Map record flow edge from src cluster to dst cluster attr, attr contains out->in attr
  std::unordered_map<const NodesCluster*,
                     std::unordered_map<const NodesCluster*, LinkedAttrInfo>> linked_cluster_flow_attr_;
  std::unordered_map<NodesClusterPtr, DataFlowAlignAttr> node_aligned_attr_;
  int32_t default_queue_depth_;
  std::string default_queue_policy_;
};
}  // namespace ge

#endif  // D_GE_COMPILE_PNE_PARTITION_FLOW_GRAPH_MERGE_POLICY_H
