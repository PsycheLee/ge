/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "node_cache_marker.h"
#include <queue>
#include "schedule_utils.h"
#include "common_utils.h"

namespace optimize::autoschedule {
// 获取对端节点的输出attr，作为当前节点的输入attr
ge::Status NodeCacheMarker::GetAscNodeInputAttr(const ge::NodePtr &node, const int32_t idx, ge::AscTensorAttr &attr) {
  const auto &asc_node = std::dynamic_pointer_cast<ge::AscNode>(node);
  GE_ASSERT_NOTNULL(asc_node);
  GE_ASSERT_TRUE(static_cast<uint32_t>(idx) < asc_node->GetAllInDataAnchorsSize());
  GE_ASSERT_NOTNULL(asc_node->GetInDataAnchor(idx));
  const auto &pre_out_anchor = asc_node->GetInDataAnchor(idx)->GetPeerOutAnchor();
  GE_ASSERT_NOTNULL(pre_out_anchor);
  GE_ASSERT_NOTNULL(pre_out_anchor->GetOwnerNode());
  const auto &pre_asc_node = std::dynamic_pointer_cast<ge::AscNode>(pre_out_anchor->GetOwnerNode());
  GE_ASSERT_NOTNULL(pre_asc_node);
  GE_ASSERT_TRUE(pre_asc_node->GetOutDataNodesSize() > static_cast<uint32_t>(pre_out_anchor->GetIdx()));
  attr = pre_asc_node->outputs[pre_out_anchor->GetIdx()].attr;
  return ge::SUCCESS;
}

bool NodeCacheMarker::IsNodeVisited(const ge::NodePtr &node) const {
  return visited_nodes_.find(node) != visited_nodes_.end();
}

void NodeCacheMarker::VisitNode(const ge::NodePtr &node) {
  visited_nodes_.insert(node);
}

void NodeCacheMarker::AddToCacheStartSet(const ge::NodePtr &node) {
  cache_start_nodes_.insert(node);
}

bool NodeCacheMarker::DoesNodeNeedCache(const vector<int64_t> &in_axis, const vector<int64_t> &out_axis,
                                        const vector<ge::Expression> &in_repeats,
                                        const vector<ge::Expression> &out_repeats,
                                        const vector<int64_t> &vec_axis) const {
  GE_ASSERT_EQ(in_axis.size(), out_axis.size());
  GE_ASSERT_EQ(in_repeats.size(), out_repeats.size());
  GE_ASSERT_EQ(in_axis.size(), in_repeats.size());

  // 构造 <轴id，是否广播轴> Map
  std::map<int64_t, bool> axis_id_brc_map;
  for (size_t i = 0UL; i < in_axis.size(); ++i) {
    axis_id_brc_map[in_axis[i]] = !ascgen_utils::ExpressEq(in_repeats[i], out_repeats[i]);  // 不相等，就是广播轴
  }

  // 若广播节点的向量化轴包含TILE_IN类型的轴，且是广播，则支持缓存
  for (const auto &axis_id : vec_axis) {
    const auto &axis = graph_.FindAxis(axis_id);
    GE_ASSERT_NOTNULL(axis);
    // 轴类型是TILE_IN
    if (axis->type != ge::Axis::kAxisTypeTileInner) {
      continue;
    }
    // 还得是广播轴
    if (axis_id_brc_map.find(axis_id) != axis_id_brc_map.end() && axis_id_brc_map[axis_id] == true) {
      return true;
    }
  }
  return false;
}

bool NodeCacheMarker::DoesNodeNeedCache(const ge::AscNodePtr &node) const {
  // 各种安全校验
  GE_ASSERT_TRUE(node->GetInDataNodesSize() > 0UL);
  GE_ASSERT_TRUE(node->GetOutDataNodesSize() > 0U);

  const auto &out_axis = node->outputs[0].attr.axis;
  const auto &out_repeats = node->outputs[0].attr.repeats;

  std::vector<int64_t> in_axis;
  std::vector<ge::Expression> in_repeats;
  if (ScheduleUtils::IsBroadcast(node) && ge::ops::IsOps<ge::ascir_op::Scalar>(node->GetInDataNodes().at(0))) {
    // Scalar+Broadcast
    in_axis.insert(in_axis.end(), out_axis.begin(), out_axis.end());
    in_repeats.resize(out_repeats.size());
    for (auto &in_repeat : in_repeats) {
      in_repeat = ge::ops::One;
    }
  } else {
    in_axis.insert(in_axis.end(), node->inputs[0].attr.axis.begin(), node->inputs[0].attr.axis.end());
    in_repeats = node->inputs[0].attr.repeats;
  }
  return DoesNodeNeedCache(in_axis, out_axis, in_repeats, out_repeats, node->outputs[0].attr.vectorized_axis);
}

bool NodeCacheMarker::DoesNodeNeedCache(const ge::NodePtr &node) const {
  const auto &asc_node = std::dynamic_pointer_cast<ge::AscNode>(node);
  GE_ASSERT_NOTNULL(asc_node);
  return DoesNodeNeedCache(asc_node);
}

bool NodeCacheMarker::DoesInlineNodeNeedCache(const ge::NodePtr &node, const int32_t brc_idx) const {
  ge::AscTensorAttr in_attr;
  GE_ASSERT_SUCCESS(GetAscNodeInputAttr(node, brc_idx, in_attr));
  ge::AscTensorAttr out_attr;
  GE_ASSERT_SUCCESS(GetAscNodeInputAttr(node, 1 - brc_idx, out_attr));

  const auto &in_axis = in_attr.axis;
  const auto &in_repeats = in_attr.repeats;
  const auto &out_axis = out_attr.axis;
  const auto &out_repeats = out_attr.repeats;
  const auto &vec_axis = in_attr.vectorized_axis;
  return DoesNodeNeedCache(in_axis, out_axis, in_repeats, out_repeats, vec_axis);
}

void NodeCacheMarker::MarkNodeCacheable(const ge::NodePtr &node) {
  const auto &asc_node = std::dynamic_pointer_cast<ge::AscNode>(node);
  if (asc_node != nullptr) {
    asc_node->attr.sched.exec_condition = ge::ExecuteCondition::kCacheBlockSplitFusedBroadcastAxis;
  }
}

/**
 * 把node及node的所有父节点标记为可缓存
 */
void NodeCacheMarker::MarkNodesCacheableBottomUp(const ge::AscNodePtr &node) {
  std::queue<ge::NodePtr> queue;
  queue.push(node);
  while (!queue.empty()) {
    const auto &tmp_node = queue.front();
    VisitNode(tmp_node);
    queue.pop();
    if (tmp_node->GetInDataNodesSize() == 0UL) {
      AddToCacheStartSet(tmp_node);
      continue;
    }
    MarkNodeCacheable(tmp_node);
    for (const auto &in_node : tmp_node->GetInDataNodes()) {
      queue.push(in_node);
    }
  }
}

void NodeCacheMarker::MarkNodesCacheableBottomUp(const ge::NodePtr &node) {
  const auto &asc_node = std::dynamic_pointer_cast<ge::AscNode>(node);
  if (asc_node != nullptr) {
    MarkNodesCacheableBottomUp(asc_node);
  }
}

void NodeCacheMarker::MarkNodesCacheableUpBottom(const ge::NodePtr &node) {
  std::queue<ge::NodePtr> queue;
  queue.push(node);
  while (!queue.empty()) {
    const auto &tmp_node = queue.front();
    queue.pop();
    for (const auto &out_node : tmp_node->GetOutDataNodes()) {
      // 若子节点为多输入，则不会缓存
      // 若子节点是Store，则不会缓存
      if (out_node->GetInDataNodesSize() != 1UL || ge::ops::IsOps<ge::ascir_op::Store>(out_node)) {
        continue;
      }
      // 否则，若没有标记缓存，则将其标记为缓存，并加入队列继续遍历子节点
      if (!ascgen_utils::IsNodeCacheable(out_node)) {
        MarkNodeCacheable(out_node);
      }
      queue.push(out_node);
    }
  }
}

ge::Status NodeCacheMarker::ReverseDfsCacheNode(const ge::NodePtr &ge_node) {
  if (ScheduleUtils::IsIOBuffer(ge_node) || ge_node->GetInDataNodesSize() == 0UL) {
    return ge::SUCCESS;
  }
  if (IsNodeVisited(ge_node)) {
    return ge::SUCCESS;
  }
  VisitNode(ge_node);

  const auto &node = std::dynamic_pointer_cast<ge::AscNode>(ge_node);
  GE_ASSERT_NOTNULL(node);
  const auto &pre_in_node = std::dynamic_pointer_cast<ge::AscNode>(node->GetInDataNodes().at(0UL));
  GE_ASSERT_NOTNULL(pre_in_node);
  // Stage1，step2: 处理RemovePad节点
  if (ScheduleUtils::IsRemovePad(node) && ScheduleUtils::IsBroadcast(pre_in_node) && DoesNodeNeedCache(pre_in_node)) {
    MarkNodesCacheableBottomUp(node);
    GELOGD("Graph(%s) RemovePad(%s) supports brc cache.", graph_.GetName().c_str(), node->GetNamePtr());
    return ge::SUCCESS;
  }
  // Stage1，step3: 处理Broadcast节点
  if (ScheduleUtils::IsBroadcast(node) && DoesNodeNeedCache(node)) {
    MarkNodesCacheableBottomUp(node);
    return ge::SUCCESS;
  }
  // Stage1，step4: 处理brc inline节点（
  // 本功能执行是在生成通用模板之后，生成inline模板之前，因此实际暂无inline场景，此处先支持。）
  const int32_t brc_idx = ascgen_utils::GetBrcInlineIndex(node);
  if (brc_idx != ascgen_utils::NOT_SUPPORT_BRC_INLINE && DoesInlineNodeNeedCache(node, brc_idx)) {
    MarkNodesCacheableBottomUp(node->GetInDataNodes().at(brc_idx));
    return ge::SUCCESS;
  }
  // Stage1，其他节点
  for (const auto &in_node : node->GetInDataNodes()) {
    GE_WARN_ASSERT(ReverseDfsCacheNode(in_node) == ge::SUCCESS);
  }
  return ge::SUCCESS;
}

/**
 * 标记每个节点是否需要缓存（输出），逻辑分为两个阶段：\n
 * 阶段一：倒序查找
 *   1. 倒序深度遍历每个模板的每个节点; \n
 *   2. 若遇到RemovePad节点，其输入只有1个且为Broadcast节点，且满足缓存条件，则将RemovePad及其所有父节点标记为可缓存，
 *      把RemovePad的root节点保存至StartNodesSet; \n
 *   3. 若遇到Broadcast节点，其输入只有1个且满足缓存条件，则将Broadcast及其所有父节点标记为可缓存，
 *      把Broadcast的root节点保存至StartNodesSet; \n
 *   4.
 * 若遇到两输入且其中一路存在隐式广播，则检查广播这一路是否满足缓存条件（记为A），若满足则将A及其所有父节点标记为可缓存，
 *      把A的root节点保存至StartNodesSet. \n
 * 阶段二：正向刷新
 *   1. 遍历StartNodesSet，若其子节点输入个数为1，且未被标记缓存，则标记为可缓存。
 */
ge::Status NodeCacheMarker::MarkIfNodeNeedsCache() {
  // Stage1，step1: 倒序查找，先收集所有的Store节点，因为Output只有1个输入且必定是Store
  std::vector<ge::NodePtr> store_nodes;
  for (const auto &node : graph_.GetAllNodes()) {
    if (ScheduleUtils::IsStore(node)) {
      store_nodes.push_back(node);
    }
  }
  if (store_nodes.empty()) {
    GELOGD("Graph(%s) has no store node, return.", graph_.GetName().c_str());
    return ge::SUCCESS;
  }
  visited_nodes_.clear();
  cache_start_nodes_.clear();
  for (const auto &node : store_nodes) {
    GE_WARN_ASSERT(ReverseDfsCacheNode(node) == ge::SUCCESS);
  }

  // Stage2，正向刷新
  for (const auto &node : cache_start_nodes_) {
    MarkNodesCacheableUpBottom(node);
  }
  return ge::SUCCESS;
}

}  // namespace optimize::autoschedule
