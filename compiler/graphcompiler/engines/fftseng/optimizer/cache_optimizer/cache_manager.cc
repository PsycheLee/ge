/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "cache_manager.h"
#include <unordered_map>
#include "inc/ffts_log.h"
#include "inc/ffts_utils.h"
#include "inc/ffts_type.h"
#include "graph/debug/ge_attr_define.h"
#include "graph/utils/graph_utils.h"
#include "common/aicore_util_constants.h"
#include "common/sgt_slice_type.h"
#include "common/string_utils.h"
#include "inc/ffts_configuration.h"
#include "graph/utils/tensor_utils.h"

namespace ffts {
const int64_t kMaxCacheSize = 201326592;
const int64_t kMaxPersistentCacheSize = kMaxCacheSize >> 1;
const string kBackWard = "_backward";
const string kGradients = "gradients";
const string kGrad = "Grad";
const uint64_t kInnerWriteBackUpBound = 1;
const uint32_t kOutputDeleted = 1;
const uint32_t kScopeCount = 2;
CacheManager::CacheManager() { }

CacheManager::~CacheManager() { }

void CacheManager::SetPersistWeightForGraph(ge::ComputeGraph& graph) {
  PartitionToDataNodeMap partition_datanode_map;
  partition_datanode_map.clear();
  for (auto &node : graph.GetDirectNode()) {
    if (node == nullptr || kWeightTypes.count(node->GetType()) <= 0) {
      continue;
    }
    SetPersistScopeIds(node, partition_datanode_map);
  }
}

void CacheManager::FindDataNodeAcrossMap(PartitionToDataNodeMap &part_data_maps,
                                         const ge::NodePtr &owner_node,
                                         const ge::InDataAnchorPtr &in_anchor,
                                         ge::NodePtr &pair_data_node,
                                         bool &find_data_node) {
  const auto &iter = part_data_maps.find(owner_node);
  if (iter != part_data_maps.end()) {
    const auto &data_node_map = iter->second;
    const auto &anchor_idx = in_anchor->GetIdx();
    const auto &idx_node_iter = data_node_map.find(anchor_idx);
    if (idx_node_iter != data_node_map.end()) {
      find_data_node = true;
      pair_data_node = idx_node_iter->second;
    }
  }
}

void CacheManager::CreatDataNodeMapAndFindAcrossSubgraph(const ge::NodePtr &owner_node,
                                                         const ge::OpDescPtr &owner_node_op_desc,
                                                         PartitionToDataNodeMap &part_data_maps,
                                                         const ge::InDataAnchorPtr &in_anchor,
                                                         ge::NodePtr &pair_data_node) {
  FFTS_LOGD("CreatDataNodeMapAcrossSubgraph Enter");
  std::string sub_graph_name = owner_node_op_desc->GetSubgraphInstanceName(0);
  FFTS_CHECK(sub_graph_name.empty(), FFTS_LOGW("Get sub_graph_name failed"), return);
  auto ai_graph = owner_node->GetOwnerComputeGraph();
  FFTS_CHECK(ai_graph == nullptr, FFTS_LOGW("Get ai_graph failed"), return);
  auto root_graph = ge::GraphUtils::FindRootGraph(ai_graph);
  FFTS_CHECK(root_graph == nullptr, FFTS_LOGW("Get root_graph failed"), return);
  auto sgt_graph = root_graph->GetSubgraph(sub_graph_name);
  FFTS_CHECK(sgt_graph == nullptr, FFTS_LOGW("Get sgt_graph failed"), return);

  for (auto &tmp_node : sgt_graph->GetDirectNode()) {
    int64_t ref_i;
    FFTS_CHECK(tmp_node == nullptr, FFTS_LOGW("tmp_mode is nullptr."), return);
    if ((tmp_node->GetType() == DATA) &&
        (ge::AttrUtils::GetInt(tmp_node->GetOpDesc(), ge::ATTR_NAME_PARENT_NODE_INDEX, ref_i))) {
      auto iter = part_data_maps.find(owner_node);
      if (iter == part_data_maps.end()) {
        part_data_maps[owner_node].emplace(ref_i, tmp_node);
      } else {
        iter->second.emplace(ref_i, tmp_node);
      }
      if (in_anchor->GetIdx() == ref_i) {
        pair_data_node = tmp_node;
      }
      FFTS_LOGD("Creat map between partitionencall (node [%s] parent_idx [%ld]) and data_node [%s]",
                owner_node_op_desc->GetName().c_str(), ref_i, tmp_node->GetName().c_str());
    }
  }
}

void CacheManager::CalculatePersistScopeIdsImpl(const ge::NodePtr &pair_data_node,
                                                std::unordered_map<uint32_t, uint32_t> &scope_count) {
  FFTS_CHECK(pair_data_node == nullptr, FE_LOGW("pair_data_node null"), return);
  for (const auto &out_data_node : pair_data_node->GetOutDataNodes()) {
    FFTS_CHECK(out_data_node == nullptr, FE_LOGW("out_data_node null"), return);
    auto out_data_op_desc = out_data_node->GetOpDesc();
    uint32_t thread_scope_id;
    FFTS_LOGD("Data node [%s]'s peer node is [%s].", pair_data_node->GetName().c_str(),
              out_data_node->GetName().c_str());
    if (!ge::AttrUtils::GetInt(out_data_op_desc, ge::ATTR_NAME_THREAD_SCOPE_ID, thread_scope_id)) {
      continue;
    }
    auto iter = scope_count.find(thread_scope_id);
    if (iter == scope_count.end()) {
      scope_count[thread_scope_id] = 1;
    } else {
      ++iter->second;
    }
  }
}

void CacheManager::CalculatePersistScopeIds(const ge::NodePtr &real_node,
                                            std::unordered_map<uint32_t, uint32_t> &scope_count,
                                            PartitionToDataNodeMap &part_data_maps) {
  for (const auto &out_anchor : real_node->GetAllOutDataAnchors()) {
    FFTS_CHECK(out_anchor == nullptr, FFTS_LOGW("out_anchor is nullptr."), return);
    for (const auto &in_anchor : out_anchor->GetPeerInDataAnchors()) {
      FFTS_CHECK(in_anchor == nullptr, FFTS_LOGW("in_anchors is nullptr."), return);
      auto owner_node = in_anchor->GetOwnerNode();
      FFTS_CHECK(owner_node == nullptr, FFTS_LOGW("The owner_node is nullptr."), return);
      auto owner_node_op_desc = owner_node->GetOpDesc();
      FFTS_CHECK(owner_node_op_desc == nullptr, FFTS_LOGW("owner_node_op_desc is nullptr."), return);
      if (owner_node_op_desc->GetType() != PARTITIONEDCALL) {
        continue;
      }
      uint32_t thread_scope_id = 0xFFFFFFFF;
      if (!ge::AttrUtils::GetInt(owner_node_op_desc, kPartitionScopeId, thread_scope_id) ||
          thread_scope_id == 0xFFFFFFFF) {
        FFTS_LOGW("Unexpected thread_scope_id: %u", thread_scope_id);
        continue;
      }
      const auto &iter = scope_count.find(thread_scope_id);
      if (iter != scope_count.end() && iter->second >= kScopeCount) {
        continue;
      }
      FFTS_LOGD("Weight node [%s, %s]'s output node is [%s, %s], with input index [%d].",
                real_node->GetName().c_str(),
                real_node->GetType().c_str(),
                owner_node_op_desc->GetName().c_str(),
                owner_node_op_desc->GetType().c_str(),
                in_anchor->GetIdx());

      ge::NodePtr pair_data_node = nullptr;
      bool find_data_node = false;

      FindDataNodeAcrossMap(part_data_maps, owner_node, in_anchor, pair_data_node, find_data_node);
      if (!find_data_node) {
        CreatDataNodeMapAndFindAcrossSubgraph(owner_node, owner_node_op_desc,
                                              part_data_maps, in_anchor, pair_data_node);
      }
      CalculatePersistScopeIdsImpl(pair_data_node, scope_count);
    }
  }
}

void CacheManager::SetPersistScopeIds(const ge::NodePtr &node, PartitionToDataNodeMap &part_data_maps) {
  ge::NodePtr real_node = node;
  FFTS_LOGD("Check whether weight %s needs to be persistent on real_node %s.", node->GetName().c_str(),
            real_node->GetName().c_str());

  FFTS_CHECK(real_node->GetOutDataNodes().size() == 0, FFTS_LOGD("real_node output size is 0"), return);
  std::unordered_map<uint32_t, uint32_t> scope_count;
  CalculatePersistScopeIds(real_node, scope_count, part_data_maps);
  vector<uint32_t> persist_scope_ids;
  for (auto &ele : scope_count) {
    if (ele.second >= kPersistThreshold) {
      persist_scope_ids.emplace_back(ele.first);
    }
  }
  if (!persist_scope_ids.empty()) {
    auto real_op_desc = real_node->GetOpDesc();
    FFTS_CHECK(real_op_desc == nullptr, FE_LOGW("real_op_desc is null"), return);
    (void)ge::AttrUtils::SetListInt(real_op_desc, kCachePersistScopeIds, persist_scope_ids);
    FFTS_LOGD("%s(place holder %s) need persist in scope %s",
              real_op_desc->GetName().c_str(), node->GetName().c_str(),
              fe::StringUtils::IntegerVecToString(persist_scope_ids).c_str());
  }
}

static void SetPersistAttr(const ge::NodePtr &node, int64_t max_cache_size, uint32_t persist_id) {
  auto owner_sub_graph = node->GetOwnerComputeGraph();
  FFTS_CHECK(owner_sub_graph == nullptr, FFTS_LOGW("owner_sub_graph is nullptr."), return);
  auto function_node = owner_sub_graph->GetParentNode();
  if (function_node == nullptr) {
    return;
  }
  auto op_desc = function_node->GetOpDesc();
  int64_t ori_max_cache_size = 0;
  (void)ge::AttrUtils::GetInt(op_desc, kCachePersistSize, ori_max_cache_size);
  if (max_cache_size > ori_max_cache_size) {
    FFTS_LOGD("Set persistent ID %u with size %ld for function operation %s.", persist_id, max_cache_size, op_desc->GetName().c_str());
    (void)ge::AttrUtils::SetInt(op_desc, kCachePersist, persist_id);
    (void)ge::AttrUtils::SetInt(op_desc, kCachePersistSize, max_cache_size);
  } else {
    FFTS_LOGD("Keeping the original tensor size %ld for function operation %s.", ori_max_cache_size, op_desc->GetName().c_str());
  }
}

void CacheManager::HandleCachePersist(ge::NodePtr &node) {
  uint32_t thread_scope_id = 0;
  if (node == nullptr || (!ge::AttrUtils::GetInt(node->GetOpDesc(), ge::ATTR_NAME_THREAD_SCOPE_ID, thread_scope_id) &&
                          !ge::AttrUtils::GetInt(node->GetOpDesc(), kPartitionScopeId, thread_scope_id))) {
    return;
  }

  /* WARNING: If all the thread scopes which need persistent have the
   * following ids:
   * n, n+8, n+16..., then the persist id will not be discrete. */
  uint32_t persist_id = (thread_scope_id % kMaxPersistNum);
  FFTS_LOGD("Handle node %s, scope id %u, persist id %u.", node->GetName().c_str(), thread_scope_id, persist_id);
  bool need_persist = false;
  int64_t max_cache_size = 0;
  for (uint32_t i = 0; i < node->GetAllInDataAnchorsSize(); i++) {
    ge::NodePtr peer_out_node;
    bool is_weight = IsPeerOutWeight(node, static_cast<int>(i), peer_out_node);
    if (!is_weight || peer_out_node == nullptr) {
      FFTS_LOGD("Skip input %u of node %s.", i, node->GetName().c_str());
      continue;
    }
    vector<uint32_t> ids;
    (void)ge::AttrUtils::GetListInt(peer_out_node->GetOpDesc(), kCachePersistScopeIds, ids);
    if (ids.empty()) {
      FFTS_LOGD("The peer const %s does not have more than one peer output.", peer_out_node->GetName().c_str());
      continue;
    }

    FFTS_LOGD("Node %s persists, ID %s.", node->GetName().c_str(), fe::StringUtils::IntegerVecToString(ids).c_str());
    if (std::find(ids.begin(), ids.end(), thread_scope_id) != ids.end()) {
      auto tensor_desc = node->GetOpDesc()->MutableInputDesc(i);
      FFTS_CHECK(tensor_desc == nullptr, FFTS_LOGW("tensor_desc is nullptr."), return);
      auto data_type = tensor_desc->GetDataType();
      int64_t tensor_data_size = tensor_desc->MutableShape().GetShapeSize() * ge::GetSizeByDataType(data_type);
      if (max_cache_size < tensor_data_size) {
        max_cache_size = tensor_data_size;
      }

      (void)ge::AttrUtils::SetInt(tensor_desc, kCachePersist, persist_id);
      need_persist = true;
    }
  }
  /* Sgt sliced nodes must be in a function sub graph.
   * So their owner graph is the function sub graph.
   * Here we set the persist id on owner graph so when
   * generating task we do not need to search in the
   * whole subgraph. */
  if (max_cache_size > kMaxPersistentCacheSize) {
    FFTS_LOGD("Weight size %ld is larger than max cache persistent size %ld.",
              max_cache_size, kMaxPersistentCacheSize);
    max_cache_size = kMaxPersistentCacheSize;
  }

  if (need_persist) {
    SetPersistAttr(node, max_cache_size, persist_id);
  }
}

static bool IsForwardWardOp(const ge::OpDescPtr &op) {
  bool backward = false;
  (void)ge::AttrUtils::GetBool(op, kBackWard, backward);
  if (!backward && op->GetName().find(kGradients) == string::npos &&
      op->GetType().find(kGrad) == string::npos) {
    return true;
  }

  return false;
}

static bool IsFirstSliceOp(const ge::OpDescPtr &op) {
  ffts::ThreadSliceMapPtr slice_info_ptr = nullptr;
  slice_info_ptr = op->TryGetExtAttr(kAttrSgtStructInfo, slice_info_ptr);
  if (slice_info_ptr == nullptr) {
    return false;
  }
  if (slice_info_ptr->thread_id == 0) {
    return true;
  }

  return false;
}

static void SetPrefetchInThreadScope(const ge::OpDescPtr &op, const ge::NodePtr &peer_node,
                              const size_t &i, size_t data_size, uint64_t &prefetch_enable_bm) {
  if (data_size > Configuration::Instance().GetInnerPrefetchDataSizeUpperTh() ||
      data_size < Configuration::Instance().GetInnerPrefetchDataSizeLowerTh()) {
    FFTS_LOGD("Cannot do prefetch for input %zu of node %s and peer %s, size %zu.", i, op->GetName().c_str(),
              peer_node->GetName().c_str(), data_size);
    return;
  }
  bool backward_this = false;
  (void)ge::AttrUtils::GetBool(op, kBackWard, backward_this);
  bool is_first_slice_op = IsFirstSliceOp(op);
  if (backward_this && is_first_slice_op && IsForwardWardOp(peer_node->GetOpDesc())) {
    SetBitOne(i, prefetch_enable_bm);
    FFTS_LOGD("prefetch bm for input %zu of node %s, peer %s is %lu.", i, op->GetName().c_str(),
              peer_node->GetName().c_str(), prefetch_enable_bm);
  } else {
    FFTS_LOGD("Do not perform inner prefetch for node %s. Backward flag = %d, first slice = %d.", op->GetName().c_str(),
              backward_this, is_first_slice_op);
  }
}

static bool NeedOutterPrefetch(const ge::NodePtr &node, const ge::NodePtr &peer_node, size_t data_size) {
  if (data_size > Configuration::Instance().GetOuterPrefetchDataSizeUpperTh() ||
      data_size < Configuration::Instance().GetOuterPrefetchDataSizeLowerTh()) {
    FFTS_LOGD("Cannot perform prefetch for outer input node '%s' with peer '%s', size %zu.",
              node->GetName().c_str(), peer_node->GetName().c_str(), data_size);
    return false;
  }
  ffts::ThreadSliceMapPtr slice_info_ptr = nullptr;
  slice_info_ptr = node->GetOpDesc()->TryGetExtAttr(kAttrSgtStructInfo, slice_info_ptr);
  if (slice_info_ptr == nullptr) {
    return true;
  }

  bool matched = false;
  ge::NodePtr real_peer_node = peer_node;
  IsNodeSpecificType(kWeightTypes, real_peer_node, matched);
  auto real_peer_out_size = real_peer_node->GetOutDataNodes().size();
  FFTS_LOGD("Peer node for %s is %s, type %s, ref %zu.", node->GetName().c_str(),
            real_peer_node->GetName().c_str(), real_peer_node->GetType().c_str(), real_peer_out_size);
  if (real_peer_out_size == 1) {
    return true;
  }

  /* If a weight is shared between threads, only do prefetch for the first slice.
   * And the reset slice can also use them because the data will be very linkly
   * stored in the cache. We do this to reduce redundant prefetch. */
  if (matched && real_peer_out_size > 1) {
    if (slice_info_ptr->thread_id == 0) {
      return true;
    }
  }
  return false;
}

static Status SetPrefetchBitmap(const ge::NodePtr &node) {
  FFTS_CHECK_NOTNULL(node);
  uint32_t curr_id = 0;
  auto node_name = node->GetName();
  if (!ge::AttrUtils::GetInt(node->GetOpDesc(), ge::ATTR_NAME_THREAD_SCOPE_ID, curr_id)) {
    FFTS_LOGD("Node %s is not a sgt sliced node.", node_name.c_str());
    return SUCCESS;
  }

  FFTS_LOGD("Start check prefetch operation for node %s with id %u.", node_name.c_str(), curr_id);
  size_t input_size = node->GetAllInDataAnchors().size();
  auto op = node->GetOpDesc();
  uint64_t prefetch_enable_bm = 0;
  for (size_t i = 0; i < input_size && i < kMaxCacheOperationSize; i++) {
    auto in_anchor = node->GetInDataAnchor((static_cast<int>(i)));
    FFTS_CHECK_NOTNULL(in_anchor);
    auto peer_out_anchor = in_anchor->GetPeerOutAnchor();
    if (peer_out_anchor == nullptr ||
        peer_out_anchor->GetOwnerNode() == nullptr) {
      continue;
    }

    auto peer_node = peer_out_anchor->GetOwnerNode();
    uint32_t peer_id = 0;
    auto tensor_desc = op->GetInputDescPtr(i);
    int64_t tensor_size = 0;
    FFTS_CHECK_NOTNULL(tensor_desc);
    ge::TensorUtils::GetSize(*tensor_desc, tensor_size);
    if (tensor_size < 0) {
      tensor_size = 0;
    }
    size_t data_size = GetSizeInBytes(tensor_size, tensor_desc->GetDataType());

    /* If peer id does not exist or it is not equal to current node's id, which means
     * they belong to two different sgt subgraph, we need to do
     * prefetch operation. */
    FFTS_CHECK_NOTNULL(peer_node);
    if (!ge::AttrUtils::GetInt(peer_node->GetOpDesc(), ge::ATTR_NAME_THREAD_SCOPE_ID, peer_id) ||
        curr_id != peer_id) {
      if (NeedOutterPrefetch(node, peer_node, data_size)) {
        SetBitOne(i, prefetch_enable_bm);
        FFTS_LOGD("prefetch bm for input %zu of node %s, peer %s is %lu.",
                  i, node_name.c_str(), peer_node->GetName().c_str(), prefetch_enable_bm);
      } else {
        FFTS_LOGD("Node %s is not the first slice; no need for prefetch.", node_name.c_str());
      }
    } else {
      SetPrefetchInThreadScope(op, peer_node, i, data_size, prefetch_enable_bm);
    }
  }
  if (prefetch_enable_bm != 0) {
    (void)ge::AttrUtils::SetInt(op, kPrefetchEnableBm, prefetch_enable_bm);
  }
  return SUCCESS;
}

static bool IsSubGraphBoundary(const ge::NodePtr &phony_concat, uint32_t curr_id) {
  (void)curr_id;
  if (!IsPhonyOp(phony_concat->GetOpDesc())) {
    return false;
  }

  FFTS_LOGD("Check whether the task op '%s' is not a boundary op.", phony_concat->GetName().c_str());
  for (const auto &peer_node : phony_concat->GetOutAllNodes()) {
    FFTS_CHECK(peer_node == nullptr, FFTS_LOGW("peer_node is nullptr"), return false);
    ge::OpDescPtr peer_node_desc = peer_node->GetOpDesc();
    if (peer_node_desc == nullptr) {
      return false;
    }
    if (peer_node_desc->GetType() == "NetOutput") {
      return true;
    }
  }
  FFTS_LOGD("No task op %s is not a boundary op.", phony_concat->GetName().c_str());
  return false;
}

const uint64_t kM1  = 0x5555555555555555;
const uint64_t kM2  = 0x3333333333333333;
const uint64_t kM4  = 0x0f0f0f0f0f0f0f0f;
const uint64_t kRightShift1 = 1;
const uint64_t kRightShift2 = 2;
const uint64_t kRightShift4 = 4;
const uint64_t kRightShift8 = 8;
const uint64_t kRightShift16 = 16;
const uint64_t kRightShift32 = 32;

static uint64_t CountBits(uint64_t x)
{
  x -= (x >> kRightShift1) & kM1;
  x = (x & kM2) + ((x >> kRightShift2) & kM2);
  x = (x + (x >> kRightShift4)) & kM4;
  x += x >>  kRightShift8;
  x += x >> kRightShift16;
  x += x >> kRightShift32;
  return x & 0x7f;
}

static void SetWriteBackInThreadScope(const ge::NodePtr &node, const ge::NodePtr &peer_in_node,
                               const size_t &i, CACHE_OPERATION &operation) {
  bool backward_peer_in = false;
  (void)ge::AttrUtils::GetBool(peer_in_node->GetOpDesc(), kBackWard, backward_peer_in);
  if (operation == CACHE_OPERATION::CACHE_OPERATION_BOTTOM &&
      IsForwardWardOp(node->GetOpDesc()) && backward_peer_in) {
    operation = CACHE_OPERATION::INNER_WRITE_BACK;
    FFTS_LOGD("Data from %s needs to be written back to the backward node %s.",
              node->GetName().c_str(), peer_in_node->GetName().c_str());
  } else {
    FFTS_LOGD("Output %zu of node %s, peer %s does not require inner writeback. Peer backward = %d.",
              i, node->GetName().c_str(), peer_in_node->GetName().c_str(), backward_peer_in);
  }
}

static void CheckInnerWriteBackCount(const ge::NodePtr &node, uint64_t &write_back_bm,
                              uint64_t &inner_write_back_bm, uint64_t &invalidate_bm) {
  uint64_t inner_write_back_counts = CountBits(inner_write_back_bm);
  FFTS_LOGD("Inner write back counts are %lu.",
            inner_write_back_counts);

  if (inner_write_back_counts <= kInnerWriteBackUpBound) {
    write_back_bm = write_back_bm | inner_write_back_bm;
    FFTS_LOGD("Perform inner write back for node %s.", node->GetName().c_str());
  }

  invalidate_bm = invalidate_bm | inner_write_back_bm;
  (void)ge::AttrUtils::SetInt(node->GetOpDesc(), kWriteBackBm, write_back_bm);
  (void)ge::AttrUtils::SetInt(node->GetOpDesc(), kInvalidateBm, invalidate_bm);
}

static bool IsInputOnlyOneData(const ge::NodePtr &node) {
  auto in_data_nodes = node->GetInDataNodes();
  if (in_data_nodes.size() == 1 && IsRootGraphData(in_data_nodes.at(0)->GetType())) {
    return true;
  }

  return false;
}

static Status GetCmoTypeForPeerIns(const ge::NodePtr &node,
                                   const size_t &i,
                                   const uint32_t &curr_id,
                                   const bool &input_only_one_data,
                                   CACHE_OPERATION &operation) {
  auto out_anchor = node->GetOutDataAnchor((static_cast<int>(i)));
  if (out_anchor == nullptr) {
    return NOT_CHANGED;
  }
  /* If one of the peer in node is from different thread scope, we
   * need to write back the output value from cache to ddr.
   * If all the peer in nodes are from same thread scope, we
   * need to set a consumer count for this output's data context. */
  
  if (out_anchor->GetPeerInDataAnchors().empty()) {
    operation = CACHE_OPERATION::WRITE_BACK;
  } else {
    std::vector<int32_t> ref_port_index;
    const auto &output_desc = node->GetOpDesc()->MutableOutputDesc(i);
    if (ge::AttrUtils::GetListInt(output_desc, ffts::kAttrRefPortIndex, ref_port_index) && !ref_port_index.empty()) {
      FFTS_LOGD("Cannot perform writeback for output %zu of %s because it has a ref attribute.", i, node->GetName().c_str());
      return NOT_CHANGED;
    }
  }
  ge::NodePtr peer_in_node = nullptr;
  for (const auto &peer_in_anchor : out_anchor->GetPeerInDataAnchors()) {
    if (peer_in_anchor == nullptr || peer_in_anchor->GetOwnerNode() == nullptr) {
      continue;
    }
    peer_in_node = peer_in_anchor->GetOwnerNode();
    /* PhonyConcat is no-task node, we need to penetrate through it
     * and find the next node of PhonyConcat.
     * If the PhonyConcat is sub-graph boundary, we need writeback;
     * We assume there is no case where two PhonyConcat are directly
     * connected to each other. A-> PhonyConcat -> PhonyConcat */
    FFTS_CHECK(node->GetOpDesc()->GetOutputDescPtr(i) == nullptr, FFTS_LOGE("node->GetOpDesc()->GetOutputDescPtr(i) is nullptr."), return NOT_CHANGED);
    auto shape_size = node->GetOpDesc()->GetOutputDescPtr(i)->GetShape().GetShapeSize();
    shape_size = (shape_size < 0) ? 0 : shape_size;
    size_t data_size = GetSizeInBytes(shape_size, node->GetOpDesc()->GetOutputDescPtr(i)->GetDataType());
    if (data_size > Configuration::Instance().GetWriteBackDataSizeHigherTh() ||
        data_size < Configuration::Instance().GetWriteBackDataSizeLowerTh()) {
      FFTS_LOGD("Cannot perform writeback for output %zu of %s and %s because the size is %zu.",
                i, node->GetName().c_str(), peer_in_node->GetName().c_str(), data_size);
      return NOT_CHANGED;
    }
    uint32_t peer_id = 0;
    bool outter_write_back_flag = IsSubGraphBoundary(peer_in_node, curr_id) ||
      (!ge::AttrUtils::GetInt(peer_in_node->GetOpDesc(), ge::ATTR_NAME_THREAD_SCOPE_ID, peer_id) || curr_id != peer_id);
    if (outter_write_back_flag) {
      operation = CACHE_OPERATION::WRITE_BACK;
      break;
    } else if (!input_only_one_data) {
      /* If the input of node only contains data, we do not do writeback, because the data
       * will be used immediately. */
      SetWriteBackInThreadScope(node, peer_in_node, i, operation);
    }
    if (operation != CACHE_OPERATION::CACHE_OPERATION_BOTTOM) {
      continue;
    }
    bool no_padding_continuous_input_flag = false;
    (void)ge::AttrUtils::GetBool(peer_in_node->GetOpDesc(), ge::ATTR_NAME_NOPADDING_CONTINUOUS_INPUT,
                                 no_padding_continuous_input_flag);
    /*
     * For mem comtinuous op, we just invalidate the first slice op, others slice op's out tensor data will be
     * invalidate through the first op, In this way, we can reduce the num of invalid ctx
     */
    if (no_padding_continuous_input_flag) {
      if (peer_in_anchor->GetIdx() != 0) {
        FFTS_LOGD("Do not need writeback for output %zu of %s because it is connected by mem continue op %s.",
                  i, node->GetName().c_str(), peer_in_node->GetName().c_str());
        return NOT_CHANGED;
      }
      (void)ge::AttrUtils::SetBool(node->GetOpDesc(), kFftsFirstSliceFlag, true);
    }
  }
  return SUCCESS;
}

static Status SetInvalidateAndWriteBack(const ge::NodePtr &node) {
  uint32_t curr_id = 0;
  if (!ge::AttrUtils::GetInt(node->GetOpDesc(), ge::ATTR_NAME_THREAD_SCOPE_ID, curr_id)) {
    return SUCCESS;
  }

  ffts::ThreadSliceMapPtr  slice_info_ptr = nullptr;
  slice_info_ptr = node->GetOpDesc()->TryGetExtAttr(ffts::kAttrSgtStructInfo, slice_info_ptr);
  bool input_only_one_data = IsInputOnlyOneData(node);
  FFTS_LOGD("Start checking output cache operation for node %s. The input_only_one_data flag is %d.",
            node->GetName().c_str(), input_only_one_data);
  size_t output_size = node->GetAllOutDataAnchorsSize();
  uint64_t write_back_bm = 0;
  uint64_t inner_write_back_bm = 0;
  uint64_t invalidate_bm = 0;
  std::vector<uint32_t> deleted_output_index;
  ge::AttrUtils::GetListInt(node->GetOpDesc(), "_deleted_atomic_output_index", deleted_output_index);

  for (size_t i = 0; i < output_size && i < kMaxCacheOperationSize; i++) {
    CACHE_OPERATION operation = CACHE_OPERATION::CACHE_OPERATION_BOTTOM;
    if (GetCmoTypeForPeerIns(node, i, curr_id, input_only_one_data, operation) == NOT_CHANGED) {
      continue;
    }

    if (operation == CACHE_OPERATION::WRITE_BACK) {
      SetBitOne(i, write_back_bm);
      FFTS_LOGD("Write back bm for output %zu of node %s is %lu.", i, node->GetName().c_str(), write_back_bm);
    } else {
      bool able_to_skip_inner_wb = (slice_info_ptr != nullptr && !slice_info_ptr->same_atomic_clean_nodes.empty() &&
          i < deleted_output_index.size() && deleted_output_index[i] == kOutputDeleted);
      if (able_to_skip_inner_wb) {
        FFTS_LOGD("output of node is atomic write, skip write back and invalid. %s, %zu, %s.",
                  node->GetName().c_str(), i, fe::StringUtils::IntegerVecToString(deleted_output_index).c_str());
        continue;
      }

      if (operation == CACHE_OPERATION::INNER_WRITE_BACK) {
        SetBitOne(i, inner_write_back_bm);
        FFTS_LOGD("Performing inner write-back-bm operation for output %zu of node %s with size %lu.", i, node->GetName().c_str(),
                  write_back_bm);
      } else {
        auto output_desc = node->GetOpDesc()->MutableOutputDesc(i);
        FFTS_CHECK_NOTNULL(output_desc);
        SetBitOne(i, invalidate_bm);
        FFTS_LOGD("invalidate back bm for output %zu of node %s, invalidate_bm is %lu.",
                  i, node->GetName().c_str(), invalidate_bm);
      }
    }
  }
  CheckInnerWriteBackCount(node, write_back_bm, inner_write_back_bm, invalidate_bm);
  return SUCCESS;
}

Status CacheManager::SetCacheOperation(ge::ComputeGraph &graph) {
  for (const auto &node : graph.GetAllNodes()) {
    FFTS_CHECK_NOTNULL(node);
    if (node->GetOpDesc()->GetOpEngineName() != fe::AI_CORE_NAME) {
      continue;
    }

    Status ret = SetPrefetchBitmap(node);
    if (ret != SUCCESS) {
      return ret;
    }

    ret = SetInvalidateAndWriteBack(node);
    if (ret != SUCCESS) {
      return ret;
    }
  }
  return SUCCESS;
}
}
