/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
* This file is a part of the CANN Open Software.
* Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
* Please refer to the License for details. You may not use this file except in compliance with the License.
* THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
* INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
* See LICENSE in the root of the software repository for the full text of the License.
* ===================================================================================================================*/

#include "atomic_clean_checker.h"
#include "node_checker_utils.h"
#include "ge_common/ge_api_error_codes.h"
#include "common/ge_common/debug/ge_log.h"
#include "graph/utils/node_utils.h"
#include "graph/debug/ge_attr_define.h"
#include "common/checker.h"
#include "graph/build/memory/block_mem_assigner.h"
#include "graph/unfold/graph_unfolder.h"
#include "node_checker_register.h"
#include "graph/ge_context.h"
#include "graph/build/memory/graph_mem_assigner.h"

namespace ge {
namespace {
constexpr const char *kCleanSeparately = "1";
constexpr int64_t kAllInputAddrIsAtomic = -1;
constexpr size_t kMaxLogCharNum = 1200U;

bool NeedAtomicCleanConcentratively(const Node *const node) {
  const auto op_desc = node->GetOpDescBarePtr();
  GE_ASSERT_NOTNULL(op_desc);

  // 在集中清零的策略下，有些场景的算子也会使用单独清零
  bool is_clean_separately = false;
  (void) ge::AttrUtils::GetBool(op_desc, "need_gentask_atomic", is_clean_separately);
  if (is_clean_separately) {
    return false;
  }

  const auto has_atomic_input = op_desc->HasAttr(ATOMIC_ATTR_INPUT_INDEX);
  const auto has_atomic_output = op_desc->HasAttr(ATOMIC_ATTR_OUTPUT_INDEX);
  const auto atomic_workspace_index_size = op_desc->TryGetExtAttr(EXT_ATTR_ATOMIC_WORKSPACE_INFO,
                                                                  std::map<std::string, std::map<int64_t, int64_t>>{});
  bool is_atomic_node = false;
  // If GetBool fail, is_atomic_node is false.
  (void) ge::AttrUtils::GetBool(op_desc, ATOMIC_ATTR_IS_ATOMIC_NODE, is_atomic_node);
  if (is_atomic_node && (has_atomic_input || has_atomic_output || (!atomic_workspace_index_size.empty()))) {
    return true;
  }

  return false;
}

std::string GetAtomicCleanAttr(const Node *const node) {
  std::stringstream ss;
  std::vector<int64_t> atomic_input_index;
  (void) ge::AttrUtils::GetListInt(node->GetOpDesc(), ATOMIC_ATTR_INPUT_INDEX, atomic_input_index);
  ss << "atomic_input_index[";
  for (size_t i = 0U; i < atomic_input_index.size(); ++i) {
    ss << atomic_input_index.at(i);
    if (i + 1U != atomic_input_index.size()) {
      ss << ", ";
    }
  }
  ss << "], atomic_output_index[";
  std::vector<int64_t> atomic_output_index;
  (void) ge::AttrUtils::GetListInt(node->GetOpDesc(), ATOMIC_ATTR_OUTPUT_INDEX, atomic_output_index);
  for (size_t i = 0U; i < atomic_output_index.size(); ++i) {
    ss << atomic_output_index.at(i);
    if (i + 1U != atomic_output_index.size()) {
      ss << ", ";
    }
  }
  ss <<  "], sub_node_workspace_info[";
  const auto atomic_workspace_info = node->GetOpDescBarePtr()->TryGetExtAttr(
      EXT_ATTR_ATOMIC_WORKSPACE_INFO, std::map<std::string, std::map<int64_t, int64_t>>{});
  for (const auto &info : atomic_workspace_info) {
    for (const auto &index_size_pair : info.second) {
      ss << "[index: " <<index_size_pair.first << ", size: " << index_size_pair.second << "]";
    }
  }
  ss << "]";
  return ss.str();
}

Status GetWorkspaceCleanAddrs(const Node *const node, std::vector<CleanAddrSizeType> &clean_addrs) {
  const auto op_desc = node->GetOpDescBarePtr();
  // 融合算子的workspace清零，没有将地址写到MemSet中
  bool is_fusion_node = false;
  (void) ge::AttrUtils::GetBool(op_desc, ATOMIC_ATTR_IS_FUSION_NODE, is_fusion_node);
  const auto workspace_offsets = op_desc->GetWorkspace();
  if (workspace_offsets.empty() || is_fusion_node) {
    return SUCCESS;
  }

  const auto workspace_size = node->GetOpDescBarePtr()->GetWorkspaceBytes();
  GE_ASSERT_TRUE(workspace_offsets.size() == workspace_size.size(),
                 "node %s workspace_offsets.size[%zu] != workspace_size.size[%zu]",
                 workspace_offsets.size(), workspace_size.size());

  std::vector<int64_t> tvm_workspace_types;
  const bool has_tvm_workspace_mem_type_attr =
      ge::AttrUtils::GetListInt(op_desc, TVM_ATTR_NAME_WORKSPACE_TYPE, tvm_workspace_types);

  std::vector<int64_t> workspace_type_list;
  const bool has_workspace_type_list_attr =
      ge::AttrUtils::GetListInt(op_desc, ATTR_NAME_WORKSPACE_TYPE_LIST, workspace_type_list);

  const auto atomic_workspace_index_size = op_desc->TryGetExtAttr(EXT_ATTR_ATOMIC_WORKSPACE_INFO,
                                                                  std::map<std::string, std::map<int64_t, int64_t>>{});
  for (const auto &workspace_info : atomic_workspace_index_size) {
    for (const auto &index_size_pair : workspace_info.second) {
      const auto index = static_cast<size_t>(index_size_pair.first);
      GE_ASSERT_TRUE(index < workspace_offsets.size());
      if (has_tvm_workspace_mem_type_attr && (index < tvm_workspace_types.size())) {
        // 这两种类型不分配内存
        if ((tvm_workspace_types.at(index) == RT_MEM_TYPE_L1) || (tvm_workspace_types.at(index) == kRtMemoryUB)) {
          continue;
        }
      }
      // ascend c算子的workspace 默认-1，要跳过
      if (workspace_size.at(index) < 0) {
        continue;
      }
      uint32_t memory_type = RT_MEMORY_HBM;
      if (has_workspace_type_list_attr && (index < workspace_type_list.size())) {
        memory_type = workspace_type_list.at(index) == RT_MEMORY_P2P_DDR ? RT_MEMORY_P2P_DDR : RT_MEMORY_HBM;
      }
      clean_addrs.emplace_back(CleanAddrSizeType{kWorkspace, static_cast<int64_t>(index), workspace_size.at(index),
                                                 workspace_offsets.at(index), memory_type});
    }
  }
  return SUCCESS;
}

bool Contain(const CleanAddrSizeType &lh, const CleanAddrSizeType &rh) {
  return (lh.type == rh.type) && (lh.offset <= rh.offset) && (lh.offset + lh.size >= rh.offset + rh.size);
}
}

Status AtomicCleanChecker::Check(const ge::ComputeGraphPtr &graph) {
  // 只检查集中清零
  std::string atomic_clean_policy;
  const bool need_clean_separately = (GetContext().GetOption(ge::ATOMIC_CLEAN_POLICY, atomic_clean_policy) == SUCCESS)
      && (atomic_clean_policy == kCleanSeparately);
  if (need_clean_separately) {
    GELOGI("atomic clean separately, no need to check, graph: %s", graph->GetName().c_str());
    return SUCCESS;
  }
  for (const auto node : graph->GetAllNodesPtr()) {
    if (NodeUtils::IsLikeAtomicClean(node->shared_from_this())) {
      GE_ASSERT_SUCCESS(GetMemSetAddrs(node), "node: %s get memset addrs failed", node->GetNamePtr());
      continue;
    }
    if (!NeedAtomicCleanConcentratively(node)) {
      continue;
    }
    // 查出要清理的地址段
    std::vector<CleanAddrSizeType> clean_addrs;
    GE_ASSERT_SUCCESS(GetCleanAddrs(node, clean_addrs),
                      "node %s need atomic clean, but get clean address info failed, atomic attr: %s",
                      node->GetNamePtr(), GetAtomicCleanAttr(node).c_str());

    // 检查要清理的输入输出workspace地址是不是都在MemSet的workspace地址范围内
    for (const auto &clean_addr : clean_addrs) {
      if (!FindInMemSetOffsets(clean_addr)) {
        PrintMemSet();
        REPORT_INNER_ERROR("E19999", "graph %s node %s check atomic clean address failed, need to clean %s",
                           graph->GetName().c_str(), node->GetNamePtr(), clean_addr.ToString().c_str());
        GELOGE(FAILED, "graph %s node %s check atomic clean address failed, need to clean %s",
               graph->GetName().c_str(), node->GetNamePtr(), clean_addr.ToString().c_str());
        const auto attrs = GetAtomicCleanAttr(node);
        GELOGE(FAILED, "node: %s attrs: %s", node->GetNamePtr(), attrs.c_str());
        return FAILED;
      }
    }
  }
  GELOGI("atomic clean check success, graph: %s", graph->GetName().c_str());
  return SUCCESS;
}

Status AtomicCleanChecker::GetMemSetAddrs(const Node *const node) {
  const auto op_desc = node->GetOpDescBarePtr();
  const std::vector<int64_t> mem_start_vector = op_desc->GetWorkspace();
  const std::vector<int64_t> mem_size_vector = op_desc->GetWorkspaceBytes();
  GE_ASSERT_TRUE(mem_start_vector.size() == mem_size_vector.size(),
                 "memset %s mem_start_vector.size[%zu] is not equal to mem_size_vector.size[%zu]", node->GetNamePtr(),
                 mem_start_vector.size(), mem_size_vector.size());

  std::vector<int64_t> mem_type_list;
  (void) ge::AttrUtils::GetListInt(op_desc, ATTR_NAME_WORKSPACE_TYPE_LIST, mem_type_list);
  if (!mem_type_list.empty()) {
    GE_ASSERT_TRUE(mem_start_vector.size() == mem_type_list.size(),
                   "memset %s mem_start_vector.size[%zu] is not equal to mem_type_list.size[%zu]", node->GetNamePtr(),
                   mem_start_vector.size(), mem_type_list.size());
  }
  auto &iter = memset_to_offset_to_clean_addr_info_[node];
  for (size_t i = 0U; i < mem_start_vector.size(); ++i) {
    const uint32_t memory_type = mem_type_list.empty() ? RT_MEMORY_HBM : mem_type_list.at(i);
    const auto &offset_iter = iter.find(mem_start_vector.at(i));
    if (offset_iter == iter.end()) {
      // 此处iow_type index无用
      iter[mem_start_vector.at(i)] = CleanAddrSizeType{kWorkspace, 0, mem_size_vector.at(i),
                                                       mem_start_vector.at(i), memory_type};
    } else {
      offset_iter->second.size = std::max(offset_iter->second.size, mem_size_vector.at(i));
    }
  }
  return SUCCESS;
}

Status AtomicCleanChecker::GetCleanAddrs(const Node *const node, std::vector<CleanAddrSizeType> &clean_addrs) const {
  GE_ASSERT_SUCCESS(GetInputCleanAddrs(node, clean_addrs), "node: %s get input clean addrs failed", node->GetNamePtr());
  GE_ASSERT_SUCCESS(GetOutputCleanAddrs(node, clean_addrs), "node: %s get out clean addrs failed", node->GetNamePtr());
  GE_ASSERT_SUCCESS(GetWorkspaceCleanAddrs(node, clean_addrs), "node: %s get workspace clean addrs failed.",
                    node->GetNamePtr());
  return SUCCESS;
}

Status AtomicCleanChecker::GetInputCleanAddrs(const Node *const node,
                                              std::vector<CleanAddrSizeType> &clean_addrs) const {
  const auto op_desc = node->GetOpDescBarePtr();
  const auto input_offsets = op_desc->GetInputOffset();

  std::vector<int64_t> atomic_input_index;
  (void) ge::AttrUtils::GetListInt(node->GetOpDesc(), ATOMIC_ATTR_INPUT_INDEX, atomic_input_index);
  GE_ASSERT_TRUE(input_offsets.size() >= atomic_input_index.size(),
                 "node %s input_offsets.size[%zu] < atomic_input_index.size[%zu]", node->GetNamePtr(),
                 input_offsets.size(), atomic_input_index.size());
  if ((atomic_input_index.size() == 1U) && (atomic_input_index.at(0) == kAllInputAddrIsAtomic)) {
    atomic_input_index.clear();
    for (int64_t i = 0; static_cast<size_t>(i) < input_offsets.size(); ++i) {
      atomic_input_index.emplace_back(i);
    }
  }
  for (const auto index : atomic_input_index) {
    GE_ASSERT_TRUE(static_cast<size_t>(index) < input_offsets.size(),
                   "node %s atomic_input_index[%lld] >= input_offsets.size[%zu]",
                   node->GetNamePtr(), index, input_offsets.size());
    int64_t mem_size = 0;
    GE_ASSERT_SUCCESS(NodeCheckerUtils::GetInputSize(node, index, mem_size));
    uint32_t mem_type = RT_MEMORY_HBM;
    GE_ASSERT_SUCCESS(GetMemType(node, kIn, index, mem_type),
                      "node %s get output memory type failed, index: %lld", node->GetNamePtr(), index);
    clean_addrs.emplace_back(CleanAddrSizeType{kInput, index, mem_size, input_offsets.at(index), mem_type});
  }
  return SUCCESS;
}

Status AtomicCleanChecker::GetOutputCleanAddrs(const Node *const node,
                                               std::vector<CleanAddrSizeType> &clean_addrs) const {
  const auto op_desc = node->GetOpDescBarePtr();
  const auto output_offsets = op_desc->GetOutputOffset();

  std::vector<int64_t> atomic_output_index;
  (void) ge::AttrUtils::GetListInt(node->GetOpDesc(), ATOMIC_ATTR_OUTPUT_INDEX, atomic_output_index);
  GE_ASSERT_TRUE(output_offsets.size() >= atomic_output_index.size(),
                 "node %s output_offsets.size[%zu] < atomic_output_index.size[%zu]", node->GetNamePtr(),
                 output_offsets.size(), atomic_output_index.size());
  for (const auto index : atomic_output_index) {
    GE_ASSERT_TRUE(static_cast<size_t>(index) < output_offsets.size(),
                   "node %s atomic_output_index[%lld] >= output_offsets.size[%zu]",
                   node->GetNamePtr(), index, output_offsets.size());
    int64_t mem_size = 0;
    GE_ASSERT_SUCCESS(NodeCheckerUtils::GetOutputSize(node, index, mem_size));
    uint32_t mem_type = RT_MEMORY_HBM;
    GE_ASSERT_SUCCESS(GetMemType(node, kOut, index, mem_type),
                      "node %s get input memory type failed, index: %lld", node->GetNamePtr(), index);
    clean_addrs.emplace_back(CleanAddrSizeType{kOutput, index, mem_size, output_offsets.at(index), mem_type});
  }
  return SUCCESS;
}

Status AtomicCleanChecker::GetMemType(const Node *const node, const IOType &io_type, const uint32_t index,
                                      uint32_t &mem_type) const {
  GE_ASSERT_NOTNULL(node);
  NodeIndexIO node_index_io{node, index, io_type};
  const auto &anchor_str = node_index_io.ToString();
  const auto &anchor_to_symbol = graph_memory_assigner_->GetMemAssignerPtr()->anchor_to_symbol_;
  const auto &symbol_to_anchor = graph_memory_assigner_->GetMemAssignerPtr()->symbol_to_anchors_;
  const auto symbol_anchor_iter = anchor_to_symbol.find(anchor_str);
  GE_ASSERT_TRUE(symbol_anchor_iter != anchor_to_symbol.end(), "can not find symbol by anchor %s",
                 anchor_str.c_str());

  const auto &anchor_iter = symbol_to_anchor.find(symbol_anchor_iter->second);
  GE_ASSERT_TRUE(anchor_iter != symbol_to_anchor.end(), "can not find anchor by symbol %s",
                 symbol_anchor_iter->second.c_str());

  int64_t type = RT_MEMORY_HBM;
  graph_memory_assigner_->GetMemAssignerPtr()->GetSymbolMemType(anchor_iter->second, type);
  mem_type = static_cast<uint32_t>(type);
  return SUCCESS;
}

bool AtomicCleanChecker::FindInMemSetOffsets(const CleanAddrSizeType &addr_size_type) const {
  for (const auto &iter : memset_to_offset_to_clean_addr_info_) {
    // 找到第一个大于等于addr_size_type.offset的
    auto offset_iter = iter.second.lower_bound(addr_size_type.offset);
    if ((offset_iter != iter.second.end()) && (Contain(offset_iter->second, addr_size_type))) {
      return true;
    }
    // memset中存在范围重叠的情况 [offset: 1798833152, size: 24079872] [offset: 1811417600, size: 3104]
    while (offset_iter != iter.second.begin()) {
      --offset_iter;
      if (Contain(offset_iter->second, addr_size_type)) {
        return true;
      }
    }
  }
  return false;
}

void AtomicCleanChecker::PrintMemSet() const {
  for (const auto &iter : memset_to_offset_to_clean_addr_info_) {
    std::stringstream ss;
    ss << "[" << iter.first->GetType() << "]" << iter.first->GetNamePtr();
    for (const auto &offset_size_type : iter.second) {
      ss << " [offset: " << offset_size_type.second.offset << ", size: " << offset_size_type.second.size
         << ", type: " << offset_size_type.second.type << "]";
      if (ss.str().length() > kMaxLogCharNum) {
        GELOGE(FAILED, "%s", ss.str().c_str());
        ss.str("");
        ss.clear();
      }
    }
    GELOGE(FAILED, "%s", ss.str().c_str());
  }
}
}  // namespace ge