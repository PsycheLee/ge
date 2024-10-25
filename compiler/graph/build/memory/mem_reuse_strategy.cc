/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "graph/build/memory/mem_reuse_strategy.h"
#include "graph/debug/ge_attr_define.h"
#include "common/checker.h"
#include "graph/utils/tensor_utils.h"
#include "graph/utils/graph_utils.h"
#include "graph/utils/type_utils.h"


namespace ge {
bool MemReuseUtils::IsFftsGraphNode(const ge::OpDesc *const desc) {
  return ((desc != nullptr) && (desc->HasAttr(ge::ATTR_NAME_FFTS_SUB_GRAPH)
      || desc->HasAttr(ge::ATTR_NAME_FFTS_PLUS_SUB_GRAPH)));
}

int32_t MemReuseUtils::GetThreadScopeId(const ge::OpDesc *const desc) {
  int32_t thread_scope_id = ge::kInvalidThreadScopeId;
  if ((desc != nullptr) && ge::AttrUtils::GetInt(desc, ge::ATTR_NAME_THREAD_SCOPE_ID, thread_scope_id)
      && !IsFftsGraphNode(desc)) {
    return thread_scope_id;
  }
  return ge::kInvalidThreadScopeId;
}

int64_t MemReuseUtils::GetStreamId(const ge::OpDesc *const desc) {
  if (desc != nullptr) {
    int64_t sub_stream_id = ge::kInvalidStreamId;
    if (ge::AttrUtils::GetInt(desc, ge::ATTR_NAME_SUB_STREAM_ID, sub_stream_id)) {
      return sub_stream_id;
    } else {
      if ((GetThreadScopeId(desc) != ge::kInvalidThreadScopeId) && (!IsFftsGraphNode(desc))) {
        return ge::kInvalidStreamId;
      }
    }
    return desc->GetStreamId();
  }
  return ge::kInvalidStreamId;
}

void MemReuseUtils::SetStreamId(ge::OpDesc *const desc, int64_t stream_id) {
  if (desc != nullptr) {
    (void) ge::AttrUtils::SetInt(desc, ge::ATTR_NAME_SUB_STREAM_ID, stream_id);
  }
}

bool MemReuseUtils::IsMergeNode(const NodePtr &node) {
  return IsMergeNode(node.get());
}

bool MemReuseUtils::IsMergeNode(const Node *node) {
  return (node->GetType() == STREAMMERGE) || (node->GetType() == MERGE);
}

bool MemReuseUtils::IsNoPaddingContinuousInput(const Node *node) {
  GE_ASSERT_NOTNULL(node);
  const auto op_desc = node->GetOpDescBarePtr();
  GE_ASSERT_NOTNULL(op_desc);
  bool is_nopading_input_continuous = false;
  (void)ge::AttrUtils::GetBool(op_desc, ATTR_NAME_NOPADDING_CONTINUOUS_INPUT, is_nopading_input_continuous);
  return is_nopading_input_continuous && (node->GetAllInDataAnchorsSize() > 1U);
}

Status MemReuseUtils::GetNoAlignSize(const ge::OpDesc &desc, uint32_t index, size_t &size) {
  // calculate tensor real size
  auto output_op_desc = desc.GetOutputDescPtr(index);
  GE_ASSERT_NOTNULL(output_op_desc, "output_op_desc is null. OpName: %s, OpType: %s, index: %d",
                    desc.GetNamePtr(), desc.GetTypePtr(), index);
  int64_t tensor_size = 0;
  const GeShape &shape = output_op_desc->GetShape();
  Format format = output_op_desc->GetFormat();
  DataType data_type = output_op_desc->GetDataType();
  bool is_no_tiling = false;
  (void)AttrUtils::GetBool(output_op_desc, ATTR_NAME_TENSOR_NO_TILING_MEM_TYPE, is_no_tiling);
  graphStatus graph_status;
  if (is_no_tiling) {
    graph_status = TensorUtils::CalcTensorMemSizeForNoTiling(*output_op_desc, format, data_type, tensor_size);
  } else {
    graph_status = TensorUtils::CalcTensorMemSize(shape, format, data_type, tensor_size);
  }
  GE_ASSERT_SUCCESS(graph_status, "[Calculate][TensorSize]shape:%s, format:%s, data_type:%s, op:%s, out_index:%u",
                    shape.ToString().c_str(),
                    TypeUtils::FormatToSerialString(format).c_str(),
                    TypeUtils::DataTypeToSerialString(data_type).c_str(),
                    desc.GetNamePtr(), index);
  size = static_cast<size_t>(tensor_size);
  return SUCCESS;
}

bool MemReuseUtils::IsAllOutRefAllInput(const NodePtr &node) {
  GE_ASSERT_NOTNULL(node);
  for (const auto &out_data_anchor : node->GetAllOutDataAnchors()) {
    int32_t reuse_input_index = 0;
    if ((!GraphUtils::IsRefFromInput(out_data_anchor, reuse_input_index)) ||
        (reuse_input_index != out_data_anchor->GetIdx())) {
      return false;
    }
  }
  return true;
}

bool MemReuseUtils::HasFftsSubGraph(const ge::ComputeGraphPtr &graph) {
  for (const auto &node : graph->GetAllNodes()) {
    if ((node->GetType() == ge::PARTITIONEDCALL) && (node->GetOpDesc() != nullptr)) {
      if (node->GetOpDesc()->HasAttr(ge::ATTR_NAME_FFTS_SUB_GRAPH)
          || node->GetOpDesc()->HasAttr(ge::ATTR_NAME_FFTS_PLUS_SUB_GRAPH)) {
        return true;
      }
    }
  }
  return false;
}

bool GetDiffStreamNodes(const Node *const node, const int64_t stream_id, std::vector<const Node *> &diff_stream_nodes,
                        bool &back_to_same_stream, int64_t &tail_node_id) {
  std::vector<const Node *> nodes_stack;
  back_to_same_stream = false;
  nodes_stack.emplace_back(node);
  while (!nodes_stack.empty()) {
    const auto t_node = nodes_stack.back();
    nodes_stack.pop_back();
    if ((t_node->GetOutDataNodesSize() == 1U) && ((t_node == node) || (t_node->GetInDataNodesSize() == 1U))) {
      const auto out_data_node = t_node->GetOutDataNodes().at(0);
      GE_ASSERT_NOTNULL(out_data_node);
      const auto out_node_desc = out_data_node->GetOpDescBarePtr();
      GE_ASSERT_NOTNULL(out_node_desc);
      const bool no_need_process = (stream_id == kInvalidStreamId) || MemReuseUtils::IsMergeNode(out_data_node)
          || (MemReuseUtils::GetThreadScopeId(out_node_desc) != ge::kInvalidThreadScopeId)
          || MemReuseUtils::IsFftsGraphNode(out_node_desc);
      if (no_need_process) {
        return false;
      }

      const int64_t out_stream_id = MemReuseUtils::GetStreamId(out_node_desc);
      if (out_stream_id == kInvalidStreamId) {
        return false;
      }
      if (out_stream_id != stream_id) {
        nodes_stack.emplace_back(out_data_node.get());
        diff_stream_nodes.emplace_back(out_data_node.get());
      } else {
        back_to_same_stream = true;
        tail_node_id = out_node_desc->GetId();
        break;
      }
    }
  }
  return true;
}

///        a stream:0
///              |
///        b stream:1
///              |
///        c stream:2
///              |
///        d stream:0
/// 其他stream上节点大于1个时，比如 b，c，此场景c有机会复用a的内存，设置a优先跨stream复用
bool MemReuseStrategy::GetDiffStreamPrior(const Node *const node) {
  std::vector<const Node *> diff_stream_nodes;
  bool back_to_same_stream = false;
  int64_t tail_node_id = 0;
  const bool success = GetDiffStreamNodes(node, MemReuseUtils::GetStreamId(node->GetOpDescBarePtr()), diff_stream_nodes,
                                    back_to_same_stream, tail_node_id);
  if (success && back_to_same_stream && (diff_stream_nodes.size() > 1U)) {
    // 跨流时，大于1个节点才有机会复用
    GELOGI("Node:%s is diff stream prior, diff stream nodes size:%zu", node->GetName().c_str(),
           diff_stream_nodes.size());
    return true;
  }
  return false;
}

/// 跨stream，topo id是连续的，实际还是串行，b，c可以当作stream 0进行复用
/// a (stream:0 id:1) -> b (stream:1 id:2) -> c (stream:2 id:3) -> d (stream:0 id:4)
void MemReuseStrategy::OptimizeDiffStream(const Node *const node) {
  std::vector<const Node *> diff_stream_nodes;
  bool back_to_same_stream = false;
  int64_t tail_node_id = 0;
  const auto node_desc = node->GetOpDescBarePtr();
  if (node_desc == nullptr) {
    return;
  }
  const int64_t stream_id = MemReuseUtils::GetStreamId(node_desc);
  const bool success = GetDiffStreamNodes(node, stream_id, diff_stream_nodes, back_to_same_stream, tail_node_id);
  if (success && back_to_same_stream && (!diff_stream_nodes.empty())) {
    if (static_cast<size_t>(tail_node_id - node_desc->GetId() - 1) == diff_stream_nodes.size()) {
      for (const auto diff_stream_node : diff_stream_nodes) {
        MemReuseUtils::SetStreamId(diff_stream_node->GetOpDescBarePtr(), stream_id);
        GELOGI("Set node:%s stream id to:%ld", diff_stream_node->GetName().c_str(), stream_id);
      }
    }
  }
}
}  // namespace ge
