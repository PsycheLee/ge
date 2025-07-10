/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "dflow/compiler/partition/parallel_partition/tensor_parallel/graph_slice/node_slicer.h"
#include "common/checker.h"
#include "common/util/mem_utils.h"
#include "framework/common/debug/log.h"
#include "graph/debug/ge_attr_define.h"
#include "graph/utils/node_utils.h"
#include "graph/utils/op_desc_utils.h"
#include "graph/utils/graph_utils.h"
#include "graph/utils/tensor_utils.h"
#include "dflow/compiler/partition/parallel_partition/tensor_parallel/graph_slice/slice_applier.h"

namespace ge {
namespace tp {
NodeSlicer::NodeSlicer(NodePtr node, const NodeSliceStrategy &slice_info, LocalPartitionState *local_partition_state)
    : orig_node_(std::move(node)), node_slice_strategy_(slice_info), partition_state_(local_partition_state) {}

Status NodeSlicer::SliceNode() {
  orig_node_name_ = orig_node_->GetName();
  GELOGD("[%s] process started", orig_node_name_.c_str());
  GE_CHK_STATUS_RET(PrepareForSlicing(), "[%s] Failed to pre-slicing node", orig_node_name_.c_str());
  if (sliced_num_ > 1) {
    std::map<size_t, NodePtr> copied_nodes;
    for (size_t i = 0UL; i < sliced_num_; ++i) {
      NodePtr copied_node = nullptr;
      GE_CHK_STATUS_RET(CopyNode(orig_node_, i, copied_node), "[%s] Failed to copy the %zu copy",
                        orig_node_name_.c_str(), i);
      if (NodeUtils::IsConst(*copied_node)) {
        GE_CHK_STATUS_RET(UpdateOutputForConstOp(copied_node, i),
                          "[%s] Failed to update output for const", copied_node->GetNamePtr());
      } else {
        GE_CHK_STATUS_RET(UpdateOutputShapes(copied_node, i),
                          "[%s] Failed to update output shapes", copied_node->GetNamePtr());
      }
      copied_nodes.emplace(i, copied_node);
    }
    for (const auto &copied_node : copied_nodes) {
      const std::string &copied_node_name = copied_node.second->GetName();
      // update node input tensor desc
      GE_CHK_STATUS_RET(UpdateNodeInputs(copied_node.second, copied_node.first), "[%s] Failed to update node inputs",
                        copied_node_name.c_str());
      GE_CHK_STATUS_RET(LinkControlAnchors(copied_node.second), "[%s] Failed to add control edges",
                        copied_node_name.c_str());
      GE_CHK_STATUS_RET(SliceNodeOutputs(copied_node.second, copied_node.first), "[%s] Failed to slice node outputs",
                        copied_node_name.c_str());
    }
    return SUCCESS;
  }
  GE_CHK_STATUS_RET(SliceNodeOutputs(orig_node_), "[%s] Failed to slice node outputs", orig_node_name_.c_str());

  return SUCCESS;
}

Status NodeSlicer::PrepareForSlicing() {
  orig_graph_ = orig_node_->GetOwnerComputeGraph();
  GE_CHECK_NOTNULL(orig_graph_);
  partition_state_->local_graph_ = orig_graph_;
  sliced_num_ = node_slice_strategy_.size;

  GE_CHK_STATUS_RET(IndexSlicedInfos(), "[%s] Failed to index sliced infos", orig_node_name_.c_str());

  GE_CHK_STATUS_RET(
      ParseTensorSlicedShape(node_slice_strategy_.input_shape_sliced_info, tensor_slicing_by_input_, inputs_is_sliced_),
      "[%s] failed to parse input tensor shape sliced info", orig_node_name_.c_str());

  GE_CHK_STATUS_RET(ParseTensorSlicedShape(node_slice_strategy_.output_shape_sliced_info, tensor_slicing_by_output_,
                                           outputs_is_sliced_),
                    "[%s] failed to parse output tensor shape sliced info", orig_node_name_.c_str());

  GE_CHK_STATUS_RET(RecordNodeIoMapping(), "[%s] failed to record node input/output mapping", orig_node_name_.c_str());
  GELOGI(
      "graph:%s node:%s, sliced_num:%zu input_shape_sliced_info size:%zu output_shape_sliced_info size:%zu "
      "outputs_sliced_edge_info size:%zu dependencies size:%zu",
      orig_graph_->GetName().c_str(), orig_node_name_.c_str(), sliced_num_,
      node_slice_strategy_.input_shape_sliced_info.size(), node_slice_strategy_.output_shape_sliced_info.size(),
      node_slice_strategy_.outputs_sliced_edge_info.size(), node_slice_strategy_.dependencies.size());
  return SUCCESS;
}

Status NodeSlicer::CopyNode(const NodePtr &node, const uint32_t sliced_id, NodePtr &copy_node) {
  GE_CHECK_NOTNULL(node->GetOpDesc());
  const OpDescPtr op_desc = MakeShared<OpDesc>(*(node->GetOpDesc()));
  GE_CHECK_NOTNULL(op_desc);

  GE_CHK_GRAPH_STATUS_RET(GraphUtils::CopyTensorAttrs(op_desc, node), "Copy tensor attr from op:%s failed",
                          node->GetNamePtr());

  op_desc->SetName(node->GetName() + kGraphSlicingSuffix + std::to_string(sliced_id));
  copy_node = orig_graph_->InsertNode(node, op_desc);
  GE_CHECK_NOTNULL(copy_node);
  partition_state_->all_nodes_[copy_node->GetName()] = copy_node;
  GELOGD("Successfully copied node:%s, copy_node:%s", node->GetNamePtr(), copy_node->GetNamePtr());
  return SUCCESS;
}

Status NodeSlicer::UpdateNodeInputs(const NodePtr &sliced_node, const uint32_t sliced_id) {
  const auto &op_desc = sliced_node->GetOpDesc();
  GE_CHECK_NOTNULL(op_desc);
  for (uint32_t i = 0U; i < orig_node_->GetAllInDataAnchorsSize(); ++i) {
    const auto &in_data_anchor = orig_node_->GetInDataAnchor(static_cast<int32_t>(i));
    const auto &peer_out_anchor = in_data_anchor->GetPeerOutAnchor();
    if (peer_out_anchor == nullptr) {
      continue;
    }

    NodePtr src_node = nullptr;
    uint32_t output_index = 0U;
    GE_CHK_STATUS_RET(
        partition_state_->GetSourceNodeAndOutputIndex(orig_node_name_, op_desc->GetName(), i, src_node, output_index),
        "[%s] Failed to GetSourceNodeAndOutputIndex", op_desc->GetNamePtr());
    GE_CHK_GRAPH_STATUS_RET(GraphUtils::AddEdge(src_node->GetOutDataAnchor(static_cast<int32_t>(output_index)),
                                                sliced_node->GetInDataAnchor(static_cast<int32_t>(i))),
                            "Failed to add edge: [%s:%u]->[%s:%u]", src_node->GetNamePtr(), output_index,
                            sliced_node->GetNamePtr(), i);

    const auto &tensor_desc = op_desc->MutableInputDesc(i);
    GE_CHECK_NOTNULL(tensor_desc);
    if (inputs_is_sliced_[i]) {
      UpdateTensorDesc(*tensor_desc, tensor_slicing_by_input_[i][static_cast<size_t>(sliced_id)]);
      GELOGD("[%s:%u] update input shape by tensor deployment to [%s]", sliced_node->GetNamePtr(), i,
             tensor_desc->GetShape().ToString().c_str());
      const auto &src_tensor_desc = src_node->GetOpDesc()->GetOutputDesc(output_index);
      GE_CHK_BOOL_RET_STATUS(src_tensor_desc.GetShape() == tensor_desc->GetShape(), FAILED,
                             "shape inconsistency detected, src = [%s:%u], shape = [%s], dst = [%s:%u], shape = [%s]",
                             src_node->GetNamePtr(), output_index, src_tensor_desc.GetShape().ToString().c_str(),
                             sliced_node->GetNamePtr(), i, tensor_desc->GetShape().ToString().c_str());
    } else {
      GELOGD("[%s:%u] Input shape was not sharded, keeping shape = [%s]", sliced_node->GetNamePtr(), i,
             tensor_desc->GetShape().ToString().c_str());
    }
  }
  return SUCCESS;
}

Status NodeSlicer::LinkControlAnchors(const NodePtr &sliced_node) {
  for (const auto &src_control_node : orig_node_->GetInControlNodes()) {
    GE_CHECK_NOTNULL(src_control_node);
    const std::string &src_ctrl_name = src_control_node->GetName();
    if (partition_state_->IsOriginalNodeSliced(src_ctrl_name)) {
      GELOGD("Control input node:%s is sliced, will add control dependence later.", src_ctrl_name.c_str());
      continue;
    }

    GE_CHK_GRAPH_STATUS_RET(
        GraphUtils::AddEdge(src_control_node->GetOutControlAnchor(), sliced_node->GetInControlAnchor()),
        "Failed to add control edge, [%s]->[%s]", src_control_node->GetNamePtr(), sliced_node->GetNamePtr());
    GELOGD("Control edge added, [%s]->[%s]", src_control_node->GetNamePtr(), sliced_node->GetNamePtr());
  }
  for (const auto &dst_control_node : orig_node_->GetOutControlNodes()) {
    GE_CHECK_NOTNULL(dst_control_node);
    const std::string &dst_ctrl_name = dst_control_node->GetName();
    if (partition_state_->IsOriginalNodeSliced(dst_ctrl_name)) {
      GELOGD("Control input node:%s is sliced, will add control dependence later.", dst_ctrl_name.c_str());
      continue;
    }

    GE_CHK_GRAPH_STATUS_RET(
        GraphUtils::AddEdge(sliced_node->GetOutControlAnchor(), dst_control_node->GetInControlAnchor()),
        "Failed to add control edge, [%s]->[%s]", sliced_node->GetNamePtr(), dst_ctrl_name.c_str());
    GELOGD("Control edge added, [%s]->[%s]", sliced_node->GetNamePtr(), dst_ctrl_name.c_str());
  }

  return SUCCESS;
}

Status NodeSlicer::SliceNodeOutputs(const NodePtr &sliced_node, const int32_t sliced_id) {
  if (sliced_info_.empty()) {
    GELOGD("[%s] does not need sliced", sliced_node->GetNamePtr());
    return SUCCESS;
  }
  // -1 means node not sliced, but will insert node after it.
  const auto &output_to_sliced_infos =
      (sliced_id == -1) ? sliced_info_[0U] : sliced_info_[static_cast<size_t>(sliced_id)];

  SliceApplier applier(orig_node_, partition_state_);
  for (const auto &output_to_sliced_info : output_to_sliced_infos) {
    GE_CHK_STATUS_RET(
        applier.ApplySlicing(sliced_node, sliced_id, output_to_sliced_info.first, output_to_sliced_info.second),
        "[%s] Failed to apply slicing", sliced_node->GetNamePtr());
  }
  return SUCCESS;
}

Status NodeSlicer::RecordNodeIoMapping() {
  for (const auto &out_anchor : orig_node_->GetAllOutDataAnchors()) {
    GE_CHECK_NOTNULL(out_anchor);
    const auto src_output_index = static_cast<uint32_t>(out_anchor->GetIdx());
    for (const auto &peer_in_anchor : out_anchor->GetPeerInDataAnchors()) {
      if (peer_in_anchor == nullptr) {
        continue;
      }
      const auto &peer_node = peer_in_anchor->GetOwnerNode();
      GE_CHECK_NOTNULL(peer_node);
      NodeIo dst_node_io{peer_node->GetName(), static_cast<uint32_t>(peer_in_anchor->GetIdx())};
      NodeIo src_node_io{orig_node_->GetName(), src_output_index};
      GE_CHK_STATUS_RET(partition_state_->node_connections_.RecordNodeConnection(src_node_io, dst_node_io),
                        "Failed to record node input/output mapping");
      partition_state_->all_nodes_[peer_node->GetName()] = peer_node;
    }
  }

  for (const auto &in_anchor : orig_node_->GetAllInDataAnchors()) {
    GE_CHECK_NOTNULL(in_anchor);
    const auto dst_input_index = static_cast<uint32_t>(in_anchor->GetIdx());
    const auto &peer_out_anchor = in_anchor->GetPeerOutAnchor();
    if (peer_out_anchor == nullptr) {
      continue;
    }
    const auto &peer_node = peer_out_anchor->GetOwnerNode();
    GE_CHECK_NOTNULL(peer_node);
    NodeIo src_node_io{peer_node->GetName(), static_cast<uint32_t>(peer_out_anchor->GetIdx())};
    NodeIo dst_node_io{orig_node_->GetName(), dst_input_index};
    GE_CHK_STATUS_RET(partition_state_->node_connections_.RecordNodeConnection(src_node_io, dst_node_io),
                      "Failed to record node input/output mapping");
    partition_state_->all_nodes_[peer_node->GetName()] = peer_node;
  }

  partition_state_->all_nodes_[orig_node_->GetName()] = orig_node_;
  return SUCCESS;
}

Status NodeSlicer::IndexSlicedInfos() {
  if (node_slice_strategy_.outputs_sliced_edge_info.empty()) {
    return SUCCESS;
  }
  for (size_t i = 0UL; i < sliced_num_; ++i) {
    std::vector<std::pair<uint32_t, OutputSlicedRes>> each_copy_output_info;
    for (const auto &output_sliced_info : node_slice_strategy_.outputs_sliced_edge_info) {
      const auto &copies_connection_info = output_sliced_info.second.steps_sliced;
      GE_ASSERT_TRUE(sliced_num_ >= copies_connection_info.size(),
                     "Miss match, sliced num:%zu not equal steps_sliced size:%zu", sliced_num_,
                     copies_connection_info.size());
      each_copy_output_info.emplace_back(std::make_pair(output_sliced_info.first, copies_connection_info[i]));
    }
    sliced_info_.emplace_back(each_copy_output_info);
  }
  return SUCCESS;
}

Status NodeSlicer::ParseTensorSlicedShape(const std::map<uint32_t, TensorShapeSlicedInfo> &tensor_shape_sliced_infos,
                                          std::map<uint32_t, std::vector<std::vector<DimSlice>>> &tensor_shardings,
                                          std::map<uint32_t, bool> &tensors_is_sharded) {
  for (const auto &tensor_shape_sliced_info : tensor_shape_sliced_infos) {
    std::vector<std::vector<DimSlice>> tensor_slices;
    GE_CHK_STATUS_RET(
        TensorParallelUtils::AxisSlicesToTensorSlices(tensor_shape_sliced_info.second.axis_slices, tensor_slices),
        "[%s] Failed to invoke AxisSlicesToTensorSlices", orig_node_name_.c_str());
    GE_CHK_BOOL_RET_STATUS(tensor_slices.size() <= sliced_num_, PARAM_INVALID,
                           "[%s] number of tensor slices(%zu) mismatches that of node sliced num (%zu)",
                           orig_node_name_.c_str(), tensor_slices.size(), sliced_num_);
    tensor_shardings.emplace(tensor_shape_sliced_info.first, tensor_slices);
    tensors_is_sharded.emplace(tensor_shape_sliced_info.first, tensor_slices.size() > 1U);
    GELOGD("The %u tensor sliced shape size:%zu, node sliced size:%zu", tensor_shape_sliced_info.first,
           tensor_slices.size(), sliced_num_);
  }
  return SUCCESS;
}

Status NodeSlicer::UpdateOutputShapes(const NodePtr &sliced_node, const uint32_t sliced_id) {
  const auto &op_desc = sliced_node->GetOpDesc();
  for (size_t i = 0U; i < op_desc->GetOutputsSize(); ++i) {
    const auto &tensor_desc = op_desc->MutableOutputDesc(static_cast<uint32_t>(i));
    GE_CHECK_NOTNULL(tensor_desc);
    if (outputs_is_sliced_[i]) {
      UpdateTensorDesc(*tensor_desc, tensor_slicing_by_output_[i][sliced_id]);
      GELOGD("[%s:%zu] update output shape by tensor slice to [%s]", op_desc->GetNamePtr(), i,
             tensor_desc->GetShape().ToString().c_str());
    } else {
      GELOGD("[%s:%zu] Output shape was not sliced, keeping shape = %s", op_desc->GetNamePtr(), i,
             tensor_desc->GetShape().ToString().c_str());
    }
  }
  return SUCCESS;
}

Status NodeSlicer::UpdateOutputForConstOp(const NodePtr &sliced_node, const uint32_t sliced_id) {
  const auto &op_desc = sliced_node->GetOpDesc();
  GE_CHK_BOOL_RET_STATUS_NOLOG(!outputs_is_sliced_.empty(), PARAM_INVALID, "[%s] is const but output size is 0",
                               sliced_node->GetNamePtr());

  if (!outputs_is_sliced_[0U]) {
    GELOGD("[%s] Const not sliced", sliced_node->GetNamePtr());
    return SUCCESS;
  }

  const auto &current_sharding = tensor_slicing_by_output_[0U][sliced_id];
  ConstGeTensorPtr value_tensor;
  GE_CHK_BOOL_RET_STATUS(AttrUtils::GetTensor(orig_node_->GetOpDesc(), ATTR_NAME_WEIGHTS, value_tensor), FAILED,
                         "[%s] Failed to get value", orig_node_name_.c_str());

  GeTensorPtr sliced_tensor;
  GE_CHK_STATUS_RET(TensorParallelUtils::ComputeTensorSlice(value_tensor, current_sharding, sliced_tensor),
                    "[%s] Failed to compute const slice", sliced_node->GetNamePtr());
  GELOGD("[%s] Invoke host kernel compute slice successfully", sliced_node->GetNamePtr());
  GE_CHK_BOOL_RET_STATUS(AttrUtils::SetTensor(op_desc, ATTR_NAME_WEIGHTS, sliced_tensor), FAILED,
                         "[%s] Set value failed", sliced_node->GetNamePtr());
  GE_CHK_STATUS_RET_NOLOG(TensorParallelUtils::InferShape(sliced_node));
  return SUCCESS;
}

void NodeSlicer::UpdateTensorDesc(GeTensorDesc &tensor_desc, const std::vector<DimSlice> &sliced_shape) {
  const auto &tensor_shape = GeShape(TensorParallelUtils::GetTensorShardShape(sliced_shape));
  tensor_desc.SetShape(tensor_shape);
  tensor_desc.SetOriginShape(tensor_shape);
}
}  // namespace tp
}  // namespace ge
