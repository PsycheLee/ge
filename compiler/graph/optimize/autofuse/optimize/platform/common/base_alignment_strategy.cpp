/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "base_alignment_strategy.h"

namespace optimize {
ge::Status BaseAlignmentStrategy::DefaultAlignmentInferFunc(const ge::AscNodePtr &node) {
  const auto default_align_type = GetDefaultAlignmentType();
  auto input_alignment = AlignmentType::kInvalid;
  for (const auto &input : node->inputs()) {
    auto alignment_iter = tensor_to_align_type_.find(&input->attr);
    if (alignment_iter == tensor_to_align_type_.end()) {
      continue;
    }
    const auto curr_input_alignment = alignment_iter->second.align_type;
    if (input_alignment == AlignmentType::kInvalid) {
      input_alignment = curr_input_alignment;
    } else if (input_alignment != curr_input_alignment) {
      GELOGW("Found different input alignment types(%u and %u) for %s(%s), use default(%u)",
             static_cast<uint32_t>(input_alignment), static_cast<uint32_t>(curr_input_alignment), node->GetTypePtr(),
             node->GetNamePtr(), static_cast<uint32_t>(default_align_type));
      input_alignment = default_align_type;
      break;
    }
  }

  for (const auto &output : node->outputs()) {
    tensor_to_align_type_[&output->attr] = {input_alignment};
  }
  GELOGD("All output of %s(%s) use alignment: %u", node->GetTypePtr(), node->GetNamePtr(),
         static_cast<uint32_t>(input_alignment));
  return ge::SUCCESS;
}

ge::Status BaseAlignmentStrategy::BroadcastAlignmentInferFunc(const ge::AscNodePtr &node) {
  return DefaultAlignmentInferFunc(node);
}

ge::Status BaseAlignmentStrategy::ConcatAlignmentInferFunc(const ge::AscNodePtr &node) {
  return DefaultAlignmentInferFunc(node);
}

ge::Status BaseAlignmentStrategy::EleWiseAlignmentInferFunc(const ge::AscNodePtr &node) {
  return DefaultAlignmentInferFunc(node);
}

ge::Status BaseAlignmentStrategy::LoadAlignmentInferFunc(const ge::AscNodePtr &node) {
  return DefaultAlignmentInferFunc(node);
}

ge::Status BaseAlignmentStrategy::StoreAlignmentInferFunc(const ge::AscNodePtr &node) {
  return DefaultAlignmentInferFunc(node);
}

void BaseAlignmentStrategy::InitAlignmentInferFunc() {
  compute_type_to_infer_func_[ge::ComputeType::kComputeElewise] = [this](const std::shared_ptr<ge::AscNode> &node) {
    return this->EleWiseAlignmentInferFunc(node);
  };
  compute_type_to_infer_func_[ge::ComputeType::kComputeBroadcast] = [this](const std::shared_ptr<ge::AscNode> &node) {
    return this->BroadcastAlignmentInferFunc(node);
  };
  compute_type_to_infer_func_[ge::ComputeType::kComputeConcat] = [this](const std::shared_ptr<ge::AscNode> &node) {
    return this->ConcatAlignmentInferFunc(node);
  };
  compute_type_to_infer_func_[ge::ComputeType::kComputeLoad] = [this](const std::shared_ptr<ge::AscNode> &node) {
    return this->LoadAlignmentInferFunc(node);
  };
  compute_type_to_infer_func_[ge::ComputeType::kComputeStore] = [this](const std::shared_ptr<ge::AscNode> &node) {
    return this->StoreAlignmentInferFunc(node);
  };
  compute_type_to_infer_func_[ge::ComputeType::kComputeReduce] = [this](const std::shared_ptr<ge::AscNode> &node) {
    return this->ReduceAlignmentInferFunc(node);
  };
}

ge::Status BaseAlignmentStrategy::ReduceAlignmentInferFunc(const ge::AscNodePtr &node) {
  for (const auto &output : node->outputs()) {
    auto &output_attr = output->attr;
    GE_ASSERT_TRUE(!output_attr.vectorized_axis.empty());
    const auto axis = output_attr.vectorized_axis.back();
    auto axis_tensor_iter = std::find(output_attr.axis.begin(), output_attr.axis.end(), axis);
    GE_ASSERT_TRUE(axis_tensor_iter != output_attr.axis.end(),
                   "Can not find vectorized axis [%ld] in [%s]'s output tensor.", axis, node->GetNamePtr());
    const int64_t axis_index = std::distance(output_attr.axis.begin(), axis_tensor_iter);
    const auto &stride = output_attr.strides[axis_index];
    if (stride == ge::sym::kSymbolZero) {
      tensor_to_align_type_[&output->attr] = {AlignmentType::kNotAligned};
    } else {
      tensor_to_align_type_[&output->attr] = {AlignmentType::kAligned};
    }
  }
  GE_ASSERT_SUCCESS(BackPropagateAlignment(node));
  return ge::SUCCESS;
}

ge::Status BaseAlignmentStrategy::AlignVectorizedStrides(ascir::ImplGraph &impl_graph) {
  if (compute_type_to_infer_func_.empty()) {
    InitAlignmentInferFunc();
  }
  // Add RemovePad
  for (const auto &node : impl_graph.GetAllNodes()) {
    GE_ASSERT_NOTNULL(node);
    GE_ASSERT_SUCCESS(InferAlignmentForOneNode(node));
  }
  // Add pad nodes for alignment conflict
  for (const auto &node : impl_graph.GetAllNodes()) {
    GE_ASSERT_NOTNULL(node);
    if (ScheduleUtils::IsBuffer(node)) {
      continue;
    }
    GE_ASSERT_SUCCESS(SetVectorizedStridesForOneNode(node));
  }
  return ge::SUCCESS;
}

ge::Status BaseAlignmentStrategy::InferAlignmentForOneNode(const ge::AscNodePtr &node) {
  if (ScheduleUtils::IsBuffer(node)) {
    return ge::SUCCESS;
  }
  GE_ASSERT_TRUE(!node->inputs().empty(), "The inputs of %s(%s) is empty.", node->GetTypePtr(), node->GetNamePtr());
  GE_ASSERT_TRUE(!node->outputs().empty(), "The output of %s(%s) is empty.", node->GetTypePtr(), node->GetNamePtr());
  ge::ComputeType compute_type = node->attr.api.compute_type;
  auto it = compute_type_to_infer_func_.find(compute_type);
  if (it != compute_type_to_infer_func_.end()) {
    GE_ASSERT_SUCCESS(it->second(node), "Failed to infer alignment for node: [%s], type: %d", node->GetNamePtr(),
                      static_cast<int32_t>(compute_type));
  } else {
    // 默认情况使用尾轴对齐
    GE_ASSERT_SUCCESS(DefaultAlignmentInferFunc(node),
                      "Failed to infer alignment for node: [%s] by default align func, type: %d", node->GetNamePtr(),
                      static_cast<int32_t>(compute_type));
  }

  return ge::SUCCESS;
}

void BaseAlignmentStrategy::SetAlignInfoForNodeInputs(AlignmentType aligned_type, ge::AscNode *node,
                                                      std::set<ge::Node *> &visited_nodes,
                                                      std::queue<ge::Node *> &node_queue) {
  for (const auto &input : node->inputs()) {
    auto asc_node = std::dynamic_pointer_cast<ge::AscNode>(input->anchor.GetOwnerNode());
    if ((asc_node == nullptr) || ScheduleUtils::IsBuffer(asc_node)) {
      continue;
    }

    auto &align_info = tensor_to_align_type_[&input->attr];
    if (align_info.align_type == aligned_type) {
      continue;
    }

    if (align_info.align_type == AlignmentType::kFixedNotAligned) {
      align_info.conflict_with_output = true;
    } else if (visited_nodes.insert(asc_node.get()).second) {
      node_queue.push(asc_node.get());
    }
  }
}

bool BaseAlignmentStrategy::SetAlignInfoForNodeOutputs(AlignmentType aligned_type, ge::AscNode *node,
                                                       std::set<ge::Node *> &visited_nodes,
                                                       std::queue<ge::Node *> &node_queue) {
  bool alignment_changed = false;
  for (const auto &output : node->outputs()) {
    auto &align_info = tensor_to_align_type_[&output->attr];
    if (align_info.align_type == aligned_type) {
      continue;
    }

    if (align_info.align_type == AlignmentType::kFixedNotAligned) {
      align_info.conflict_with_output = true;
      continue;
    }

    GELOGD("Node [%s]'s align type need to be changed.", node->GetNamePtr());
    align_info.align_type = aligned_type;
    alignment_changed = true;

    // 处理输出连接的节点
    for (const auto &peer_in : output->anchor.GetPeerInDataAnchorsPtr()) {
      if (peer_in == nullptr) {
        continue;
      }
      auto asc_node = std::dynamic_pointer_cast<ge::AscNode>(peer_in->GetOwnerNode());
      GE_ASSERT_NOTNULL(asc_node);
      if (!ScheduleUtils::IsBuffer(asc_node) && visited_nodes.insert(asc_node.get()).second) {
        node_queue.push(asc_node.get());
      }
    }
  }

  return alignment_changed;
}

ge::Status BaseAlignmentStrategy::BackPropagateAlignment(const ge::AscNodePtr &node, AlignmentType aligned_type) {
  std::set<ge::Node *> visited_nodes;
  std::queue<ge::Node *> node_queue;
  visited_nodes.emplace(node.get());
  SetAlignInfoForNodeInputs(aligned_type, node.get(), visited_nodes, node_queue);
  while (!node_queue.empty()) {
    const auto curr_node = dynamic_cast<ge::AscNode *>(node_queue.front());
    node_queue.pop();
    GE_ASSERT_NOTNULL(curr_node);

    bool alignment_changed = SetAlignInfoForNodeOutputs(aligned_type, curr_node, visited_nodes, node_queue);
    if (alignment_changed) {
      SetAlignInfoForNodeInputs(aligned_type, curr_node, visited_nodes, node_queue);
    }
  }
  return ge::SUCCESS;
}

ge::Status BaseAlignmentStrategy::BackPropagateFixUnAlignType(const ge::AscNodePtr &node) {
  std::queue<ge::Node *> node_queue;
  node_queue.emplace(node.get());
  while (!node_queue.empty()) {
    const auto curr_node = dynamic_cast<ge::AscNode *>(node_queue.front());
    node_queue.pop();
    GE_ASSERT_NOTNULL(curr_node);

    for (const auto &input : node->inputs()) {
      auto asc_node = std::dynamic_pointer_cast<ge::AscNode>(input->anchor.GetOwnerNode());
      if ((asc_node == nullptr) || ScheduleUtils::IsBuffer(asc_node)) {
        continue;
      }

      auto &align_info = tensor_to_align_type_[&input->attr];
      if (align_info.align_type == AlignmentType::kFixedNotAligned) {
        continue;
      }
      GE_ASSERT_TRUE(align_info.align_type == AlignmentType::kNotAligned);
      align_info.align_type = AlignmentType::kFixedNotAligned;
      node_queue.push(asc_node.get());
    }
  }

  return ge::SUCCESS;
}

ge::Status BaseAlignmentStrategy::SetVectorizedStridesForOneNode(const ge::AscNodePtr &node) {
  if (ScheduleUtils::IsStore(node)) {
    node->outputs[0].attr.vectorized_strides = node->inputs[0].attr.vectorized_strides;
    return ge::SUCCESS;
  }
  for (const auto &output : node->outputs()) {
    const auto &output_attr = output->attr;
    const auto &output_vec_axis = output_attr.vectorized_axis;
    auto type_iter = tensor_to_align_type_.find(&output_attr);
    GE_ASSERT_TRUE(type_iter != tensor_to_align_type_.end(), "Node [%s] has not visited tensor.", node->GetNamePtr());
    GE_ASSERT_TRUE(!output_vec_axis.empty(), "Node [%s] output tensor has empty vectorized_axis.", node->GetNamePtr());
    GE_ASSERT_TRUE(output_attr.axis.size() == output_attr.repeats.size(),
                   "Node [%s] output tensor axis and repeats size mismatch.", node->GetNamePtr());
    GE_ASSERT_TRUE(output_attr.axis.size() == output_attr.strides.size(),
                   "Node [%s] output tensor axis and strides size mismatch.", node->GetNamePtr());

    ascir::SizeExpr size_product = ge::sym::kSymbolOne;
    std::vector<ascir::SizeExpr> vectorized_strides;
    const auto dtype_size = ge::GetSizeByDataType(output_attr.dtype);
    GE_ASSERT_TRUE(dtype_size > 0, "Node [%s] output tensor dtype is invalid.", node->GetNamePtr());
    for (auto axis_it = output_vec_axis.rbegin(); axis_it != output_vec_axis.rend(); ++axis_it) {
      const auto axis = *axis_it;
      auto axis_tensor_iter = std::find(output_attr.axis.begin(), output_attr.axis.end(), axis);
      GE_ASSERT_TRUE(axis_tensor_iter != output_attr.axis.end(),
                     "Can not find vectorized axis [%ld] in [%s]'s output tensor.", axis, node->GetNamePtr());

      const int64_t axis_index = std::distance(output_attr.axis.begin(), axis_tensor_iter);
      const auto &stride = output_attr.strides[axis_index];
      const auto &repeat = output_attr.repeats[axis_index];

      ascir::SizeExpr current_stride;
      if ((axis_it == output_vec_axis.rbegin()) && (type_iter->second.align_type == AlignmentType::kDiscontinuous)) {
        auto aligned_stride = ge::sym::Align(ge::sym::kSymbolOne, kAlignWidth / dtype_size);
        // 尾轴且非连续, 尾轴stride对齐到32B
        if (stride == ge::sym::kSymbolZero) {
          current_stride = ge::sym::kSymbolZero;
        } else {
          current_stride = aligned_stride;
        }
        size_product = aligned_stride * repeat;
      } else {
        if (stride == ge::sym::kSymbolZero) {
          current_stride = ge::sym::kSymbolZero;
        } else {
          current_stride = size_product;
        }

        if ((axis_it == output_vec_axis.rbegin()) && (type_iter->second.align_type == AlignmentType::kAligned)) {
          // 尾轴且需要对齐：对齐repeat后更新size_product
          size_product = size_product * ge::sym::Align(repeat, kAlignWidth / dtype_size);
        } else if (stride != ge::sym::kSymbolZero) {
          // 非尾轴或不需要对齐
          size_product = size_product * repeat;
        }
      }
      vectorized_strides.push_back(current_stride);
    }

    std::reverse(vectorized_strides.begin(), vectorized_strides.end());
    output->attr.vectorized_strides = vectorized_strides;
  }

  return ge::SUCCESS;
}

}  // namespace optimize