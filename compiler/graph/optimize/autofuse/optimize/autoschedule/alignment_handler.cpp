/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "alignment_handler.h"
#include <queue>
#include "schedule_utils.h"
#include "ascir_utils.h"

namespace {
constexpr uint32_t kAlignWidth = 32U;
}  // namespace
namespace optimize::autoschedule {
void AlignmentHandler::InitAlignmentInferFunc() {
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
}

// 默认输入/输出按照最小支持的对齐方式对齐, 如果输入中存在不同对齐方式,需要提升
ge::Status AlignmentHandler::DefaultAlignmentInferFunc(const ge::AscNodePtr &node, AlignmentType min_supported_type) {
  AlignmentType output_alignment_type = min_supported_type;
  bool has_mismatched_inputs = false;
  AlignmentType first_valid_alignment = min_supported_type;
  bool found_valid_input = false;
  for (const auto &input : node->inputs()) {
    auto alignment_iter = tensor_to_align_type_.find(&input->attr);
    if (alignment_iter == tensor_to_align_type_.end()) {
      continue;
    }

    const AlignmentType input_alignment = alignment_iter->second;
    if (!found_valid_input) {
      first_valid_alignment = input_alignment;
      found_valid_input = true;
    }
    if (input_alignment != first_valid_alignment || input_alignment < min_supported_type) {
      has_mismatched_inputs = true;
    }
    if (input_alignment > output_alignment_type) {
      output_alignment_type = input_alignment;
    }
  }

  for (auto &output : node->outputs()) {
    tensor_to_align_type_[&output->attr] = output_alignment_type;
  }

  if (has_mismatched_inputs) {
    GELOGD("Node [%s] will be set aligned_type with [%u] from input.", node->GetNamePtr(),
           static_cast<uint32_t>(output_alignment_type));
    GE_ASSERT_SUCCESS(BackPropagateAlignment(node, output_alignment_type));
  }

  return ge::SUCCESS;
}

// brc轴在尾轴,则输入不需要对齐
// 输出为轴为0理论上可以向上一根轴对齐,暂时不考虑这一策略
// 尾轴离散,输出也是对齐的?
ge::Status AlignmentHandler::BroadcastAlignmentInferFunc(const ge::AscNodePtr &node) {
  auto &output_attr = node->outputs[0].attr;
  auto &input_attr = node->inputs[0].attr;
  auto iter = tensor_to_align_type_.find(&input_attr);
  // 输入是scalar,可以不需要对齐
  if (iter == tensor_to_align_type_.end()) {
    tensor_to_align_type_[&output_attr] = AlignmentType::kUnAligned;
    return ge::SUCCESS;
  }
  GE_ASSERT_TRUE(input_attr.repeats.size() == output_attr.repeats.size());
  GE_ASSERT_TRUE(output_attr.axis.size() == output_attr.repeats.size());
  tensor_to_align_type_[&output_attr] = AlignmentType::kAligned;
  bool found_brc_axis = false;
  for (int64_t axis_id : output_attr.vectorized_axis) {
    auto it = std::find(output_attr.axis.begin(), output_attr.axis.end(), axis_id);
    GE_ASSERT_TRUE(it != output_attr.axis.end());
    size_t distance = std::distance(output_attr.axis.begin(), it);
    if (found_brc_axis) {
      if (input_attr.repeats[distance] != ge::sym::kSymbolOne && output_attr.repeats[distance] != ge::sym::kSymbolOne) {
        GELOGD("Brc node[%s]'s input will be set aligned for non_tail axis brc.", node->GetNamePtr());
        if (iter->second == AlignmentType::kUnAligned) {
          return BackPropagateAlignment(node, AlignmentType::kAligned);
        }
        return ge::SUCCESS;
      }
    } else if (input_attr.repeats[distance] == ge::sym::kSymbolOne &&
               output_attr.repeats[distance] != ge::sym::kSymbolOne) {
      found_brc_axis = true;
    }
  }
  if (!found_brc_axis) {
    tensor_to_align_type_[&output_attr] = iter->second;
  }

  return ge::SUCCESS;
}

ge::Status AlignmentHandler::ConcatAlignmentInferFunc(const ge::AscNodePtr &node) {
  // 小尾轴场景不对齐
  if (ascir::utils::UseSmallTailConcatApi(*node)) {
    // TTODO 消除Brc后可能会导致repeat不连续，先用attr规避，后续整改
    (void)ge::AttrUtils::SetBool(node->GetOpDesc(), "_concat_small_tail", true);
    auto &output_attr = node->outputs[0].attr;
    GE_ASSERT_TRUE(!output_attr.strides.empty());
    tensor_to_align_type_[&output_attr] = AlignmentType::kUnAligned;
    GELOGD("Concat node[%s] may keep unaligned for small tail concat api.", node->GetNamePtr());
  } else {
    GE_ASSERT_SUCCESS(DefaultAlignmentInferFunc(node, AlignmentType::kAligned));
  }
  return ge::SUCCESS;
}

ge::Status AlignmentHandler::EleWiseAlignmentInferFunc(const ge::AscNodePtr &node) {
  return DefaultAlignmentInferFunc(node, AlignmentType::kUnAligned);
}

ge::Status AlignmentHandler::LoadAlignmentInferFunc(const ge::AscNodePtr &node) {
  auto &output_attr = node->outputs[0].attr;
  // 尾轴非连续,引入尾轴离散
  if (ScheduleUtils::IsLastAxisSliceLoad(node)) {
    GELOGD("Node[%s] is last axis discontinuous writing, input tensor needs to be aligned.", node->GetNamePtr());
    tensor_to_align_type_[&output_attr] = AlignmentType::kDiscontinuous;
  } else if (!ScheduleUtils::IsVectorizedAxisContinuousInGM(output_attr)) {
    // vectorized_axis 在gm上非连续,需要尾轴对齐搬运
    GELOGD("Node[%s] is discontinuous loading, input tensor needs to be aligned.", node->GetNamePtr());
    tensor_to_align_type_[&output_attr] = AlignmentType::kAligned;
  } else {
    // vectorized_axis连续则可以连续搬运
    tensor_to_align_type_[&output_attr] = AlignmentType::kUnAligned;
  }
  return ge::SUCCESS;
}

ge::Status AlignmentHandler::StoreAlignmentInferFunc(const ge::AscNodePtr &node) {
  auto &output_attr = node->outputs[0].attr;
  if (!ScheduleUtils::IsVectorizedAxisContinuousInGM(output_attr)) {
    GELOGD("Node[%s] is discontinuous writing, input tensor needs to be aligned.", node->GetNamePtr());
    tensor_to_align_type_[&output_attr] = AlignmentType::kAligned;
    GE_ASSERT_SUCCESS(BackPropagateAlignment(node, AlignmentType::kAligned));
  }
  return ge::SUCCESS;
}

ge::Status AlignmentHandler::AlignVectorizedStrides(const ascir::ImplGraph &impl_graph) {
  for (const auto &node : impl_graph.GetAllNodes()) {
    GE_ASSERT_NOTNULL(node);
    GE_ASSERT_SUCCESS(InferAlignmentForOneNode(node));
  }

  for (const auto &node : impl_graph.GetAllNodes()) {
    GE_ASSERT_NOTNULL(node);
    if (ScheduleUtils::IsBuffer(node)) {
      continue;
    }
    GE_ASSERT_SUCCESS(SetVectorizedStridesForOneNode(node));
  }

  return ge::SUCCESS;
}

ge::Status AlignmentHandler::InferAlignmentForOneNode(const ge::AscNodePtr &node) {
  if (ScheduleUtils::IsBuffer(node)) {
    return ge::SUCCESS;
  }
  ge::ComputeType compute_type = node->attr.api.compute_type;
  auto it = compute_type_to_infer_func_.find(compute_type);
  if (it != compute_type_to_infer_func_.end()) {
    GE_ASSERT_SUCCESS(it->second(node), "Failed to infer alignment for node: [%s], type: %d", node->GetNamePtr(),
                      static_cast<int32_t>(compute_type));
  } else {
    // 默认情况使用尾轴对齐
    GE_ASSERT_SUCCESS(DefaultAlignmentInferFunc(node, AlignmentType::kAligned),
                      "Failed to infer alignment for node: [%s] by default align func, type: %d", node->GetNamePtr(),
                      static_cast<int32_t>(compute_type));
  }

  return ge::SUCCESS;
}

// 反刷输入,刷完要更新输入的输出
ge::Status AlignmentHandler::BackPropagateAlignment(const ge::AscNodePtr &node, AlignmentType align_type) {
  std::set<ge::Node *> visited_nodes;
  std::queue<ge::Node *> node_queue;
  visited_nodes.emplace(node.get());
  for (const auto &input : node->inputs()) {
    auto asc_node = std::dynamic_pointer_cast<ge::AscNode>(input->anchor.GetOwnerNode());
    if ((asc_node == nullptr) || ScheduleUtils::IsBuffer(asc_node)) {
      continue;
    }
    if (tensor_to_align_type_[&input->attr] != align_type) {
      node_queue.emplace(asc_node.get());
      visited_nodes.emplace(asc_node.get());
    }
  }

  while (!node_queue.empty()) {
    auto curr_node = dynamic_cast<ge::AscNode *>(node_queue.front());
    node_queue.pop();
    GE_ASSERT_NOTNULL(curr_node);
    bool alignment_changed = false;
    for (auto &output : curr_node->outputs()) {
      if (tensor_to_align_type_[&output->attr] == align_type) {
        continue;
      }
      GELOGD("Node [%s]'s align type need to be changed.", curr_node->GetNamePtr());
      tensor_to_align_type_[&output->attr] = align_type;
      alignment_changed = true;
      // Add output
      for (auto &peer_in : output->anchor.GetPeerInDataAnchorsPtr()) {
        if (peer_in == nullptr) {
          continue;
        }
        auto asc_node = std::dynamic_pointer_cast<ge::AscNode>(peer_in->GetOwnerNode());
        GE_ASSERT_NOTNULL(asc_node);
        if (!ScheduleUtils::IsBuffer(asc_node) && visited_nodes.find(asc_node.get()) == visited_nodes.end()) {
          node_queue.push(asc_node.get());
          visited_nodes.insert(asc_node.get());
        }
      }
    }
    if (!alignment_changed) {
      continue;
    }
    for (const auto &input : curr_node->inputs()) {
      auto asc_node = std::dynamic_pointer_cast<ge::AscNode>(input->anchor.GetOwnerNode());
      if ((asc_node == nullptr) || ScheduleUtils::IsBuffer(asc_node)) {
        continue;
      }

      if (visited_nodes.find(asc_node.get()) == visited_nodes.end()) {
        node_queue.push(asc_node.get());
        visited_nodes.insert(asc_node.get());
      }
    }
  }
  return ge::SUCCESS;
}

ge::Status AlignmentHandler::SetVectorizedStridesForOneNode(const ge::AscNodePtr &node) {
  if (ScheduleUtils::IsStore(node)) {
    node->outputs[0].attr.vectorized_strides = node->inputs[0].attr.vectorized_strides;
    return ge::SUCCESS;
  }
  for (const auto &output : node->outputs()) {
    const auto &output_attr = output->attr;
    auto type_iter = tensor_to_align_type_.find(&output_attr);
    GE_ASSERT_TRUE(type_iter != tensor_to_align_type_.end(), "Node [%s] has not visited tensor.", node->GetNamePtr());
    GE_ASSERT_TRUE(!output_attr.vectorized_axis.empty(), "Node [%s] output tensor has empty vectorized_axis.",
                   node->GetNamePtr());
    GE_ASSERT_TRUE(output_attr.axis.size() == output_attr.repeats.size(),
                   "Node [%s] output tensor axis and repeats size mismatch.", node->GetNamePtr());
    GE_ASSERT_TRUE(output_attr.axis.size() == output_attr.strides.size(),
                   "Node [%s] output tensor axis and strides size mismatch.", node->GetNamePtr());

    ascir::SizeExpr size_product = ge::sym::kSymbolOne;
    std::vector<ascir::SizeExpr> vectorized_strides;
    const auto dtype_size = ge::GetSizeByDataType(output_attr.dtype);
    GE_ASSERT_TRUE(dtype_size > 0, "Node [%s] output tensor dtype is invalid.", node->GetNamePtr());
    for (auto axis_it = output_attr.vectorized_axis.rbegin(); axis_it != output_attr.vectorized_axis.rend();
         ++axis_it) {
      const auto axis = *axis_it;
      auto axis_tensor_iter = std::find(output_attr.axis.begin(), output_attr.axis.end(), axis);
      GE_ASSERT_TRUE(axis_tensor_iter != output_attr.axis.end(),
                     "Can not find vectorized axis [%ld] in [%s]'s output tensor.", axis, node->GetNamePtr());

      const int64_t axis_index = std::distance(output_attr.axis.begin(), axis_tensor_iter);
      const auto &stride = output_attr.strides[axis_index];
      const auto &repeat = output_attr.repeats[axis_index];

      ascir::SizeExpr current_stride;
      if ((axis_it == output_attr.vectorized_axis.rbegin()) && (type_iter->second == AlignmentType::kDiscontinuous)) {
        // 尾轴且非连续, 尾轴stride对齐到32B
        current_stride = ge::sym::Align(ge::sym::kSymbolOne, kAlignWidth / dtype_size);
        size_product = current_stride * repeat;
      } else {
        if (stride == ge::sym::kSymbolZero) {
          current_stride = ge::sym::kSymbolZero;
        } else {
          current_stride = size_product;
        }

        if ((axis_it == output_attr.vectorized_axis.rbegin()) && (type_iter->second == AlignmentType::kAligned)) {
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
}  // namespace optimize::autoschedule
