/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "alignment_strategy.h"
#include "ascir_utils.h"
#include "graph/utils/graph_utils.h"
#include "ascir_ops_utils.h"
#include "symbolizer/symbolic_utils.h"

namespace optimize {
namespace {
bool IsTailAxisTranspose(const ge::AscTensorAttr &attr) {
  const size_t axis_size = attr.vectorized_axis.size();
  if (axis_size <= 1UL) {
    return false;
  }
  // check tail_axis
  auto tail_axis_iter = std::find(attr.axis.begin(), attr.axis.end(), attr.vectorized_axis[axis_size - 1UL]);
  GE_ASSERT_TRUE(tail_axis_iter != attr.axis.end(), "Can not find vectorized axis [%ld], axis attr may be invalid.",
                 attr.vectorized_axis[axis_size - 1UL]);
  const size_t tail_index = std::distance(attr.axis.begin(), tail_axis_iter);
  if (ge::SymbolicUtils::StaticCheckEq(attr.strides[tail_index], ge::sym::kSymbolZero) != ge::TriBool::kTrue) {
    return false;
  }

  for (size_t i = static_cast<size_t>(axis_size - 1UL); i > 0UL; --i) {
    auto iter = std::find(attr.axis.begin(), attr.axis.end(), attr.vectorized_axis[i]);
    GE_ASSERT_TRUE(tail_axis_iter != attr.axis.end(), "Can not find vectorized axis [%ld], axis attr may be invalid.",
                   attr.vectorized_axis[i]);
    const size_t index = std::distance(attr.axis.begin(), iter);
    if (ge::SymbolicUtils::StaticCheckEq(attr.strides[index], ge::sym::kSymbolZero) != ge::TriBool::kTrue) {
      return true;
    }
  }

  // 非连续搬运
  for (auto id = attr.vectorized_axis.rbegin(); id != attr.vectorized_axis.rend(); ++id) {
    auto iter = std::find(attr.axis.begin(), attr.axis.end(), *id);
    GE_ASSERT_TRUE(iter != attr.axis.end(), "Can not find vectorized axis [%ld], axis attr may be invalid.", *id);
    const size_t index = std::distance(attr.axis.begin(), iter);
    // 考虑到通用模板要兼顾reduce的限制, 因此,尾轴为1的非连续load,不会当成DisContinuous处理
    if (ge::SymbolicUtils::StaticCheckEq(attr.strides[index], ge::sym::kSymbolZero) == ge::kTrue) {
      continue;
    }
    return ge::SymbolicUtils::StaticCheckNe(attr.strides[index], ge::sym::kSymbolOne) == ge::kTrue;
  }
  return false;
}

bool IsLoadNeedAlignForReduce(const ge::AscNodePtr &node) {
  bool is_tail_axis_transpose = IsTailAxisTranspose(node->outputs[0].attr);
  if (!is_tail_axis_transpose) {
    return false;
  }

  std::set<ge::Node *> visited_nodes;
  std::queue<ge::Node *> node_queue;
  node_queue.emplace(node.get());
  visited_nodes.emplace(node.get());
  while (!node_queue.empty()) {
    const auto top_node = node_queue.front();
    node_queue.pop();
    for (auto &out_node : top_node->GetOutNodes()) {
      auto asc_node = std::dynamic_pointer_cast<ge::AscNode>(out_node);
      if ((asc_node == nullptr) || optimize::ScheduleUtils::IsBuffer(asc_node)) {
        continue;
      }
      if (optimize::ScheduleUtils::IsReduce(asc_node)) {
        return true;
      }
      if (visited_nodes.insert(asc_node.get()).second) {
        node_queue.push(asc_node.get());
      }
    }
  }
  return false;
}
}  // namespace

AlignmentType AlignmentStrategy::GetDefaultAlignmentType() {
  return AlignmentType::kAligned;
}

// brc轴在尾轴,则输入不需要对齐
// 输出为轴为0理论上可以向上一根轴对齐,暂时不考虑这一策略
// 尾轴离散,输出也是对齐的?
ge::Status AlignmentStrategy::BroadcastAlignmentInferFunc(const ge::AscNodePtr &node) {
  const auto &output_attr = node->outputs[0].attr;
  const auto &input_attr = node->inputs[0].attr;
  const auto iter = tensor_to_align_type_.find(&input_attr);
  // 输入是scalar,可以不需要对齐
  if (iter == tensor_to_align_type_.end()) {
    tensor_to_align_type_[&output_attr] = {AlignmentType::kNotAligned};
    return ge::SUCCESS;
  }
  GE_ASSERT_TRUE(input_attr.repeats.size() == output_attr.repeats.size());
  GE_ASSERT_TRUE(output_attr.axis.size() == output_attr.repeats.size());
  tensor_to_align_type_[&output_attr] = {AlignmentType::kAligned};
  bool found_brc_axis = false;
  for (int64_t axis_id : output_attr.vectorized_axis) {
    auto it = std::find(output_attr.axis.begin(), output_attr.axis.end(), axis_id);
    GE_ASSERT_TRUE(it != output_attr.axis.end());
    const size_t distance = std::distance(output_attr.axis.begin(), it);
    if (found_brc_axis) {
      if (ge::SymbolicUtils::StaticCheckEq(input_attr.repeats[distance], ge::sym::kSymbolOne) != ge::TriBool::kTrue &&
          ge::SymbolicUtils::StaticCheckEq(output_attr.repeats[distance], ge::sym::kSymbolOne) != ge::TriBool::kTrue) {
        GELOGD("Brc node[%s]'s input will be set aligned for non_tail axis brc.", node->GetNamePtr());
        if (iter->second.align_type == AlignmentType::kNotAligned ||
            iter->second.align_type == AlignmentType::kFixedNotAligned) {
          return BackPropagateAlignment(node);
        }
        return ge::SUCCESS;
      }
    } else if (ge::SymbolicUtils::StaticCheckEq(
                   input_attr.repeats[distance], ge::sym::kSymbolOne) == ge::TriBool::kTrue &&
               ge::SymbolicUtils::StaticCheckEq(
                   output_attr.repeats[distance], ge::sym::kSymbolOne) != ge::TriBool::kTrue) {
      found_brc_axis = true;
    }
  }
  if (!found_brc_axis) {
    tensor_to_align_type_[&output_attr] = iter->second;
  }

  return ge::SUCCESS;
}

ge::Status AlignmentStrategy::ConcatAlignmentInferFunc(const ge::AscNodePtr &node) {
  // 小尾轴场景输入不需要对齐
  bool output_need_align = false;
  if (ascir::utils::UseSmallTailConcatApi(*node, &output_need_align)) {
    // TTODO 消除Brc后可能会导致repeat不连续，先用attr规避，后续整改
    (void)ge::AttrUtils::SetBool(node->GetOpDesc(), "_concat_small_tail", true);
    const auto &output_attr = node->outputs[0].attr;
    GE_ASSERT_TRUE(!output_attr.strides.empty());
    auto align_type = output_need_align ? AlignmentType::kAligned : AlignmentType::kNotAligned;
    tensor_to_align_type_[&output_attr] = {align_type};
    GELOGD("Concat node[%s] may keep unaligned for small tail concat api.", node->GetNamePtr());
  } else {
    GE_ASSERT_SUCCESS(DefaultAlignmentInferFunc(node));
  }
  return ge::SUCCESS;
}

ge::Status AlignmentStrategy::EleWiseAlignmentInferFunc(const ge::AscNodePtr &node) {
  if (ge::ops::IsOps<ge::ascir_op::RemovePad>(node)) {
    tensor_to_align_type_[&node->outputs[0].attr] = {AlignmentType::kFixedNotAligned};
    return ge::SUCCESS;
  }

  bool has_aligned_input = false;
  bool has_fix_unaligned = false;
  auto out_type = AlignmentType::kNotAligned;
  for (const auto &input : node->inputs()) {
    auto alignment_iter = tensor_to_align_type_.find(&input->attr);
    if (alignment_iter == tensor_to_align_type_.end()) {
      continue;
    }

    const AlignmentType input_alignment = alignment_iter->second.align_type;
    if (input_alignment == AlignmentType::kAligned || input_alignment == AlignmentType::kDiscontinuous) {
      has_aligned_input = true;
      out_type = std::max(out_type, input_alignment);
    } else if (input_alignment == AlignmentType::kFixedNotAligned) {
      has_fix_unaligned = true;
    }
  }

  if (has_aligned_input) {
    for (const auto &output : node->outputs()) {
      tensor_to_align_type_[&output->attr] = {out_type};
    }
    return BackPropagateAlignment(node, out_type);
  }

  if (has_fix_unaligned) {
    // 反响传递fix
    out_type = AlignmentType::kFixedNotAligned;
    GE_ASSERT_SUCCESS(BackPropagateFixUnAlignType(node));
  }

  for (const auto &output : node->outputs()) {
    tensor_to_align_type_[&output->attr] = {out_type};
  }

  return ge::SUCCESS;
}

ge::Status AlignmentStrategy::LoadAlignmentInferFunc(const ge::AscNodePtr &node) {
  const auto &output_attr = node->outputs[0].attr;
  // 尾轴非连续,引入尾轴离散
  if (IsNeedDiscontinuousAligned(output_attr)) {
    GELOGD("Node[%s] is last axis discontinuous writing, input tensor needs to be aligned.", node->GetNamePtr());
    tensor_to_align_type_[&output_attr] = {AlignmentType::kDiscontinuous};
  } else if (!ScheduleUtils::IsVectorizedAxisContinuousInGM(output_attr) || IsLoadNeedAlignForReduce(node)) {
    // vectorized_axis 在gm上非连续,需要尾轴对齐搬运
    GELOGD("Node[%s] is discontinuous loading, input tensor needs to be aligned.", node->GetNamePtr());
    tensor_to_align_type_[&output_attr] = {AlignmentType::kAligned};
  } else {
    GELOGD("Node[%s] is continuous loading, input tensor does not needs to be aligned.", node->GetNamePtr());
    // vectorized_axis连续则可以连续搬运
    tensor_to_align_type_[&output_attr] = {AlignmentType::kNotAligned};
  }
  return ge::SUCCESS;
}

ge::Status AlignmentStrategy::StoreAlignmentInferFunc(const ge::AscNodePtr &node) {
  const auto &output_attr = node->outputs[0].attr;
  AlignmentType input_align = tensor_to_align_type_[&node->inputs[0].attr].align_type;
  tensor_to_align_type_[&output_attr] = {input_align};
  if (!ScheduleUtils::IsVectorizedAxisContinuousInGM(output_attr) &&
      (input_align == AlignmentType::kNotAligned || input_align == AlignmentType::kFixedNotAligned)) {
    GELOGD("Node[%s] is discontinuous writing, input tensor needs to be aligned.", node->GetNamePtr());
    tensor_to_align_type_[&output_attr] = {AlignmentType::kAligned};
    GE_ASSERT_SUCCESS(BackPropagateAlignment(node));
  }
  return ge::SUCCESS;
}

ge::Status AlignmentStrategy::DefaultAlignmentInferFunc(const ge::AscNodePtr &node) {
  const auto default_align_type = GetDefaultAlignmentType();
  for (const auto &output : node->outputs()) {
    tensor_to_align_type_[&output->attr] = {default_align_type};
  }

  bool has_mismatched_inputs = false;
  for (const auto &input : node->inputs()) {
    auto alignment_iter = tensor_to_align_type_.find(&input->attr);
    if (alignment_iter == tensor_to_align_type_.end()) {
      continue;
    }

    const AlignmentType input_alignment = alignment_iter->second.align_type;
    if (input_alignment != default_align_type) {
      has_mismatched_inputs = true;
      break;
    }
  }
  if (has_mismatched_inputs) {
    GELOGD("Node [%s] will set aligned_type with [%u] for inputs.", node->GetNamePtr(),
           static_cast<uint32_t>(default_align_type));
    GE_ASSERT_SUCCESS(BackPropagateAlignment(node));
  }

  return ge::SUCCESS;
}
}  // namespace optimize