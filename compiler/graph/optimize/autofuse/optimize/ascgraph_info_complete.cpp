/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "ascgraph_info_complete.h"
#include <map>
#include <queue>
#include "schedule_utils.h"
#include "ascir_ops.h"
#include "ascendc_ir_def.h"
#include "inc/graph/symbolizer/symbolic.h"
#include "inc/graph/attribute_group/attr_group_shape_env.h"
#include "ascir_ops_utils.h"

using namespace ge::ascir_op;

namespace optimize {
namespace {
void InsertFreeSymbolsIntoVarSet(const ge::Expression &exp, SizeVarSet &size_vars) {
  std::vector<ge::Expression> free_symbols = exp.FreeSymbols();
  size_vars.insert(free_symbols.begin(), free_symbols.end());
}

void CompleteDataApiInfo(ge::AscNodePtr &node) {
  node->attr.api.compute_type = ge::ComputeType::kComputeInvalid;
  node->attr.api.type = ge::ApiType::kAPITypeBuffer;
  node->attr.api.unit = ge::ComputeUnit::kUnitNone;
}

void CompleteLoadApiInfo(ge::AscNodePtr &node) {
  node->attr.api.compute_type = ge::ComputeType::kComputeLoad;
  node->attr.api.type = ge::ApiType::kAPITypeCompute;
  node->attr.api.unit = ge::ComputeUnit::kUnitMTE2;
}

void CompleteStoreApiInfo(ge::AscNodePtr &node) {
  node->attr.api.compute_type = ge::ComputeType::kComputeStore;
  node->attr.api.type = ge::ApiType::kAPITypeCompute;
  node->attr.api.unit = ge::ComputeUnit::kUnitMTE2;
}

void CompleteElewiseApiInfo(ge::AscNodePtr &node) {
  node->attr.api.compute_type = ge::ComputeType::kComputeElewise;
  node->attr.api.type = ge::ApiType::kAPITypeCompute;
  node->attr.api.unit = ge::ComputeUnit::kUnitVector;
}

void CompleteBroadcastApiInfo(ge::AscNodePtr &node) {
  node->attr.api.compute_type = ge::ComputeType::kComputeBroadcast;
  node->attr.api.type = ge::ApiType::kAPITypeCompute;
  node->attr.api.unit = ge::ComputeUnit::kUnitVector;
}

void CompleteReduceApiInfo(ge::AscNodePtr &node) {
  node->attr.api.compute_type = ge::ComputeType::kComputeReduce;
  node->attr.api.type = ge::ApiType::kAPITypeCompute;
  node->attr.api.unit = ge::ComputeUnit::kUnitVector;
}

void CompleteConcatApiInfo(ge::AscNodePtr &node) {
  node->attr.api.compute_type = ge::ComputeType::kComputeConcat;
  node->attr.api.type = ge::ApiType::kAPITypeCompute;
  node->attr.api.unit = ge::ComputeUnit::kUnitVector;
}

void CompleteGatherApiInfo(ge::AscNodePtr &node) {
  node->attr.api.compute_type = ge::ComputeType::kComputeGather;
  node->attr.api.type = ge::ApiType::kAPITypeCompute;
  node->attr.api.unit = ge::ComputeUnit::kUnitMTE2;
}

enum class TraversalDirection : int32_t {
  OUTPUT_PATH = 0,
  INPUT_PATH,
};

void FindAllNodesInPath(ge::Node *node, const std::set<int64_t> &zero_stride_axis_ids,
                        std::unordered_map<ge::Node *, std::set<int64_t>> &node_to_zero_stride_axis_ids,
                        TraversalDirection direct) {
  std::queue<ge::Node *> node_queue;
  std::unordered_set<ge::Node *> visited;
  node_queue.push(node);
  while (!node_queue.empty()) {
    auto current = node_queue.front();
    node_queue.pop();
    if (visited.find(current) != visited.end()) {
      continue;
    }
    visited.insert(current);
    node_to_zero_stride_axis_ids[current].insert(zero_stride_axis_ids.begin(), zero_stride_axis_ids.end());
    if (direct == TraversalDirection::INPUT_PATH) {
      for (const auto &output : current->GetInAllNodes()) {
        if (visited.find(output.get()) == visited.end()) {
          node_queue.push(output.get());
        }
      }
    } else {
      for (const auto &output : current->GetOutDataNodes()) {
        if (visited.find(output.get()) == visited.end()) {
          node_queue.push(output.get());
        }
      }
    }
  }
}

Status AnalyzeZeroStrideAllowedIdsPerNode(
    const ge::AscGraph &impl_graph, std::unordered_map<ge::Node *, std::set<int64_t>> &node_to_zero_stride_axis_ids) {
  for (const auto &node : impl_graph.GetAllNodes()) {
    if (ScheduleUtils::IsBroadcast(node)) {
      std::set<int64_t> broadcast_ids;
      auto &axis = node->outputs[0].attr.axis;
      auto &src_strides = node->inputs[0].attr.strides;
      auto &dst_strides = node->outputs[0].attr.strides;
      // scalar直连场景
      if (src_strides.empty()) {
        for (auto axis_id : axis) {
          broadcast_ids.emplace(axis_id);
        }
        continue;
      }
      GE_ASSERT_TRUE(axis.size() == src_strides.size());
      GE_ASSERT_TRUE(axis.size() == dst_strides.size());
      for (size_t i = 0UL; i < src_strides.size(); ++i) {
        if (src_strides[i] != dst_strides[i] && src_strides[i] == 0) {
          broadcast_ids.emplace(axis[i]);
        }
      }
      FindAllNodesInPath(node.get(), broadcast_ids, node_to_zero_stride_axis_ids, TraversalDirection::INPUT_PATH);
    } else if (ScheduleUtils::IsReduce(node)) {
      std::set<int64_t> reduce_ids;
      auto &axis = node->outputs[0].attr.axis;
      auto &src_strides = node->inputs[0].attr.strides;
      auto &dst_strides = node->outputs[0].attr.strides;
      GE_ASSERT_TRUE(axis.size() == src_strides.size());
      GE_ASSERT_TRUE(axis.size() == dst_strides.size());
      for (size_t i = 0UL; i < src_strides.size(); ++i) {
        if (src_strides[i] != dst_strides[i] && dst_strides[i] == 0) {
          reduce_ids.emplace(axis[i]);
        }
      }
      FindAllNodesInPath(node.get(), reduce_ids, node_to_zero_stride_axis_ids, TraversalDirection::OUTPUT_PATH);
    }
  }
  return ge::SUCCESS;
}

}  // namespace

using CompleteApiInfoFunc = std::function<void(ge::AscNodePtr &)>;
struct Completer {
  CompleteApiInfoFunc complete_api_info;
};

void CompleteTransposeApiInfo(ge::AscNodePtr &node) {
  node->attr.api.compute_type = ge::ComputeType::kComputeTranspose;
  node->attr.api.type = ge::ApiType::kAPITypeCompute;
  node->attr.api.unit = ge::ComputeUnit::kUnitVector;
}

static const std::map<std::string, Completer> kOpTypeToCompleter = {
    {Workspace::Type, {&CompleteDataApiInfo}},      {Data::Type, {&CompleteDataApiInfo}},
    {Scalar::Type, {&CompleteDataApiInfo}},         {Output::Type, {&CompleteDataApiInfo}},
    {IndexExpr::Type, {&CompleteDataApiInfo}},      {Scalar::Type, {&CompleteDataApiInfo}},

    {Load::Type, {&CompleteLoadApiInfo}},           {Store::Type, {&CompleteStoreApiInfo}},

    {Sum::Type, {&CompleteReduceApiInfo}},          {Max::Type, {&CompleteReduceApiInfo}},
    {Mean::Type, {&CompleteReduceApiInfo}},         {Min::Type, {&CompleteReduceApiInfo}},
    {Prod::Type, {&CompleteReduceApiInfo}},         {All::Type, {&CompleteReduceApiInfo}},
    {Any::Type, {&CompleteReduceApiInfo}},

    {Broadcast::Type, {&CompleteBroadcastApiInfo}},
    {RemovePad::Type, {&CompleteElewiseApiInfo}},

    {Cast::Type, {&CompleteElewiseApiInfo}},        {Abs::Type, {&CompleteElewiseApiInfo}},
    {Neg::Type, {&CompleteElewiseApiInfo}},         {Exp::Type, {&CompleteElewiseApiInfo}},
    {Sqrt::Type, {&CompleteElewiseApiInfo}},        {Rsqrt::Type, {&CompleteElewiseApiInfo}},
    {Relu::Type, {&CompleteElewiseApiInfo}},        {Reciprocal::Type, {&CompleteElewiseApiInfo}},
    {Erf::Type, {&CompleteElewiseApiInfo}},         {Sign::Type, {&CompleteElewiseApiInfo}},
    {Tanh::Type, {&CompleteElewiseApiInfo}},        {Isnan::Type, {&CompleteElewiseApiInfo}},
    {IsFinite::Type, {&CompleteElewiseApiInfo}},    {Ln::Type, {&CompleteElewiseApiInfo}},
    {LogicalNot::Type, {&CompleteElewiseApiInfo}},

    {Add::Type, {&CompleteElewiseApiInfo}},         {Sub::Type, {&CompleteElewiseApiInfo}},
    {Mul::Type, {&CompleteElewiseApiInfo}},         {Div::Type, {&CompleteElewiseApiInfo}},
    {TrueDiv::Type, {&CompleteElewiseApiInfo}},     {Minimum::Type, {&CompleteElewiseApiInfo}},
    {Maximum::Type, {&CompleteElewiseApiInfo}},     {LogicalOr::Type, {&CompleteElewiseApiInfo}},
    {LogicalAnd::Type, {&CompleteElewiseApiInfo}},

    {Ge::Type, {&CompleteElewiseApiInfo}},          {Eq::Type, {&CompleteElewiseApiInfo}},
    {Ne::Type, {&CompleteElewiseApiInfo}},          {Gt::Type, {&CompleteElewiseApiInfo}},
    {Le::Type, {&CompleteElewiseApiInfo}},          {Lt::Type, {&CompleteElewiseApiInfo}},
    {Broadcast::Type, {&CompleteElewiseApiInfo}},   {Sigmoid::Type, {&CompleteElewiseApiInfo}},
    {Concat::Type, {&CompleteConcatApiInfo}},       {Gather::Type, {&CompleteGatherApiInfo}},

    {Where::Type, {&CompleteElewiseApiInfo}},       {Select::Type, {&CompleteElewiseApiInfo}},
    {ClipByValue::Type, {&CompleteElewiseApiInfo}}, {Pow::Type, {&CompleteElewiseApiInfo}},
    {Transpose::Type, {&CompleteTransposeApiInfo}},
    {BitwiseAnd::Type, {&CompleteElewiseApiInfo}},  {LeakyRelu::Type, {&CompleteElewiseApiInfo}},
    {FloorDiv::Type, {&CompleteElewiseApiInfo}},    {Gelu::Type, {&CompleteElewiseApiInfo}},
};

Status AscGraphInfoComplete::CompleteApiInfo(const ge::AscGraph &optimize_graph) {
  for (auto node : optimize_graph.GetAllNodes()) {
    auto it = kOpTypeToCompleter.find(node->GetType());
    GE_ASSERT_TRUE((it != kOpTypeToCompleter.end()), "CompleteApiInfo unsupported node name:[%s], type: [%s].",
                   node->GetNamePtr(), node->GetTypePtr());
    it->second.complete_api_info(node);
  }
  return ge::SUCCESS;
}

void AscGraphInfoComplete::AppendOriginalSizeVar(ge::AscGraph &graph, SizeVarSet &size_vars) {
  auto axes = graph.GetAllAxis();
  for (const auto &axis : axes) {
    InsertFreeSymbolsIntoVarSet(axis->size, size_vars);
  }
  auto all_nodes = graph.GetAllNodes();
  for (const auto &node : all_nodes) {
    if (!ge::ops::IsOps<Store>(node) && !ge::ops::IsOps<Load>(node) && !ge::ops::IsOps<Gather>(node)) {
      continue;
    }

    ge::Expression cur_load_offset;
    if (ScheduleUtils::GetNodeIrAttrOffset(node, cur_load_offset) == ge::SUCCESS) {
      InsertFreeSymbolsIntoVarSet(cur_load_offset, size_vars);
    }

    if (ge::ops::IsOps<Gather>(node)) {
      InsertFreeSymbolsIntoVarSet(node->inputs[0].attr.repeats.back(), size_vars);
    }

    for (const auto &exp : node->outputs[0].attr.repeats) {
      InsertFreeSymbolsIntoVarSet(exp, size_vars);
    }
    for (const auto &exp : node->outputs[0].attr.strides) {
      InsertFreeSymbolsIntoVarSet(exp, size_vars);
    }
  }
}

Status AscGraphInfoComplete::ChangeZeroStrideAxisContinuous(const ge::AscGraph &impl_graph) {
  std::unordered_map<ge::Node *, std::set<int64_t>> node_to_zero_stride_axis_ids;
  AnalyzeZeroStrideAllowedIdsPerNode(impl_graph, node_to_zero_stride_axis_ids);

  for (const auto &node : impl_graph.GetAllNodes()) {
    if (ScheduleUtils::IsBuffer(node)) {
      continue;
    }
    for (const auto &output : node->outputs()) {
      auto &axis = output->attr.axis;
      auto &strides = output->attr.strides;
      const auto &repeats = output->attr.repeats;
      GE_ASSERT_TRUE(strides.size() == axis.size());
      GE_ASSERT_TRUE(strides.size() == repeats.size());

      ascir::SizeExpr size_product = ge::sym::kSymbolOne;
      const auto node_iter = node_to_zero_stride_axis_ids.find(node.get());
      const bool has_zero_stride_axes = (node_iter != node_to_zero_stride_axis_ids.end());
      for (auto i = static_cast<int64_t>(axis.size() - 1); i >= 0; --i) {
        if (strides[i] != ge::sym::kSymbolZero) {
          size_product = size_product * repeats[i];
          continue;
        }
        bool should_update_stride = true;
        if (has_zero_stride_axes) {
          should_update_stride = (node_iter->second.count(axis[i]) == 0UL);
        }
        if (should_update_stride) {
          strides[i] = size_product;
        }
        size_product = size_product * repeats[i];
      }
    }
  }
  return ge::SUCCESS;
}
}  // namespace optimize
