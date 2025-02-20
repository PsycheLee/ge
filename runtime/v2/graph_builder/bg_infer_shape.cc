/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "bg_infer_shape.h"
#include "bg_infer_shape_range.h"
#include "securec.h"
#include "common/checker.h"
#include "common/omg_util.h"
#include "graph/utils/math_util.h"
#include "framework/common/debug/ge_log.h"
#include "exe_graph/lowering/value_holder.h"
#include "storage_format.h"
#include "graph/ir_definitions_recover.h"
#include "graph/utils/op_desc_utils.h"
#include "graph/utils/node_utils.h"
#include "bg_compatible_utils.h"
#include "framework/common/types.h"
#include "register/node_converter_registry.h"
#include "exe_graph/lowering/frame_selector.h"
#include "bg_model_desc.h"

namespace gert {
namespace bg {
namespace {
constexpr char const *kRetValType  = "_RetVal";
struct LowerIOShapes {
  std::vector<ValueHolderPtr> input_shapes;
  std::vector<ValueHolderPtr> output_shapes;
};
bool NeedInferShapeCompatible(const std::string &type, const gert::OpImplSpaceRegistryPtr &space_registry) {
  if (space_registry == nullptr) {
    return true;
  }
  auto op_funcs = space_registry->GetOpImpl(type);
  if ((op_funcs == nullptr) || (op_funcs->infer_shape == nullptr)) {
    return true;
  }
  return false;
}
} // namespace
/**
 *               NodeType(const)
 *                  |
 *      FindCompatibleInferShapeFunc
 *                  |
 *   all_shapes     |       OpBuffer(const)
 *        \         |           |
 *         \        |     CreateOpFromBuffer
 *          \       |         /
 *          CompatibleInferShape
 */

std::vector<ValueHolderPtr> BuildCompatibleInferShapeGraph(const ge::NodePtr &node,
                                                           const std::vector<ValueHolderPtr> &input_shapes) {
  std::string type;
  if (ge::GetOriginalType(node, type) != ge::SUCCESS) {
    GELOGE(ge::FAILED, "Failed to get original type from %s(%s).", node->GetName().c_str(), node->GetType().c_str());
    return {};
  }
  auto node_type = ValueHolder::CreateConst(type.c_str(), type.size() + 1, true);
  auto infer_func = ValueHolder::CreateSingleDataOutput("FindCompatibleInferShapeFunc", {node_type});

  auto op_buffer_vec = CompatibleUtils::BuildOpDescBufferConst(node);
  auto op = ValueHolder::CreateSingleDataOutput("CreateOpFromBuffer", op_buffer_vec);

  std::vector<ValueHolderPtr> inputs;
  inputs.emplace_back(op);
  inputs.emplace_back(infer_func);
  inputs.insert(inputs.cend(), input_shapes.cbegin(), input_shapes.cend());

  return ValueHolder::CreateDataOutput("CompatibleInferShape", inputs, node->GetAllOutDataAnchorsSize());
}

std::vector<ValueHolderPtr> BuildCompatibleInferShapeGraph(const ge::NodePtr &node,
                                                           const std::vector<ValueHolderPtr> &input_shapes,
                                                           LoweringGlobalData &global_data) {
  std::string type;
  GE_ASSERT_SUCCESS(ge::GetOriginalType(node, type), "Failed to get original type from %s(%s).",
                    node->GetName().c_str(), node->GetType().c_str());

  // 调用处已经校验node\op_desc不为空
  auto builder = [&type]() -> std::vector<bg::ValueHolderPtr> {
    return bg::FrameSelector::OnInitRoot([&]() -> std::vector<bg::ValueHolderPtr> {
      auto node_type = ValueHolder::CreateConst(type.c_str(), type.size() + 1, true);
      return {ValueHolder::CreateSingleDataOutput("FindCompatibleInferShapeFunc", {node_type})};
    });
  };
  auto infer_func = global_data.GetOrCreateUniqueValueHolder(
      type + "_FindCompatibleInferShapeFunc_", builder)[0];

  auto op_buffer_vec = CompatibleUtils::BuildOpDescBufferConst(node);
  auto op = ValueHolder::CreateSingleDataOutput("CreateOpFromBuffer", op_buffer_vec);

  std::vector<ValueHolderPtr> inputs;
  inputs.emplace_back(op);
  inputs.emplace_back(infer_func);
  inputs.insert(inputs.cend(), input_shapes.cbegin(), input_shapes.cend());

  return ValueHolder::CreateDataOutput("CompatibleInferShape", inputs, node->GetAllOutDataAnchorsSize());
}

/*
 *        InferShape
 *        /        \
 * all-shapes      FindInferShapeFunc
 *                    /         \
 *               node-type   space_registry
 */
std::vector<ValueHolderPtr> BuildInferShapeGraph(const ge::NodePtr &node,
                                                 const std::vector<ValueHolderPtr> &input_shapes,
                                                 LoweringGlobalData &global_data) {
  std::string type;
  if (ge::GetOriginalType(node, type) != ge::SUCCESS) {
    GELOGE(ge::FAILED, "Failed to get original type from %s(%s).", node->GetName().c_str(), node->GetType().c_str());
    return {};
  }
  // 调用处已经校验node\op_desc不为空
  ge::OppImplVersion opp_impl_version = node->GetOpDesc()->GetOppImplVersion();
  auto builder = [&type, &opp_impl_version, &global_data]() -> std::vector<bg::ValueHolderPtr> {
    return bg::FrameSelector::OnInitRoot([&]() -> std::vector<bg::ValueHolderPtr> {
      auto node_type = ValueHolder::CreateConst(type.c_str(), type.size() + 1, true);
      auto space_registry = bg::HolderOnInit(bg::GetSpaceRegistry(global_data, opp_impl_version));
      return {ValueHolder::CreateSingleDataOutput("FindInferShapeFunc", {node_type, space_registry})};
    });
  };
  auto infer_func = global_data.GetOrCreateUniqueValueHolder(
    type + "_FindInferShapeFunc_" + to_string(static_cast<int32_t>(opp_impl_version)), builder)[0];
  auto inputs = input_shapes;
  inputs.emplace_back(infer_func);
  return ValueHolder::CreateDataOutput("InferShape", inputs, node->GetAllOutDataAnchorsSize());
}

/*
 *        InferShape
 *        /        \
 * all-shapes      FindInferShapeFunc
 *                        |
 *                     node-type
 */
std::vector<ValueHolderPtr> BuildInferShapeGraph(const ge::NodePtr &node,
                                                 const std::vector<ValueHolderPtr> &input_shapes) {
  std::string type;
  if (ge::GetOriginalType(node, type) != ge::SUCCESS) {
    GELOGE(ge::FAILED, "Failed to get original type from %s(%s).", node->GetName().c_str(), node->GetType().c_str());
    return {};
  }
  auto node_type = ValueHolder::CreateConst(type.c_str(), type.size() + 1, true);
  GE_ASSERT_NOTNULL(node->GetOpDesc());
  auto space_registry = DefaultOpImplSpaceRegistry::GetInstance().GetDefaultSpaceRegistry(
    node->GetOpDesc()->GetOppImplVersion());
  if (space_registry == nullptr) {
    GELOGE(ge::FAILED, "Invalid default space registry!");
    return {};
  }
  auto space_registry_const = ValueHolder::CreateConst(space_registry.get(), sizeof(space_registry));
  auto infer_func = ValueHolder::CreateSingleDataOutput("FindInferShapeFunc", {node_type, space_registry_const});
  auto inputs = input_shapes;
  inputs.emplace_back(infer_func);
  return ValueHolder::CreateDataOutput("InferShape", inputs, node->GetAllOutDataAnchorsSize());
}

std::vector<ValueHolderPtr> InferStorageShape(const ge::NodePtr &node, const std::vector<ValueHolderPtr> &input_shapes,
                                              LoweringGlobalData &global_data) {
  if (node == nullptr) {
    return {};
  }

  auto real_inputs_size = node->GetInDataNodesAndAnchors().size();
  GE_ASSERT_EQ(input_shapes.size(), real_inputs_size);
  // To compatible with old version infer_fun, build differnt exe graph for infershape
  std::string type;
  if (ge::GetOriginalType(node, type) != ge::SUCCESS) {
    GELOGE(ge::FAILED, "Failed to get original type from %s(%s).", node->GetName().c_str(), node->GetType().c_str());
    return {};
  }
  GE_ASSERT_NOTNULL(node->GetOpDesc());
  if (NeedInferShapeCompatible(type, global_data.GetSpaceRegistry(node->GetOpDesc()->GetOppImplVersion()))) {
    GELOGW("Node %s type %s not support v2 infershape. Turns to v1 infershape.", node->GetName().c_str(),
           type.c_str());
    return BuildCompatibleInferShapeGraph(node, input_shapes, global_data);
  }
  return BuildInferShapeGraph(node, input_shapes, global_data);
}

std::vector<ValueHolderPtr> InferStorageShapeWithoutGlobalData(const ge::NodePtr &node,
                                                               const std::vector<ValueHolderPtr> &input_shapes) {
  if (node == nullptr) {
    return {};
  }

  auto real_inputs_size = node->GetInDataNodesAndAnchors().size();
  if (input_shapes.size() != real_inputs_size) {
    GELOGE(ge::FAILED, "Failed to generate InferShape node for node %s, the input shapes size %zu, node input size %zu",
           node->GetName().c_str(), input_shapes.size(), real_inputs_size);
    return {};
  }
  // To compatible with old version infer_fun, build differnt exe graph for infershape
  std::string type;
  if (ge::GetOriginalType(node, type) != ge::SUCCESS) {
    GELOGE(ge::FAILED, "Failed to get original type from %s(%s).", node->GetName().c_str(), node->GetType().c_str());
    return {};
  }
  GE_ASSERT_NOTNULL(node->GetOpDesc());
  auto space_registry = DefaultOpImplSpaceRegistry::GetInstance().GetDefaultSpaceRegistry(
    node->GetOpDesc()->GetOppImplVersion());
  if (space_registry == nullptr) {
    GELOGE(ge::FAILED, "Invalid default space registry!");
    return {};
  }
  auto op_funcs = space_registry->GetOpImpl(type);
  if (op_funcs == nullptr || op_funcs->infer_shape == nullptr) {
    GELOGW("Node %s type %s not support v2 infershape. Truns to v1 infershape.", node->GetName().c_str(),
           type.c_str());
    return BuildCompatibleInferShapeGraph(node, input_shapes);
  }
  return BuildInferShapeGraph(node, input_shapes);
}

HyperStatus LowerInnerData(const ge::NodePtr &node, const std::vector<ValueHolderPtr> &input_shapes,
                           std::map<int64_t, LowerIOShapes> &node_2_shapes) {
  bg::ValueHolder::AddRelevantInputNode(node);
  auto index = GetParentNodeInputIndex(node);
  if ((index < 0) || (index >= static_cast<int64_t>(input_shapes.size()))) {
    GELOGE(ge::FAILED, "Node %s parent node index is %ld, not valid.", node->GetName().c_str(), index);
    return HyperStatus::ErrorStatus("Parent node index is invalid.");
  }
  node_2_shapes[node->GetOpDescBarePtr()->GetId()].output_shapes.emplace_back(input_shapes[index]);
  return HyperStatus::Success();
}

std::vector<ValueHolderPtr> LowerInnerRetVal(const std::vector<ge::NodePtr> &nodes,
                                             std::map<int64_t, LowerIOShapes> &node_2_shapes) {
  std::vector<ValueHolderPtr> output_shapes(nodes.size());
  for (const auto &ret_val : nodes) {
    auto index = GetParentNodeInputIndex(ret_val);
    if ((index < 0) || (index >= static_cast<int64_t>(nodes.size()))) {
      GELOGE(ge::FAILED, "Index[%ld] is invalid.", index);
      return {};
    }
    const auto &ret_val_inputs_and_anchors = ret_val->GetInDataNodesAndAnchors();
    if (ret_val_inputs_and_anchors.size() != 1U) {
      GELOGE(ge::FAILED, "Retval %s inputs size %zu is invalid.", ret_val->GetName().c_str(),
             ret_val_inputs_and_anchors.size());
      return {};
    }
    auto peer_node_2_out_index = ret_val_inputs_and_anchors.at(0);
    const int64_t peer_node_id = peer_node_2_out_index.first->GetOpDescBarePtr()->GetId();
    auto peer_node_out_shapes = node_2_shapes[peer_node_id].output_shapes;
    output_shapes[index] = peer_node_out_shapes.at(peer_node_2_out_index.second->GetIdx());
  }
  return output_shapes;
}

HyperStatus GetNodeInputShapes(const ge::NodePtr &node, std::map<int64_t, LowerIOShapes> &node_2_shapes) {
  const auto op_desc = node->GetOpDescBarePtr();
  GE_ASSERT_NOTNULL(op_desc);
  const int64_t node_id = op_desc->GetId();
  for (const auto &peer_node_and_anchor : node->GetInDataNodesAndAnchors()) {
    const auto &peer_node = peer_node_and_anchor.first;
    const auto out_index = peer_node_and_anchor.second->GetIdx();
    const auto &peer_output_shapes = node_2_shapes[peer_node->GetOpDescBarePtr()->GetId()].output_shapes;
    if (out_index < 0 || static_cast<size_t>(out_index) >= peer_output_shapes.size()) {
      GELOGE(ge::FAILED, "Node %s output shapes size is %zu, try invalid index %d.", peer_node->GetName().c_str(),
             peer_output_shapes.size(), out_index);
      return HyperStatus::ErrorStatus("Index %d out of range of peer out shape %zu.", out_index,
                                      peer_output_shapes.size());
    }
    node_2_shapes[node_id].input_shapes.emplace_back(peer_output_shapes.at(out_index));
  }
  return HyperStatus::Success();
}

ge::Status LoweringNormalNode(const ge::NodePtr &node, std::map<int64_t, LowerIOShapes> &node_2_shapes,
                              LoweringGlobalData &global_data) {
  bg::ValueHolder::SetCurrentComputeNode(node);
  if (!GetNodeInputShapes(node, node_2_shapes).IsSuccess()) {
    GELOGE(ge::FAILED, "get node input shape failed, node:%s", node->GetName().c_str());
    return ge::FAILED;
  }
  const auto op_desc = node->GetOpDescBarePtr();
  GE_ASSERT_NOTNULL(op_desc);
  const int64_t node_id = op_desc->GetId();
  const auto &output_shapes = InferStorageShape(node, node_2_shapes[node_id].input_shapes, global_data);
  node_2_shapes[node_id].output_shapes = output_shapes;
  return ge::SUCCESS;
}

std::vector<ValueHolderPtr> InferUbGraphShape(const ge::ComputeGraphPtr &compute_graph,
                                              const std::vector<ValueHolderPtr> &input_shapes,
                                              LoweringGlobalData &global_data) {
  if ((compute_graph->TopologicalSorting() != ge::GRAPH_SUCCESS) ||
      (ge::RecoverIrDefinitions(compute_graph) != ge::GRAPH_SUCCESS)) {
    return {};
  }
  std::map<int64_t, LowerIOShapes> node_2_shapes;
  std::vector<ge::NodePtr> ret_val_nodes;
  for (const auto &node : compute_graph->GetDirectNode()) {
    auto type = ge::NodeUtils::GetNodeType(node);
    if (type == ge::DATA) {
      LowerInnerData(node, input_shapes, node_2_shapes);
      continue;
    }
    if (type == kRetValType) {
      ret_val_nodes.emplace_back(node);
      continue;
    }
    // lowering normal node
    auto ret = LoweringNormalNode(node, node_2_shapes, global_data);
    if (ret != ge::SUCCESS) {
      GELOGE(ret, "lowering normal node failed, node:%s(%s)", node->GetName().c_str(), type.c_str());
      return {};
    }
  }
  return LowerInnerRetVal(ret_val_nodes, node_2_shapes);
}

bool IsOutputUnkownShape(const ge::OpDescPtr &op_desc) {
  for (auto &out_tensor : op_desc->GetAllOutputsDescPtr()) {
    if (out_tensor != nullptr && out_tensor->GetShape().IsUnknownShape()) {
      return true;
    }
  }
  return false;
}

bool IsUnkownShape(const ge::OpDescPtr &op_desc) {
  if (IsOutputUnkownShape(op_desc)) {
    return true;
  }
  for (auto &in_tensor : op_desc->GetAllInputsDescPtr()) {
    if (in_tensor != nullptr && in_tensor->GetShape().IsUnknownShape()) {
      return true;
    }
  }
  return false;
}
}  // namespace bg
}  // namespace gert
