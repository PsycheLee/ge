/**
* Copyright (c) Huawei Technologies Co., Ltd. 2025 All rights reserved.
*
* Licensed under the Apache License, Version 2.0 (the "License");
* you may not use this file except in compliance with the License.
* You may obtain a copy of the License at
*
* http://www.apache.org/licenses/LICENSE-2.0
*
* Unless required by applicable law or agreed to in writing, software
* distributed under the License is distributed on an "AS IS" BASIS,
* WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
* See the License for the specific language governing permissions and
* limitations under the License.
 */
#include "equivalent_graph_recognizer.h"
#include "graph/ascendc_ir/utils/asc_tensor_utils.h"
namespace att {
namespace {
std::vector<ge::AscNodePtr> GetAllNodes(const ge::AscGraph &graph) {
  std::vector<ge::AscNodePtr> nodes;
  for (const auto &node : graph.GetAllNodes()) {
    nodes.push_back(node);
  }
  return nodes;
}

std::map<int64_t, ge::AxisPtr> GetAllAxisInfo(const ge::AscGraph &graph) {
  std::map<int64_t, ge::AxisPtr> axes_info;
  for (auto &ax : graph.GetAllAxis()) {
    axes_info[ax->id] = ax;
  }
  return axes_info;
}

bool IsAxisEqual(const ge::AxisPtr &axis1, const ge::AxisPtr &axis2) {
  if (axis1->type != axis2->type) {
    GELOGD("Axis: [%d] and Axis: [%d] has different type [%d vs %d]", axis1->id, axis2->id, axis1->type, axis2->type);
    return false;
  }
  // 当前仅仅比较轴的切分方式是否一致
  return true;
}

bool IsMemAttrEqual(const ge::MemAttr &mem1, const ge::MemAttr &mem2) {
  return (mem1.alloc_type == mem2.alloc_type) && (mem1.position == mem2.position);
}

bool IsCompareAxis(const ge::AxisPtr &axis) {
  return (axis->type == ge::Axis::Type::kAxisTypeOriginal) || (axis->type == ge::Axis::Type::kAxisTypeTileInner) ||
         (axis->type == ge::Axis::Type::kAxisTypeBlockInner) || (axis->type == ge::Axis::Type::kAxisTypeMerged);
}

std::vector<ge::AxisPtr> GetCompareAxes(const std::vector<ge::AxisPtr> &graph1_all_axes) {
  std::vector<ge::AxisPtr> graph1_axes;
  for (const auto &axis : graph1_all_axes) {
    if (IsCompareAxis(axis)) {
      graph1_axes.push_back(axis);
    }
  }
  return graph1_axes;
}
}
EquivalentGraphRecognizer::EquivalentGraphRecognizer(const ge::AscGraph &graph1, const ge::AscGraph &graph2)
    : graph1_(graph1), graph2_(graph2) {
  axis_id_to_axis_map1_ = GetAllAxisInfo(graph1_);
  axis_id_to_axis_map2_ = GetAllAxisInfo(graph2_);
}

bool EquivalentGraphRecognizer::CompareAxis(const int64_t axis_id, const int64_t axis_id2) const {
  const auto iter1 = axis_id_to_axis_map1_.find(axis_id);
  const auto iter2 = axis_id_to_axis_map2_.find(axis_id2);
  if ((iter1 != axis_id_to_axis_map1_.cend()) && (iter2!= axis_id_to_axis_map2_.cend())) {
    auto axis1_from = iter1->second->from;
    auto axis2_from = iter2->second->from;
    if (axis1_from.size() != axis2_from.size()) {
      GELOGD("Axis: [%d] and Axis: [%d] has different parent axis size [%d vs %d]", axis_id, axis_id2,
             axis1_from.size(), axis2_from.size());
      return false;
    }
    if (axis1_from.empty() && axis2_from.empty()) {
      return IsAxisEqual(iter1->second, iter2->second);
    }
    for (size_t i = 0; i < axis1_from.size(); ++i) {
      bool is_equal = CompareAxis(axis1_from[i], axis2_from[i]);
      if (!is_equal) {
        GELOGD("Axis: [%d] and Axis: [%d] has different parent axis [%d vs %d]", axis_id, axis_id2,
               axis1_from[i], axis2_from[i]);
        return false;
      }
    }
  }
  return true;
}

bool EquivalentGraphRecognizer::IsMemEquivalent(const ge::AscTensorAttr &tensor1,
                                                const ge::AscTensorAttr &tensor2) const {
  const auto &mem1 = tensor1.mem;
  const auto &mem2 = tensor2.mem;
  // 构图连边一致、节点类型一致、数据类型一致，切分方式也一致，当前认为内存复用也是一致的，暂不做额外的比较
  return IsMemAttrEqual(mem1, mem2);
}

bool EquivalentGraphRecognizer::CompareExpression(const ge::Expression &expr1, const ge::Expression &expr2) const {
  if (expr1.GetExprType() != expr2.GetExprType()) {
    GELOGD("Expression: [%s] and Expression: [%s] has different type [%d vs %d]", expr1.ToString().c_str(),
           expr2.ToString().c_str(), expr1.GetExprType(), expr2.GetExprType());
    return false;
  }
  if (expr1.IsConstExpr() && expr2.IsConstExpr()) {
    if (expr1 != expr2) {
      GELOGD("Expression: [%s] and Expression: [%s] has different const value", expr1.Serialize().get(),
             expr2.Serialize().get());
      return false;
    }
  }
  const auto &free_sym1 = expr1.FreeSymbols();
  const auto &free_sym2 = expr2.FreeSymbols();
  if (free_sym1.size() != free_sym2.size()) {
    GELOGD("Expression: [%s] and Expression: [%s] has different free symbols size [%zu vs %zu]",
           expr1.ToString().c_str(), expr2.ToString().c_str(), free_sym1.size(), free_sym2.size());
    return false;
  }
  std::vector<std::pair<Expr, Expr>> var_replacement;
  for (size_t i = 0UL; i < free_sym1.size(); i++) {
    if ((free_sym1[i].GetExprType() == ge::ExprType::kExprVariable) &&
        (free_sym2[i].GetExprType() == ge::ExprType::kExprVariable)) {
      var_replacement.emplace_back(std::make_pair(free_sym1[i], free_sym2[i]));
    }
  }
  auto replace_expr1 = expr1.Replace(var_replacement);
  if (strcmp(replace_expr1.Serialize().get(), expr2.Serialize().get()) != 0) {
    GELOGD("Expression: [%s] and Expression: [%s] has different free symbols", expr1.Serialize().get(),
           expr2.Serialize().get());
    return false;
  }
  return true;
}

bool EquivalentGraphRecognizer::CompareExprs(const std::vector<ge::Expression> &exprs1,
                                             const std::vector<ge::Expression> &exprs2) const {
  for (size_t i = 0; i < exprs1.size(); ++i) {
    if (!CompareExpression(exprs1[i], exprs2[i])) {
      GELOGD("Tensor is not equivalent", i);
      return false;
    }
  }
  return true;
}

bool EquivalentGraphRecognizer::IsTensorViewEquivalent(const ge::AscTensorAttr &tensor1,
                                                       const ge::AscTensorAttr &tensor2) const {
  bool is_view_size_same = (tensor1.repeats.size() == tensor2.repeats.size()) &&
                           (tensor1.strides.size() == tensor2.strides.size()) &&
                           (tensor1.vectorized_strides.size() == tensor2.vectorized_strides.size()) &&
                           (tensor1.vectorized_axis.size() == tensor2.vectorized_axis.size());
  if (!is_view_size_same) {
    GELOGD("Tensor has different view size [%zu,%zu,%zu vs %zu,%zu,%zu]", tensor1.repeats.size(),
           tensor1.strides.size(), tensor1.axis.size(), tensor2.repeats.size(), tensor2.strides.size(),
           tensor2.axis.size());
    return false;
  }
  if (!CompareExprs(tensor1.repeats, tensor2.repeats)) {
    GELOGD("Tensor repeats is not equivalent");
    return false;
  }
  if (!CompareExprs(tensor1.strides, tensor2.strides)) {
    GELOGD("Tensor strides is not equivalent");
    return false;
  }
  if (!CompareExprs(tensor1.vectorized_strides, tensor2.vectorized_strides)) {
    GELOGD("Tensor vectorized_strides is not equivalent");
    return false;
  }
  return true;
}

bool EquivalentGraphRecognizer::IsAscTensorEquivalent(const ge::AscTensorAttr &tensor1,
                                                      const ge::AscTensorAttr &tensor2) const {
  if (tensor1.dtype != tensor2.dtype) {
    GELOGD("Tensor has different dtype [%d vs %d]", tensor1.dtype.operator ge::DataType(),
           tensor2.dtype.operator ge::DataType());
    return false;
  }
  for (size_t i = 0; i < tensor1.axis.size(); ++i) {
    if (!CompareAxis(tensor1.axis[i], tensor2.axis[i])) {
      GELOGD("Tensor has different axis [%d vs %d]", tensor1.axis[i], tensor2.axis[i]);
      return false;
    }
  }
  if (!IsTensorViewEquivalent(tensor1, tensor2)) {
    GELOGD("Tensor is not equivalent");
    return false;
  }
  return IsMemEquivalent(tensor1, tensor2);
}

bool EquivalentGraphRecognizer::IsAscNodeEquivalent(ge::AscNode &node1, ge::AscNode &node2) const {
  if (node1.GetType() != node2.GetType()) {
    GELOGD("Node: [%s] and Node: [%s] has different type [%s vs %s]", node1.GetName().c_str(),
           node2.GetName().c_str(), node1.GetType().c_str(), node2.GetType().c_str());
    return false;
  }
  const auto &node1_outputs = node1.outputs();
  const auto &node2_outputs = node2.outputs();
  if (node1_outputs.size() != node2_outputs.size()) {
    GELOGD("Node: [%s] and Node: [%s] has different output tensor size [%zu vs %zu]", node1.GetName().c_str(),
           node2.GetName().c_str(), node1_outputs.size(), node2_outputs.size());
    return false;
  }
  for (size_t i = 0; i < node1_outputs.size(); ++i) {
    const auto &tensor_att1 = node1_outputs[i];
    const auto &tensor_att2 = node2_outputs[i];
    GE_ASSERT_NOTNULL(tensor_att1);
    GE_ASSERT_NOTNULL(tensor_att2);
    if (!IsAscTensorEquivalent(tensor_att1->attr, tensor_att2->attr)) {
      GELOGD("Node: [%s] and Node: [%s] has different output tensor [%zu]", node1.GetName().c_str(),
             node2.GetName().c_str(), i);
      return false;
    }
  }
  return true;
}

bool EquivalentGraphRecognizer::IsInputNodeSame(const ge::AscNodePtr &asc_node1,
                                                const ge::AscNodePtr &asc_node2) const {
  std::vector<ge::Node *> input_nodes1;
  for (const auto &input : asc_node1->inputs()) {
    GE_ASSERT_NOTNULL(input);
    const auto node = ge::ascir::AscTensorUtils::GetOwner(*input);
    GE_ASSERT_NOTNULL(node);
    input_nodes1.emplace_back(node);
  }
  std::vector<ge::Node *> input_nodes2;
  for (const auto &input : asc_node2->inputs()) {
    GE_ASSERT_NOTNULL(input);
    const auto node = ge::ascir::AscTensorUtils::GetOwner(*input);
    GE_ASSERT_NOTNULL(node);
    input_nodes2.emplace_back(node);
  }
  if (input_nodes2.size() != input_nodes1.size()) {
    GELOGD("Node: [%s] and Node: [%s] has different input size [%zu vs %zu]", asc_node1->GetName().c_str(),
           asc_node2->GetName().c_str(), input_nodes1.size(), input_nodes2.size());
    return false;
  }
  for (size_t i = 0UL; i < input_nodes1.size(); ++i) {
    ge::AscNode node1(input_nodes1[i]->GetOpDesc(), input_nodes1[i]->GetOwnerComputeGraph());
    ge::AscNode node2(input_nodes2[i]->GetOpDesc(), input_nodes2[i]->GetOwnerComputeGraph());
    if (!IsAscNodeEquivalent(node1, node2)) {
      GELOGD("Node: [%s] and Node: [%s] has different input node name [%s vs %s]", asc_node1->GetName().c_str(),
             asc_node2->GetName().c_str(), input_nodes1[i]->GetName().c_str(), input_nodes2[i]->GetName().c_str());
      return false;
    }
  }
  return true;
}

bool EquivalentGraphRecognizer::IsEquivalent() const {
  std::vector<ge::AscNodePtr> graph1_nodes = GetAllNodes(graph1_);
  std::vector<ge::AscNodePtr> graph2_nodes = GetAllNodes(graph2_);
  auto graph1_nodes_size = graph1_nodes.size();
  auto graph2_nodes_size = graph2_nodes.size();
  if (graph1_nodes_size != graph2_nodes_size) {
    GELOGD("Graph: [%s] and Graph: [%s] has different node size [%zu vs %zu]", graph1_.GetName().c_str(),
           graph2_.GetName().c_str(), graph1_nodes_size, graph2_nodes_size);
    return false;
  }
  const auto &graph1_axes = GetCompareAxes(graph1_.GetAllAxis());
  const auto &graph2_axes = GetCompareAxes(graph2_.GetAllAxis());
  if (graph1_axes.size()!= graph2_axes.size()) {
    GELOGD("Graph: [%s] and Graph: [%s] has different axis size [%zu vs %zu]", graph1_.GetName().c_str(),
           graph2_.GetName().c_str(), graph1_axes.size(), graph2_axes.size());
    return false;
  }
  for (size_t i = 0; i < graph1_nodes_size; ++i) {
    const auto &graph1_node = graph1_nodes[i];
    const auto &graph2_node = graph2_nodes[i];
    GE_ASSERT_NOTNULL(graph1_node);
    GE_ASSERT_NOTNULL(graph2_node);
    if (!IsInputNodeSame(graph1_node, graph2_node)) {
      return false;
    }
    auto graph1_axis_size = graph1_node->attr.sched.axis.size();
    auto graph2_axis_size = graph2_node->attr.sched.axis.size();
    if (graph1_axis_size != graph2_axis_size) {
      GELOGD("Graph: [%s] and Graph: [%s]: node[%d] has different axis size [%zu vs %zu]", graph1_.GetName().c_str(),
             graph2_.GetName().c_str(), i, graph1_axis_size, graph2_axis_size);
      return false;
    }
    if (!IsAscNodeEquivalent(*graph1_node, *graph2_node)) {
      GELOGD("Graph: [%s] and Graph: [%s]: node[%d] is not equivalent", graph1_.GetName().c_str(),
             graph2_.GetName().c_str(), i);
      return false;
    }
  }
  return true;
}
}
