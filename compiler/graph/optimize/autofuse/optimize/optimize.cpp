/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "optimize.h"
#include <queue>
#include "attr_utils.h"

#include "ascgen_log.h"
#include "ascir_ops.h"
#include "ascir_ops_utils.h"
#include "ascir_utils.h"
#include "autoschedule/autoschedule.h"
#include "graph_utils.h"
#include "graph/ascend_ir/utils/asc_tensor_utils.h"
#include "graph/ascend_ir/utils/asc_graph_utils.h"

using namespace ascir;
using namespace optimize;
using namespace ge::ascir_op;
using namespace ge::ops;

namespace {
bool IsNodeNeedAxis(const ge::AscNode &node) {
  return node.attr.api.compute_type != ge::ComputeType::kComputeInvalid;
}

int32_t RemoveWorkspace(ascir::ImplGraph &owner_graph) {
  for (auto node : owner_graph.GetAllNodes()) {
    if (node->GetType() != ge::ascir_op::Workspace::Type ||
        !(node->GetInDataNodes().size() == 1 && node->GetOutDataNodes().size() == 1)) {
      continue;
    }

    auto store_node = node->GetInDataAnchor(0)->GetPeerOutAnchor()->GetOwnerNode();
    auto load_node = node->GetOutDataAnchor(0)->GetPeerInDataAnchorsPtr().at(0)->GetOwnerNode();
    if (store_node->GetType() != ge::ascir_op::Store::Type || load_node->GetType() != ge::ascir_op::Load::Type) {
      continue;
    }
    auto src_anchor = store_node->GetInDataAnchor(0)->GetPeerOutAnchor();
    ge::GraphUtils::RemoveEdge(src_anchor, store_node->GetInDataAnchor(0));
    for (auto &dst_anchor : load_node->GetOutDataAnchor(0)->GetPeerInDataAnchors()) {
      ge::GraphUtils::RemoveEdge(load_node->GetOutDataAnchor(0), dst_anchor);
      ge::GraphUtils::AddEdge(src_anchor, dst_anchor);
    }

    auto owner_compute_graph = node->GetOwnerComputeGraph();
    owner_compute_graph->RemoveNode(store_node);
    owner_compute_graph->RemoveNode(load_node);
    owner_compute_graph->RemoveNode(node);
  }
  return 0;
}

void UpdateAxisByPath(ImplGraph &owner_graph, const ge::NodePtr &input_node, std::set<ge::Node *> &visited_nodes,
                      const Axis &concat_axis, const Axis &new_axis) {
  std::queue<ge::NodePtr> path_nodes;
  path_nodes.emplace(input_node);
  while (!path_nodes.empty()) {
    auto top = path_nodes.front();
    path_nodes.pop();
    visited_nodes.emplace(top.get());
    NodeView input_view = std::dynamic_pointer_cast<ge::AscNode>(top);
    if (!owner_graph.TryApplyAxisReplace(input_view, concat_axis, new_axis)) {
      continue;
    }
    // 向上遍历
    for (size_t idx = 0UL; idx < top->GetInDataNodesSize(); ++idx) {
      if (visited_nodes.count(top->GetInDataNodes().at(idx).get()) == 0UL) {
        path_nodes.push(top->GetInDataNodes().at(idx));
      }
    }
    // 向下遍历
    for (auto &out_node : top->GetOutDataNodes()) {
      if (visited_nodes.count(out_node.get()) == 0UL) {
        path_nodes.emplace(out_node);
      }
    }
  }
}

int32_t SplitConcatAxis(ascir::ImplGraph &owner_graph) {
  for (auto node : owner_graph.GetAllNodes()) {
    if (node->attr.api.compute_type != ge::ComputeType::kComputeConcat) {
      continue;
    }
    const vector<ascir::SizeExpr> &input_repeats = node->inputs[0].attr.repeats;
    const vector<ascir::SizeExpr> &output_repeats = node->outputs[0].attr.repeats;
    if (input_repeats.size() != output_repeats.size()) {
      ERROR_PRINT("Node [%s]'s output size mismatch with input, please check if graph is valid.", node->GetNamePtr());
      return -1;
    }
    uint32_t concat_dim{0U};
    for (uint32_t i = 0U; i < input_repeats.size(); ++i) {
      if (input_repeats[i] != output_repeats[i]) {
        concat_dim = i;
        break;
      }
    }

    // concat 的输出不需要刷
    std::set<ge::Node *> visited_nodes;
    std::queue<ge::NodePtr> output_path_nodes;
    output_path_nodes.emplace(node);
    while (!output_path_nodes.empty()) {
      auto &top = output_path_nodes.front();
      visited_nodes.emplace(top.get());
      for (const auto &out_node : top->GetOutDataNodes()) {
        output_path_nodes.emplace(out_node);
      }
      output_path_nodes.pop();
    }
    ascir::AxisId concat_axis_id = node->attr.sched.axis[concat_dim];
    ascir::Axis concat_axis = *(owner_graph.GetAllAxis().at(concat_axis_id));
    for (size_t i = 0UL; i < node->GetInDataNodesSize(); ++i) {
      ascir::Axis new_axis =
          owner_graph.CreateAxis(concat_axis.name + "_s_" + std::to_string(i),
                                 node->inputs[i].attr.repeats[concat_dim]);
      auto input_node = node->GetInDataNodes().at(i);
      ASCCOMMON_CHECK_NOTNULL(input_node);
      UpdateAxisByPath(owner_graph, input_node, visited_nodes, concat_axis, new_axis);
    }
  }
  return 0;
}

int32_t BroadcastConstToStore(ascir::ImplGraph &owner_graph) {
  for (auto node : owner_graph.GetAllNodes()) {
    if (!IsOps<Store>(node) || ! ge::ascir::AscTensorUtils::IsConstTensor(node->inputs[0])) {
      continue;
    }
    const auto const_node = ge::ascir::AscTensorUtils::GetOwner(node->inputs[0]);
    if (const_node == nullptr) {
      continue;
    }
    const std::string node_name = "scalar_broadcast_" + node->GetName();
    Broadcast scalar_broadcast(node_name.c_str());

    ge::AscNodePtr broadcast_node = owner_graph.AddNode(scalar_broadcast);
    if (broadcast_node == nullptr) {
      return -1;
    }
    ge::GraphUtils::RemoveEdge(const_node->GetOutDataAnchor(0), node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(broadcast_node->GetOutDataAnchor(0), node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(const_node->GetOutDataAnchor(0), broadcast_node->GetInDataAnchor(0));
    scalar_broadcast.attr.sched = node->attr.sched;
    scalar_broadcast.attr.api.compute_type = ge::ComputeType::kComputeBroadcast;
    scalar_broadcast.attr.api.type = ge::ApiType::kAPITypeCompute;
    scalar_broadcast.y.dtype = (ge::DataType)node->inputs[0].attr.dtype;
    *scalar_broadcast.y.axis = node->outputs[0].attr.axis;
    *scalar_broadcast.y.repeats = node->outputs[0].attr.repeats;
    *scalar_broadcast.y.strides = node->outputs[0].attr.strides;
  }
  return 0;
}

int32_t ScalarTo1DTensor(ascir::ImplGraph &owner_graph) {
  bool need_trans{false};
  for (auto node : owner_graph.GetAllNodes()) {
    if (IsNodeNeedAxis(*node) && node->attr.sched.axis.empty()) {
      need_trans = true;
      break;
    }
  }
  if (!need_trans) {
    return 0;
  }

  auto const_axis = owner_graph.CreateAxis("axis_1d", ge::ops::One);
  for (auto node : owner_graph.GetAllNodes()) {
    if (IsNodeNeedAxis(*node) && node->attr.sched.axis.empty()) {
      node->attr.sched.axis = {const_axis.id};
      for (auto output_attr : node->outputs()) {
        if (output_attr->attr.axis.empty()) {
          output_attr->attr.axis = {const_axis.id};
          output_attr->attr.repeats = {ge::ops::One};
          output_attr->attr.strides = {ge::ops::One};
        }
      }
    }
  }
  return 0;
}

int32_t ExpandDimsFor1dReduce(ascir::ImplGraph &owner_graph) {
  std::vector<ascir::AxisId> old_axis_ids;
  std::vector<ascir::AxisId> new_axis_ids;
  for (auto node : owner_graph.GetAllNodes()) {
    if (node->attr.api.compute_type == ge::ComputeType::kComputeReduce && node->attr.sched.axis.size() == 1U) {
      auto const_axis = owner_graph.CreateAxis("axis_1d", ge::ops::One);
      old_axis_ids = node->attr.sched.axis;
      new_axis_ids = {const_axis.id, node->attr.sched.axis[0]};
      break;
    }
  }
  if (new_axis_ids.empty()) {
    return 0;
  }

  for (auto node : owner_graph.GetAllNodes()) {
    if (!IsNodeNeedAxis(*node)) {
      continue;
    }
    auto cur_axis_ids = node->attr.sched.axis;
    if (!cur_axis_ids.empty() && cur_axis_ids != old_axis_ids) {
      LOG_PRINT("Axis id mismatches with reduce, cannot be modified.");
      return -1;
    }
    node->attr.sched.axis = new_axis_ids;
    for (auto output_attr : node->outputs()) {
      output_attr->attr.axis = new_axis_ids;
      if (output_attr->attr.strides.size() != 1 || output_attr->attr.repeats.size() != 1) {
        LOG_PRINT("Strides or repeats mismatches with reduce, cannot be modified.");
        return -1;
      }
      output_attr->attr.strides.insert(output_attr->attr.strides.begin(), output_attr->attr.repeats[0UL]);
      output_attr->attr.repeats.insert(output_attr->attr.repeats.begin(), ge::ops::One);
    }
  }

  return 0;
}

using PassFunc = std::function<int32_t(ascir::ImplGraph &owner_graph)>;

template <typename func = PassFunc, typename... PassFuncs>
int32_t RunPassImpl(ascir::ImplGraph &optimize_graph, PassFunc pass_func, PassFuncs... rest_func) {
  if (pass_func(optimize_graph) != 0) {
    return -1;
  }
  if constexpr (sizeof...(rest_func) > 0) {
    return RunPassImpl(optimize_graph, rest_func...);
  }
  return 0;
}

template <typename... PassFuncs>
int32_t RunPass(ascir::ImplGraph &optimize_graph, PassFuncs... funcs) {
  return RunPassImpl(optimize_graph, funcs...);
}

static void SetOutputMem(ge::AscTensor &output, int64_t tensor_id, ge::AllocType alloc_type,
                         ge::MemHardware hardware, ge::Position position) {
  output.attr.mem.tensor_id = tensor_id;
  output.attr.mem.alloc_type = alloc_type;
  output.attr.mem.hardware = hardware;
  output.attr.mem.position = position;
  output.attr.buf.id = ge::kIdNone;
  output.attr.que.id = ge::kIdNone;
}

bool IsTensorUsedByOtherUnit(const ge::AscNodePtr &node, const ge::AscTensor *output) {
  for (auto &input : output->anchor.GetPeerInDataAnchors()) {
    auto peer = std::dynamic_pointer_cast<ge::AscNode>(input->GetOwnerNode());
    if (node->attr.api.unit != peer->attr.api.unit) {
      return true;
    }
  }
  return false;
}

static void DataInferOutput(ascir::NodeView &node) {
  node->attr.api.compute_type = ge::ComputeType::kComputeInvalid;
}

static void WorkspaceInferOutput(ascir::NodeView &node) {
  node->attr.api.compute_type = ge::ComputeType::kComputeInvalid;
}

static void CastInferOutput(ascir::NodeView &node) {
  node->attr.api.compute_type = ge::ComputeType::kComputeElewise;
  auto attr_group = node->GetOpDesc()->GetOrCreateAttrsGroup<ge::ascir_op::Cast::AscCastNodeAttr>();
  if (attr_group != nullptr) {
    node->outputs[0].attr.dtype = attr_group->dst_type;
  }
  node->outputs[0].attr.axis = node->inputs[0].attr.axis;
  node->outputs[0].attr.repeats = node->inputs[0].attr.repeats;
  node->outputs[0].attr.strides = node->inputs[0].attr.strides;
}

static void ElemwiseUniaryInferOutput(ascir::NodeView &node) {
  node->attr.api.compute_type = ge::ComputeType::kComputeElewise;
  node->outputs[0].attr.dtype = (ge::DataType)node->inputs[0].attr.dtype;
  node->outputs[0].attr.axis = node->inputs[0].attr.axis;
  node->outputs[0].attr.repeats = node->inputs[0].attr.repeats;
  node->outputs[0].attr.strides = node->inputs[0].attr.strides;
}

static void ElemwiseBinaryInferOutput(ascir::NodeView &node) {
  node->attr.api.compute_type = ge::ComputeType::kComputeElewise;
  node->outputs[0].attr.dtype = (ge::DataType)node->inputs[0].attr.dtype;
  node->outputs[0].attr.axis = node->inputs[0].attr.axis;
  node->outputs[0].attr.repeats = node->inputs[0].attr.repeats;
  node->outputs[0].attr.strides = node->inputs[0].attr.strides;
}

static void ElemwiseTernaryInferOutput(ascir::NodeView &node) {
  const int32_t X3_INPUT_INDEX = 1;
  node->attr.api.compute_type = ge::ComputeType::kComputeElewise;
  node->outputs[0].attr.dtype = (ge::DataType)node->inputs[X3_INPUT_INDEX].attr.dtype;
  node->outputs[0].attr.axis = node->inputs[X3_INPUT_INDEX].attr.axis;
  node->outputs[0].attr.repeats = node->inputs[X3_INPUT_INDEX].attr.repeats;
  node->outputs[0].attr.strides = node->inputs[X3_INPUT_INDEX].attr.strides;
}

static void CompareSelectInferOutput(ascir::NodeView &node) {
  node->attr.api.compute_type = ge::ComputeType::kComputeElewise;
  node->outputs[0].attr.dtype = ge::DT_UINT8;
  node->outputs[0].attr.axis = node->inputs[0].attr.axis;
  node->outputs[0].attr.repeats = node->inputs[0].attr.repeats;
  node->outputs[0].attr.strides = node->inputs[0].attr.strides;
}

static void ReduceInferOutput(ascir::NodeView &node) {
  node->attr.api.compute_type = ge::ComputeType::kComputeReduce;
  node->outputs[0].attr.dtype = (ge::DataType)node->inputs[0].attr.dtype;
}

static void BroadcastInferOutput(ascir::NodeView &node) {
  node->attr.api.compute_type = ge::ComputeType::kComputeBroadcast;
  node->outputs[0].attr.dtype = (ge::DataType)node->inputs[0].attr.dtype;
}

static void ConcatInferOutput(ascir::NodeView &node) {
  node->attr.api.compute_type = ge::ComputeType::kComputeConcat;
  node->outputs[0].attr.dtype = (ge::DataType)node->inputs[0].attr.dtype;
}

static void LoadInferOutput(ascir::NodeView &node) {
  node->attr.api.compute_type = ge::ComputeType::kComputeLoad;
  node->outputs[0].attr.dtype = (ge::DataType)node->inputs[0].attr.dtype;
}

static void StoreInferOutput(ascir::NodeView &node) {
  node->attr.api.compute_type = ge::ComputeType::kComputeStore;
  node->outputs[0].attr.dtype = (ge::DataType)node->inputs[0].attr.dtype;
}

static const map<std::string, std::function<void(NodeView &)>> kInferFuncs = {
    {Workspace::Type, &WorkspaceInferOutput},
    {Data::Type, &DataInferOutput},
    {Constant::Type, &DataInferOutput},
    {Output::Type, &DataInferOutput},
    {IndexExpr::Type, &DataInferOutput},

    {Load::Type, &LoadInferOutput},
    {Store::Type, &StoreInferOutput},

    {Sum::Type, &ReduceInferOutput},
    {Max::Type, &ReduceInferOutput},
    {Mean::Type, &ReduceInferOutput},
    {Min::Type, &ReduceInferOutput},
    {Prod::Type, &ReduceInferOutput},

    {Broadcast::Type, &BroadcastInferOutput},

    {Cast::Type, &CastInferOutput},
    {Abs::Type, &ElemwiseUniaryInferOutput},
    {Neg::Type, &ElemwiseUniaryInferOutput},
    {Exp::Type, &ElemwiseUniaryInferOutput},
    {Sqrt::Type, &ElemwiseUniaryInferOutput},
    {Rsqrt::Type, &ElemwiseUniaryInferOutput},
    {Relu::Type, &ElemwiseUniaryInferOutput},
    {Reciprocal::Type, &ElemwiseUniaryInferOutput},
    {Erf::Type, &ElemwiseUniaryInferOutput},
    {Sign::Type, &ElemwiseUniaryInferOutput},
    {Tanh::Type, &ElemwiseUniaryInferOutput},
    {Isnan::Type, &ElemwiseUniaryInferOutput},
    {LogicalNot::Type, &ElemwiseUniaryInferOutput},
    {ZerosLike::Type, &ElemwiseUniaryInferOutput},

    {Add::Type, &ElemwiseBinaryInferOutput},
    {Sub::Type, &ElemwiseBinaryInferOutput},
    {Mul::Type, &ElemwiseBinaryInferOutput},
    {Div::Type, &ElemwiseBinaryInferOutput},
    {TrueDiv::Type, &ElemwiseBinaryInferOutput},
    {Minimum::Type, &ElemwiseBinaryInferOutput},
    {Maximum::Type, &ElemwiseBinaryInferOutput},
    {LogicalOr::Type, &ElemwiseBinaryInferOutput},
    {LogicalAnd::Type, &ElemwiseBinaryInferOutput},

    {Ge::Type, &CompareSelectInferOutput},
    {Eq::Type, &CompareSelectInferOutput},
    {Ne::Type, &CompareSelectInferOutput},
    {Gt::Type, &CompareSelectInferOutput},
    {Le::Type, &CompareSelectInferOutput},
    {Broadcast::Type, &BroadcastInferOutput},
    {Sigmoid::Type, &ElemwiseBinaryInferOutput},
    {Concat::Type, &ConcatInferOutput},

    {Where::Type, &ElemwiseTernaryInferOutput},
    {Select::Type, &ElemwiseTernaryInferOutput},
};

static void DataGetApiInfo(ascir::NodeView &node) {
  node->attr.api.type = ge::ApiType::kAPITypeBuffer;
  node->attr.api.unit = ge::ComputeUnit::kUnitNone;
}

static void VectorGetApiInfo(ascir::NodeView &node) {
  node->attr.api.type = ge::ApiType::kAPITypeCompute;
  node->attr.api.unit = ge::ComputeUnit::kUnitVector;
}

static void MteGetApiInfo(ascir::NodeView &node) {
  node->attr.api.type = ge::ApiType::kAPITypeCompute;
  node->attr.api.unit = ge::ComputeUnit::kUnitMTE2;
}
static const map<std::string, std::function<void(NodeView &)>> kGetApiInfoFuncs = {
    {Workspace::Type, &DataGetApiInfo},     // Workspace
    {Data::Type, &DataGetApiInfo},          // Data
    {Constant::Type, &DataGetApiInfo},      // Constant
    {IndexExpr::Type, &DataGetApiInfo},     // IndexExpr
    {Output::Type, &DataGetApiInfo},        // Output
    {Constant::Type, &DataGetApiInfo},      // Constant
    {Load::Type, &MteGetApiInfo},           // Load
    {Store::Type, &MteGetApiInfo},          // Store
    {Sum::Type, &VectorGetApiInfo},         // Sum
    {Max::Type, &VectorGetApiInfo},         // Max
    {Mean::Type, &VectorGetApiInfo},        // Mean
    {Min::Type, &VectorGetApiInfo},         // Min
    {Prod::Type, &VectorGetApiInfo},         // Prod
    {Cast::Type, &VectorGetApiInfo},        // Cast
    {Abs::Type, &VectorGetApiInfo},         // Abs
    {Exp::Type, &VectorGetApiInfo},         // Exp
    {Sqrt::Type, &VectorGetApiInfo},        // Sqrt
    {Rsqrt::Type, &VectorGetApiInfo},       // Rsqrt
    {Neg::Type, &VectorGetApiInfo},         // Neg
    {Relu::Type, &VectorGetApiInfo},        // Relu
    {Reciprocal::Type, &VectorGetApiInfo},  // Reciprocal
    {Erf::Type, &VectorGetApiInfo},         // Erf
    {Sign::Type, &VectorGetApiInfo},        // Sign
    {Tanh::Type, &VectorGetApiInfo},        // Tanh
    {Isnan::Type, &VectorGetApiInfo},       // Isnan
    {Broadcast::Type, &VectorGetApiInfo},   // Broadcast
    {Add::Type, &VectorGetApiInfo},         // Add
    {Sub::Type, &VectorGetApiInfo},         // Sub
    {Mul::Type, &VectorGetApiInfo},         // Mul
    {Div::Type, &VectorGetApiInfo},         // Div
    {TrueDiv::Type, &VectorGetApiInfo},     // TrueDiv
    {Minimum::Type, &VectorGetApiInfo},     // Minimum
    {Maximum::Type, &VectorGetApiInfo},     // Maximum
    {LogicalOr::Type, &VectorGetApiInfo},   // LogicalOr
    {LogicalNot::Type, &VectorGetApiInfo},  // LogicalNot
    {LogicalAnd::Type, &VectorGetApiInfo},  // LogicalAnd
    {Ge::Type, &VectorGetApiInfo},          // Ge
    {Ne::Type, &VectorGetApiInfo},          // Ne
    {Eq::Type, &VectorGetApiInfo},          // Eq
    {Gt::Type, &VectorGetApiInfo},          // Gt
    {Le::Type, &VectorGetApiInfo},          // Le
    {Broadcast::Type, &VectorGetApiInfo},   // Broadcast
    {Sigmoid::Type, &VectorGetApiInfo},     // Sigmoid
    {Concat::Type, &VectorGetApiInfo},      // Concat
    {Where::Type, &VectorGetApiInfo},       // Where
    {Select::Type, &VectorGetApiInfo},      // Select
    {ZerosLike::Type, &VectorGetApiInfo},   // ZerosLike
};
}  // namespace

Optimizer::Optimizer(const OptimizerOptions &options) {}

int32_t Optimizer::Optimize(ascir::HintGraph &graph, std::vector<ascir::ImplGraph> &optimize_graphs) {
  // 对dtype和stride的推导要放在原图上
  // 这样原图自身才是dtype和stirde连续的
  // 这一步本身不是优化而是图的完整性准备。
  int32_t ret = this->InferOutput(graph);
  if (ret != 0) {
    return ret;
  }

  ascir::ImplGraph optimize_graph(graph.GetName().c_str());
  optimize_graph.CopyFrom(graph);
  ascir::utils::DumpGraph(optimize_graph, "BeforeOptimize");
  ret = GraphPass(optimize_graph);
  if (ret != 0) {
    ERROR_PRINT("Run graph pass failed, graph:[%s].", optimize_graph.GetName().c_str());
    return ret;
  }
  auto compute_graph = ge::AscGraphUtils::GetComputeGraph(graph);
  ASCCOMMON_ASSERT_NOTNULL(compute_graph);
  compute_graph->TopologicalSorting();
  ascir::utils::DumpGraph(optimize_graph, "AfterRunPass");

  ret = this->GetApiInfo(graph, optimize_graph);
  if (ret != 0) {
    return ret;
  }

  ret = this->AutoScheduler(graph, optimize_graph, optimize_graphs);
  if (ret != 0) {
    return ret;
  }

  ret = this->SelectLoopAxis(graph, optimize_graphs);
  if (ret != 0) {
    return ret;
  }

  ret = this->BufQueAlloc(graph, optimize_graphs);
  if (ret != 0) {
    return ret;
  }
  ascir::utils::DumpImplGraphs(optimize_graphs, "AfterOptimize");
  return 0;
}

int32_t Optimizer::InferOutput(ascir::HintGraph &graph) {
  for (auto node : graph.GetAllNodes()) {
    auto it = kInferFuncs.find(node->GetType());
    ASCCOMMON_ASSERT_TRUE((it != kInferFuncs.end()), "InferOutput unsupported node type: [%s].", node->GetTypePtr());
    it->second(node);
  }

  return 0;
}

int32_t Optimizer::GetApiInfo(const ascir::HintGraph &graph, ascir::ImplGraph &optimize_graph) {
  for (auto node : optimize_graph.GetAllNodes()) {
    auto it = kGetApiInfoFuncs.find(node->GetType());
    ASCCOMMON_ASSERT_TRUE((it != kGetApiInfoFuncs.end()), "GetApiInfo unsupported node type: [%s].",
                          node->GetTypePtr());
    it->second(node);
  }
  return 0;
}

int32_t Optimizer::AutoScheduler(const ascir::HintGraph &graph, ascir::ImplGraph &optimizer_graph,
                                 std::vector<ascir::ImplGraph> &impl_graphs) {
  auto scheduler = autoschedule::AutoSchedule(optimizer_graph, impl_graphs);
  ASCCOMMON_CHK_STATUS_RET(scheduler.DoAutoSchedule(), "Failed to do schedule, graph:[%s].",
                           optimizer_graph.GetName().c_str());
  return 0;
}

int32_t Optimizer::SelectLoopAxis(const ascir::HintGraph &graph, std::vector<ascir::ImplGraph> &impl_graphs) {
  for (auto &impl_graph : impl_graphs) {
    for (auto node : impl_graph.GetAllNodes()) {
      node->attr.sched.loop_axis = ge::kIdNone;
      if (node->attr.api.type != ge::ApiType::kAPITypeCompute) {
        continue;
      }
      auto axis = node->attr.sched.axis;
      std::vector<int64_t> all_vectorized;
      for (auto output : node->outputs()) {
        all_vectorized.insert(all_vectorized.end(), output->attr.vectorized_axis.begin(),
                              output->attr.vectorized_axis.end());
      }
      std::for_each(all_vectorized.begin(), all_vectorized.end(), [&axis](auto vectorize_axis) {
        if (auto it = std::find(axis.begin(), axis.end(), vectorize_axis); it != axis.end()) {
          *it = ge::kIdNone;
        }
      });

      auto it = std::find_if(axis.rbegin(), axis.rend(), [](const auto &val) { return val != ge::kIdNone; });
      if (it != axis.rend()) {
        node->attr.sched.loop_axis = *it;
      }
      ASCCOMMON_ASSERT_TRUE((node->attr.sched.loop_axis != ge::kIdNone), "Can not find loop axis for node: [%s].",
                            node->GetNamePtr());
    }
  }

  return 0;
}

int32_t Optimizer::BufQueAlloc(const ascir::HintGraph &graph, ascir::ImplGraph &impl_graph) {
  int32_t tensor_id = 0;
  int32_t que_id = 0;
  int32_t buf_id = 0;

  for (auto node : impl_graph.GetAllNodes()) {
    if (IsOps<Data>(node) || IsOps<Store>(node)) {
      SetOutputMem(node->outputs[0], tensor_id++, ge::AllocType::kAllocTypeGlobal, ge::MemHardware::kMemHardwareGM,
                   ge::Position::kPositionGM);
      continue;
    }

    if (IsOps<Workspace>(node)) {
      SetOutputMem(node->outputs[0], node->inputs[0].attr.mem.tensor_id, ge::AllocType::kAllocTypeGlobal,
                   ge::MemHardware::kMemHardwareGM, ge::Position::kPositionGM);
      continue;
    }

    if (IsOps<Constant>(node) || IsOps<IndexExpr>(node)) {
      node->outputs[0].attr.mem.tensor_id = tensor_id++;
      continue;
    }

    for (auto output : node->outputs()) {
      output->attr.mem.tensor_id = tensor_id++;
      output->attr.mem.hardware = ge::MemHardware::kMemHardwareUB;

      // if tensor is used by other unit
      bool output_use_by_other_unit = IsTensorUsedByOtherUnit(node, output);
      if (node->attr.api.unit == ge::ComputeUnit::kUnitMTE2 && output_use_by_other_unit) {
        output->attr.mem.position = ge::Position::kPositionVecIn;
      } else if (node->attr.api.unit == ge::ComputeUnit::kUnitVector && output_use_by_other_unit) {
        output->attr.mem.position = ge::Position::kPositionVecOut;
      } else if (node->attr.api.unit == ge::ComputeUnit::kUnitVector && !output_use_by_other_unit) {
        output->attr.mem.position = ge::Position::kPositionVecCalc;
      }

      if (output_use_by_other_unit) {
        output->attr.que = {.id = output->attr.opt.reuse_id, .depth = 2, .buf_num = 2, .name = output->attr.que.name};
        output->attr.mem.alloc_type = ge::AllocType::kAllocTypeQueue;
        output->attr.buf.id = ge::kIdNone;
      } else {
        output->attr.que = {.id = ge::kIdNone, .depth = 1, .buf_num = 1, .name = output->attr.que.name};
        output->attr.mem.alloc_type = ge::AllocType::kAllocTypeBuffer;
        output->attr.buf.id = output->attr.opt.reuse_id;
      }

      // Currently, we don't support inplace/merge optimization
      output->attr.opt.ref_tensor = ge::kIdNone;
      output->attr.opt.merge_scope = ge::kIdNone;
    }
  }
  return 0;
}

int32_t Optimizer::BufQueAlloc(const ascir::HintGraph &graph, std::vector<ascir::ImplGraph> &optimize_graphs) {
  for (auto impl_graph : optimize_graphs) {
    this->BufQueAlloc(graph, impl_graph);
  }

  return 0;
}

int32_t Optimizer::GraphPass(ascir::ImplGraph &impl_graph) const {
  return RunPass(impl_graph, RemoveWorkspace, SplitConcatAxis, BroadcastConstToStore, ScalarTo1DTensor,
                 ExpandDimsFor1dReduce);
}