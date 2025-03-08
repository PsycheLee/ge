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
#include "fused_graph/fused_graph_unfolder.h"
#include "graph_utils.h"
#include "graph/ascend_ir/utils/asc_tensor_utils.h"
#include "graph/ascend_ir/utils/asc_graph_utils.h"
#include "task_generator/schedule_task_generator.h"
#include "buf_que_allocator.h"

using namespace ascir;
using namespace optimize;
using namespace ge::ascir_op;
using namespace ge::ops;

namespace {
constexpr char *const kAttrAscGraph = "ascgraph";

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

int32_t StoreLoadCancellation(ascir::ImplGraph &owner_graph) {
  for (auto node : owner_graph.GetAllNodes()) {
    if (!IsOps<Store>(node)) {
      continue;
    }
    ASCCOMMON_ASSERT_TRUE(node->GetOutDataNodesSize() == 1U, "There shouldn't be multiple outputs for the node [%s].",
                          node->GetNamePtr());
    auto store_out = node->GetOutDataNodes().at(0UL);
    ASCCOMMON_CHECK_NOTNULL(store_out);
    if (!IsOps<Load>(store_out)) {
      continue;
    }
    auto src_anchor = node->GetInDataAnchor(0)->GetPeerOutAnchor();
    ASCCOMMON_CHK_STATUS_RET(ge::GraphUtils::RemoveEdge(src_anchor, node->GetInDataAnchor(0)));
    for (auto &dst_anchor : store_out->GetOutDataAnchor(0)->GetPeerInDataAnchors()) {
      ASCCOMMON_CHK_STATUS_RET(ge::GraphUtils::RemoveEdge(store_out->GetOutDataAnchor(0), dst_anchor),
                               "Failed to remove edge between load and load's output node");
      ASCCOMMON_CHK_STATUS_RET(ge::GraphUtils::AddEdge(src_anchor, dst_anchor),
                               "Failed to add edge between store's input node and load's output node.");
    }
    auto owner_compute_graph = node->GetOwnerComputeGraph();
    ASCCOMMON_ASSERT_NOTNULL(owner_compute_graph);
    ASCCOMMON_CHK_STATUS_RET(owner_compute_graph->RemoveNode(node), "Failed to remove node [%s] from graph [%s].",
                             node->GetNamePtr(), owner_compute_graph->GetName().c_str());
    ASCCOMMON_CHK_STATUS_RET(owner_compute_graph->RemoveNode(store_out), "Failed to remove node [%s] from graph [%s].",
                             store_out->GetNamePtr(), owner_compute_graph->GetName().c_str());
  }
  return ASCCOMMON_SUC;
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

static void DataInferOutput(ascir::NodeView &node) {
  node->attr.api.compute_type = ge::ComputeType::kComputeInvalid;
}

static void WorkspaceInferOutput(ascir::NodeView &node) {
  node->attr.api.compute_type = ge::ComputeType::kComputeInvalid;
}

static void CastInferOutput(ascir::NodeView &node) {
  node->attr.api.compute_type = ge::ComputeType::kComputeElewise;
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

int32_t Optimizer::Optimize(const ge::ComputeGraphPtr &fused_graph, ge::AscGraph &hint_graph,
                            std::vector<::ascir::ScheduleResult> &schedule_results) {
  // deserialize  ascgraph on ascgraph node
  std::map<ge::Node *, ge::AscGraph> asc_backend_to_ascgraph;
  for (auto &node : fused_graph->GetDirectNodePtr()) {
    if (node->GetType() == kAscGraphNodeType) {
      std::string serialized_ascgraph;
      (void)ge::AttrUtils::GetStr(node->GetOpDescBarePtr(), kAttrAscGraph, serialized_ascgraph);
      std::string graph_name = node->GetName() + "_ascgraph";
      ge::AscGraph ascgraph(graph_name.c_str());
      ASCCOMMON_CHK_STATUS_RET(ge::AscGraphUtils::DeserializeFromBinary(serialized_ascgraph, ascgraph),
                               "DeserializeFromBinary failed, graph:[%s].", fused_graph->GetName().c_str());
      asc_backend_to_ascgraph.emplace(node, ascgraph);
    }
  }
  ASCCOMMON_ASSERT_TRUE(!asc_backend_to_ascgraph.empty(),
                        "The fused_graph [%s] is invalid, which has none AscBackend node.",
                        fused_graph->GetName().c_str());

  // If there is more than one Ascend backend on the fused graph, it is necessary to determine whether partial sub -
  // graphs can be merged based on the supported scenarios. If there are still more than one Ascend nodes after the
  // merging, it should be converted into multiple schedule groups.
  if (asc_backend_to_ascgraph.size() > 1UL) {
    ASCCOMMON_CHK_STATUS_RET(FusedGraphUnfolder::UnfoldFusedGraph(fused_graph, asc_backend_to_ascgraph, hint_graph));
  } else {
    hint_graph = asc_backend_to_ascgraph.begin()->second;
  }
  return Optimize(hint_graph, schedule_results);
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
  (void) graph;
  ScheduleResult schedule_result;
  schedule_result.schedule_groups.resize(1UL);
  schedule_result.schedule_groups[0].impl_graphs.emplace_back(impl_graph);
  ASCCOMMON_CHK_STATUS_RET(BufQueAllocator().AllocBufQue(schedule_result), "AllocBufQue failed");
  return ASCCOMMON_SUC;
}

int32_t Optimizer::BufQueAlloc(const ascir::HintGraph &graph, std::vector<ascir::ImplGraph> &optimize_graphs) {
  for (auto impl_graph : optimize_graphs) {
    ASCCOMMON_CHK_STATUS_RET(this->BufQueAlloc(graph, impl_graph), "AllocBufQue failed");
  }
  return ASCCOMMON_SUC;
}

int32_t Optimizer::GraphPass(ascir::ImplGraph &impl_graph) const {
  return RunPass(impl_graph, RemoveWorkspace, StoreLoadCancellation, BroadcastConstToStore, ScalarTo1DTensor);
}

int32_t Optimizer::Optimize(ascir::HintGraph &graph, std::vector<::ascir::ScheduleResult> &schedule_results) {
  // 对dtype和stride的推导要放在原图上
  // 这样原图自身才是dtype和stride连续的
  // 这一步本身不是优化而是图的完整性准备。
  ASCCOMMON_CHK_STATUS_RET(InferOutput(graph));
  ascir::ImplGraph optimize_graph(graph.GetName().c_str());
  optimize_graph.CopyFrom(graph);
  ascir::utils::DumpGraph(optimize_graph, "BeforeOptimize");
  ASCCOMMON_CHK_STATUS_RET(GraphPass(optimize_graph), "Run graph passes failed");
  ASCCOMMON_CHK_STATUS_RET(GetApiInfo(graph, optimize_graph), "GetApiInfo failed");
  auto compute_graph = ge::AscGraphUtils::GetComputeGraph(optimize_graph);
  ASCCOMMON_ASSERT_NOTNULL(compute_graph);
  ASCCOMMON_CHK_STATUS_RET(compute_graph->TopologicalSorting(), "TopologicalSorting failed");
  ascir::utils::DumpGraph(optimize_graph, "AfterRunPass");

  std::vector<ScheduleTask> schedule_tasks;
  ASCCOMMON_CHK_STATUS_RET(ScheduleTaskGenerator::GenerateTasks(optimize_graph, schedule_tasks),
                           "Generate tasks failed");
  for (size_t i = 0U; i < schedule_tasks.size(); ++i) {
    ::ascir::ScheduleResult schedule_result;
    ASCCOMMON_CHK_STATUS_RET(AutoScheduler(graph, schedule_tasks[i], schedule_result),
                             "AutoScheduler task[%zu] failed", i);
    LOG_PRINT("AutoScheduler task[%zu] end", i);
    schedule_results.emplace_back(schedule_result);
    ascir::utils::DumpScheduleResult(schedule_result, "AfterOptimize");
  }
  return ASCCOMMON_SUC;
}

int32_t Optimizer::AutoScheduler(HintGraph &hint_graph,
                                 ScheduleTask &schedule_task,
                                 ScheduleResult &schedule_result) {
  for (auto &grouped_graph : schedule_task.grouped_graphs) {
    ASCCOMMON_CHK_STATUS_RET(GetApiInfo(hint_graph, grouped_graph), "GetApiInfo failed");
    ascir::utils::DumpGraph(grouped_graph, "BeforeAutoScheduler");
    LOG_PRINT("AutoScheduler start: %s", grouped_graph.GetName().c_str());
    ScheduleGroup schedule_group;
    ASCCOMMON_CHK_STATUS_RET(AutoScheduler(hint_graph, grouped_graph, schedule_group.impl_graphs));
    LOG_PRINT("AutoScheduler end: %s, number of tiling cases = %zu",
              grouped_graph.GetName().c_str(),
              schedule_group.impl_graphs.size());
    ASCCOMMON_CHK_STATUS_RET(SelectLoopAxis(hint_graph, schedule_group.impl_graphs));
    LOG_PRINT("SelectLoopAxis end: %s", grouped_graph.GetName().c_str());
    schedule_result.schedule_groups.emplace_back(schedule_group);
  }
  ASCCOMMON_CHK_STATUS_RET(BufQueAllocator().AllocBufQue(schedule_result));
  LOG_PRINT("AllocBufQue end");
  return ASCCOMMON_SUC;
}