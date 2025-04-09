/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "optimize.h"
#include <queue>
#include "attr_utils.h"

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
#include "ascgraph_info_complete.h"
#include "schedule_utils.h"
#include "common_utils.h"
#include "node_utils.h"

using namespace ascir;
using namespace optimize;
using namespace ge::ascir_op;
using namespace ge::ops;

namespace {
const char *const kAttrAscGraph = "ascgraph";

Status RemoveWorkspace(ascir::ImplGraph &owner_graph) {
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
    auto store_in_anchor = store_node->GetInDataAnchor(0);
    GE_ASSERT_NOTNULL(store_in_anchor);
    auto src_anchor = store_in_anchor->GetPeerOutAnchor();
    ge::GraphUtils::RemoveEdge(src_anchor, store_in_anchor);
    for (auto &dst_anchor : load_node->GetOutDataAnchor(0)->GetPeerInDataAnchors()) {
      ge::GraphUtils::RemoveEdge(load_node->GetOutDataAnchor(0), dst_anchor);
      ge::GraphUtils::AddEdge(src_anchor, dst_anchor);
    }

    auto owner_compute_graph = node->GetOwnerComputeGraph();
    owner_compute_graph->RemoveNode(store_node);
    owner_compute_graph->RemoveNode(load_node);
    owner_compute_graph->RemoveNode(node);
  }
  return ge::SUCCESS;
}

Status StoreLoadCancellation(ascir::ImplGraph &owner_graph) {
  for (auto node : owner_graph.GetAllNodes()) {
    if (!IsOps<Store>(node)) {
      continue;
    }
    GE_ASSERT_TRUE(node->GetOutDataNodesSize() == 1U, "There shouldn't be multiple outputs for the node [%s].",
                   node->GetNamePtr());
    auto store_out = node->GetOutDataNodes().at(0UL);
    GE_CHECK_NOTNULL(store_out);
    if (!IsOps<Load>(store_out)) {
      continue;
    }
    auto src_anchor = node->GetInDataAnchor(0)->GetPeerOutAnchor();
    GE_CHK_STATUS_RET(ge::GraphUtils::RemoveEdge(src_anchor, node->GetInDataAnchor(0)));
    auto store_out_anchor = store_out->GetOutDataAnchor(0);
    GE_ASSERT_NOTNULL(store_out_anchor);
    for (auto &dst_anchor : store_out_anchor->GetPeerInDataAnchors()) {
      GE_CHK_STATUS_RET(ge::GraphUtils::RemoveEdge(store_out_anchor, dst_anchor),
                        "Failed to remove edge between load and load's output node");
      GE_CHK_STATUS_RET(ge::GraphUtils::AddEdge(src_anchor, dst_anchor),
                        "Failed to add edge between store's input node and load's output node.");
    }
    auto owner_compute_graph = node->GetOwnerComputeGraph();
    GE_ASSERT_NOTNULL(owner_compute_graph);
    GE_CHK_STATUS_RET(owner_compute_graph->RemoveNode(node), "Failed to remove node [%s] from graph [%s].",
                      node->GetNamePtr(), owner_compute_graph->GetName().c_str());
    GE_CHK_STATUS_RET(owner_compute_graph->RemoveNode(store_out), "Failed to remove node [%s] from graph [%s].",
                      store_out->GetNamePtr(), owner_compute_graph->GetName().c_str());
  }
  return ge::SUCCESS;
}

Status BroadcastConstToStore(ascir::ImplGraph &owner_graph) {
  for (auto node : owner_graph.GetAllNodes()) {
    if (!IsOps<Store>(node) || !ge::ascir::AscTensorUtils::IsConstTensor(node->inputs[0])) {
      continue;
    }
    const auto const_node = ge::ascir::AscTensorUtils::GetOwner(node->inputs[0]);
    if (const_node == nullptr) {
      continue;
    }
    const std::string node_name = "scalar_broadcast_" + node->GetName();
    Broadcast scalar_broadcast(node_name.c_str());

    ge::AscNodePtr broadcast_node = owner_graph.AddNode(scalar_broadcast);
    GE_ASSERT_NOTNULL(broadcast_node);
    ge::GraphUtils::RemoveEdge(const_node->GetOutDataAnchor(0), node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(broadcast_node->GetOutDataAnchor(0), node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(const_node->GetOutDataAnchor(0), broadcast_node->GetInDataAnchor(0));
    scalar_broadcast.attr.sched = node->attr.sched;
    scalar_broadcast.attr.api.compute_type = ge::ComputeType::kComputeBroadcast;
    scalar_broadcast.attr.api.type = ge::ApiType::kAPITypeCompute;
    scalar_broadcast.y.dtype = static_cast<ge::DataType>(node->inputs[0].attr.dtype);
    *scalar_broadcast.y.axis = node->outputs[0].attr.axis;
    *scalar_broadcast.y.repeats = node->outputs[0].attr.repeats;
    *scalar_broadcast.y.strides = node->outputs[0].attr.strides;
  }
  return ge::SUCCESS;
}

Status ScalarTo1DTensor(ascir::ImplGraph &owner_graph) {
  bool need_trans{false};
  for (auto node : owner_graph.GetAllNodes()) {
    if (!ScheduleUtils::IsBuffer(node) && node->attr.sched.axis.empty()) {
      need_trans = true;
      break;
    }
  }
  if (!need_trans) {
    return ge::SUCCESS;
  }

  auto const_axis = owner_graph.CreateAxis("axis_1d", ge::ops::One);
  for (auto node : owner_graph.GetAllNodes()) {
    if (!ScheduleUtils::IsBuffer(node) && node->attr.sched.axis.empty()) {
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
  return ge::SUCCESS;
}

/**
 *  brc_node(Broadcast)   input.repeats=(1,1,1), output.repeats=(1,1,3)
 *    |
 *  next_brc_node(Broadcast)  input.repeats=(1,1,3), output.repeats=(1,2,3)
 *
 *  brc_node_input_repeats = brc_node.input.repeats=(1,1,1)
 *  next_node_output_repeats = next_brc_node.output.repeats=(1,2,3)
 *
 *  The index of 1 and 2 are broadcast axes, this is continuous.
 */
Status IsContinuousBroadcastNode(const ge::AscNodePtr &brc_node, bool &is_find, ge::AscNodePtr &next_brc_node) {
  is_find = false;
  if (brc_node->GetOutDataNodesSize() != 1U && brc_node->GetInDataNodesSize() != 1UL) {
    GELOGD("Broadcast [%s] optimize only support 1 input and output, actually [%zu] and [%zu].", brc_node->GetNamePtr(),
           brc_node->GetInNodesSize(), brc_node->GetOutNodesSize());
    return ge::SUCCESS;
  }
  auto &brc_node_input_repeats = brc_node->inputs[0].attr.repeats;
  auto out_node = brc_node->GetOutDataNodes().at(0UL);
  GE_ASSERT_NOTNULL(out_node);
  if (!IsOps<Broadcast>(out_node) || brc_node_input_repeats.empty()) {
    GELOGD("The repeats size of Broadcast's input is %zu, next node is %s[%s]", brc_node_input_repeats.size(),
           out_node->GetTypePtr(), out_node->GetNamePtr());
    return ge::SUCCESS;
  }
  next_brc_node = std::dynamic_pointer_cast<ge::AscNode>(out_node);
  GE_ASSERT_NOTNULL(next_brc_node);
  GE_ASSERT_TRUE(next_brc_node->GetOutDataNodesSize() >= 1U,
                 "The output size of Broadcast node [%s] is 0, should >= 1.", next_brc_node->GetNamePtr());

  auto next_node_output_repeats = next_brc_node->outputs[0].attr.repeats;
  GE_ASSERT_EQ(brc_node_input_repeats.size(), next_node_output_repeats.size());

  std::vector<bool> brc_axes(brc_node_input_repeats.size(), false);
  for (size_t i = 0UL; i < brc_node_input_repeats.size(); i++) {
    brc_axes[i] = brc_node_input_repeats[i] != next_node_output_repeats[i];
    GELOGD("Nodes [%s] and [%s], brc axis: %zu", out_node->GetTypePtr(), out_node->GetNamePtr(), i);
  }

  std::optional<size_t> last_one_index;
  for (size_t i = 0UL; i < brc_axes.size(); ++i) {
    if (brc_axes[i]) {
      if (last_one_index.has_value() && i != *last_one_index + 1) {
        GELOGD("Nodes [%s] and [%s] have not continuous broadcast axes", brc_node->GetNamePtr(),
               next_brc_node->GetNamePtr());
        return ge::SUCCESS;
      }
      last_one_index = i;
    }
  }
  is_find = true;
  GELOGD("Nodes [%s] and [%s] have continuous broadcast axes.", brc_node->GetNamePtr(), next_brc_node->GetNamePtr());
  return ge::SUCCESS;
}

Status BroadcastCancellation(ascir::ImplGraph &owner_graph) {
  utils::DumpGraph(owner_graph, "BeforeBroadcastCancellation");
  for (auto node : owner_graph.GetAllNodes()) {
    GE_CHECK_NOTNULL(node);
    if (!IsOps<Broadcast>(node)) {
      continue;
    }
    GELOGD("Find Broadcast node [%s], start to find more continuous broadcast nodes ...", node->GetNamePtr());

    // Find more continuous Broadcast nodes.
    auto brc_node = node;
    std::vector<ge::AscNodePtr> continues_brc_nodes;
    continues_brc_nodes.push_back(node);
    while (brc_node != nullptr) {
      ge::AscNodePtr next_brc_node;
      bool is_find = false;
      GE_ASSERT_SUCCESS(IsContinuousBroadcastNode(brc_node, is_find, next_brc_node));
      if (!is_find) {
        break;
      }
      continues_brc_nodes.push_back(next_brc_node);
      brc_node = next_brc_node;
    }

    // If only 1 broadcast node, continue.
    if (continues_brc_nodes.size() == 1UL) {
      continue;
    }
    auto last_brc_node = continues_brc_nodes[continues_brc_nodes.size() - 1UL];
    // Modify last Broadcast input by first Broadcast input.
    last_brc_node->inputs[0].attr = node->inputs[0].attr;

    // Relink first Broadcast input to last Broadcast input
    GE_CHECK_NOTNULL(node->GetInDataAnchor(0));
    auto pre_node_out_anchor = node->GetInDataAnchor(0)->GetPeerOutAnchor();
    GE_ASSERT_NOTNULL(pre_node_out_anchor);
    auto last_brc_node_in_anchor = last_brc_node->GetInDataAnchor(0);
    GE_CHECK_NOTNULL(last_brc_node_in_anchor);
    auto last_pre_node_out_anchor = last_brc_node_in_anchor->GetPeerOutAnchor();
    GE_CHECK_NOTNULL(last_pre_node_out_anchor);

    GE_ASSERT_GRAPH_SUCCESS(
        ge::GraphUtils::ReplaceEdgeSrc(last_pre_node_out_anchor, last_brc_node_in_anchor, pre_node_out_anchor));

    // Keep last Broadcast, Remove else.
    for (size_t i = 0UL; i < continues_brc_nodes.size() - 1UL; i++) {
      ge::NodeUtils::UnlinkAll(*continues_brc_nodes[i]);
      GE_CHECK_NOTNULL(continues_brc_nodes[i]->GetOwnerComputeGraph());
      ge::GraphUtils::RemoveNodeWithoutRelink(continues_brc_nodes[i]->GetOwnerComputeGraph(), continues_brc_nodes[i]);
    }
  }
  utils::DumpGraph(owner_graph, "AfterBroadcastCancellation");
  return ge::SUCCESS;
}

Status GetContinuousZeroStrideAxes(ge::AscGraph &impl_graph, std::set<int64_t> &all_zero_strides_ids) {
  std::set<int64_t> real_non_continuous_ids;
  for (const auto &node : impl_graph.GetAllNodes()) {
    if (ScheduleUtils::IsBuffer(node)) {
      continue;
    }
    if (ScheduleUtils::IsReduce(node)) {
      const std::vector<ge::Expression> &src_strides = node->inputs[0].attr.strides;
      const std::vector<ge::Expression> &dst_strides = node->outputs[0].attr.strides;
      auto &axis = node->outputs[0].attr.axis;
      GE_ASSERT_TRUE(src_strides.size() == axis.size(),
                     "Node [%s]'s input strides size [%zu] mismatch with axis size:[%zu].", node->GetNamePtr(),
                     src_strides.size(), axis.size());
      GE_ASSERT_TRUE(dst_strides.size() == axis.size(),
                     "Node [%s]'s output strides size [%zu] mismatch with axis size:[%zu].", node->GetNamePtr(),
                     dst_strides.size(), axis.size());
      for (size_t i = 0UL; i < src_strides.size(); ++i) {
        if (src_strides[i] != dst_strides[i] && dst_strides[i] == 0) {
          real_non_continuous_ids.insert(axis[i]);
        }
      }
      continue;
    }
    if (ScheduleUtils::IsBroadcast(node)) {
      const std::vector<ge::Expression> &src_strides = node->inputs[0].attr.strides;
      const std::vector<ge::Expression> &dst_strides = node->outputs[0].attr.strides;
      auto &axis = node->outputs[0].attr.axis;
      GE_ASSERT_TRUE(src_strides.size() == axis.size(),
                     "Node [%s]'s input strides size [%zu] mismatch with axis size:[%zu].", node->GetNamePtr(),
                     src_strides.size(), axis.size());
      GE_ASSERT_TRUE(dst_strides.size() == axis.size(),
                     "Node [%s]'s output strides size [%zu] mismatch with axis size:[%zu].", node->GetNamePtr(),
                     dst_strides.size(), axis.size());
      for (size_t i = 0UL; i < src_strides.size(); ++i) {
        if (src_strides[i] != dst_strides[i] && src_strides[i] == 0) {
          real_non_continuous_ids.insert(axis[i]);
        }
      }
      continue;
    }
    for (const auto &output : node->outputs()) {
      const auto &axis = output->attr.axis;
      const auto &strides = output->attr.strides;
      GE_ASSERT_TRUE(axis.size() == strides.size());
      for (size_t i = 0UL; i < axis.size(); ++i) {
        if (strides[i] == ge::sym::kSymbolZero) {
          all_zero_strides_ids.emplace(axis[i]);
        }
      }
    }
  }

  for (int64_t real_non_continuous_id : real_non_continuous_ids) {
    all_zero_strides_ids.erase(real_non_continuous_id);
  }
  return ge::SUCCESS;
}

using PassFunc = std::function<int32_t(ascir::ImplGraph &owner_graph)>;

template <typename func = PassFunc, typename... PassFuncs>
Status RunPassImpl(ascir::ImplGraph &optimize_graph, PassFunc pass_func, PassFuncs... rest_func) {
  GE_CHK_STATUS_RET(pass_func(optimize_graph));
  if constexpr (sizeof...(rest_func) > 0) {
    return RunPassImpl(optimize_graph, rest_func...);
  }
  return ge::SUCCESS;
}

template <typename... PassFuncs>
Status RunPass(ascir::ImplGraph &optimize_graph, PassFuncs... funcs) {
  return RunPassImpl(optimize_graph, funcs...);
}

}  // namespace

Optimizer::Optimizer(const OptimizerOptions &options) {
  (void)options;
}

Status Optimizer::Optimize(const ge::ComputeGraphPtr &fused_graph, ge::AscGraph &hint_graph,
                           std::vector<::ascir::ScheduleResult> &schedule_results) {
  GELOGI("Fused graph optimize in, graph_name:[%s].", fused_graph->GetName().c_str());
  // deserialize ascgraph on ascgraph node
  std::map<ge::Node *, ge::AscGraph> asc_backend_to_ascgraph;
  for (auto &node : fused_graph->GetDirectNodePtr()) {
    if (node->GetType() == kAscGraphNodeType) {
      std::string serialized_ascgraph;
      (void)ge::AttrUtils::GetStr(node->GetOpDescBarePtr(), kAttrAscGraph, serialized_ascgraph);
      std::string graph_name = node->GetName() + "_ascgraph";
      ge::AscGraph ascgraph(graph_name.c_str());
      GE_CHK_STATUS_RET(ge::AscGraphUtils::DeserializeFromReadable(serialized_ascgraph, ascgraph),
                        "DeserializeFromBinary failed, graph:[%s].", fused_graph->GetName().c_str());
      ScheduleUtils::SetAscGraphType(ascgraph, ge::AscGraphType::kImplGraph);
      ascir::utils::DumpGraph(ascgraph, "AfterDeserialize");
      asc_backend_to_ascgraph.emplace(node, ascgraph);
    }
  }
  GE_ASSERT_TRUE(!asc_backend_to_ascgraph.empty(), "The fused graph [%s] is invalid, which has none AscBackend node.",
                 fused_graph->GetName().c_str());

  // If there is more than one Ascend backend on the fused graph, it is necessary to determine whether partial sub -
  // graphs can be merged based on the supported scenarios. If there are still more than one Ascend nodes after the
  // merging, it should be converted into multiple schedule groups.
  if (asc_backend_to_ascgraph.size() > 1UL) {
    GE_CHK_STATUS_RET(FusedGraphUnfolder::UnfoldFusedGraph(fused_graph, asc_backend_to_ascgraph, hint_graph),
                      "Failed to unfold graph[%s].", fused_graph->GetName().c_str());
  } else {
    hint_graph = asc_backend_to_ascgraph.begin()->second;
  }
  return Optimize(hint_graph, schedule_results);
}

Status Optimizer::AutoScheduler(const ascir::HintGraph &graph, ascir::ImplGraph &optimizer_graph,
                                std::vector<ascir::ImplGraph> &impl_graphs) const {
  (void)graph;
  auto scheduler = autoschedule::AutoSchedule(optimizer_graph, impl_graphs);
  GE_CHK_STATUS_RET(scheduler.DoAutoSchedule(), "Failed to do schedule, graph:[%s].",
                    optimizer_graph.GetName().c_str());
  return 0;
}

void FindNotLoopAxis(const ascir::NodeView& node, ascir::ImplGraph& impl_graph,
                     std::vector<int64_t> &not_loop_axis, bool hasReduce) {
  for (auto output : node->outputs()) {
    not_loop_axis.insert(not_loop_axis.end(), output->attr.vectorized_axis.begin(),
                         output->attr.vectorized_axis.end());
  }
  if (!hasReduce) {
    return;
  }
  // find reduce axis of input
  for (auto input : node->inputs()) {
    for (size_t i = 0; i < input->attr.repeats.size(); i++) {
      if (input->attr.repeats[i] != 1 || input->attr.strides[i] != 0) {
        continue;
      }
      auto r = impl_graph.FindAxis(input->attr.axis[i]);
      if (r != nullptr && (r->type == ascir::Axis::Type::kAxisTypeBlockOuter ||
                           r->type == ascir::Axis::Type::kAxisTypeBlockInner)) {
        continue;
      }
      // if current node is broadcast, ignore
      bool isbrc = false;
      for (auto output : node->outputs()) {
        for (size_t j = 0; j < output->attr.repeats.size(); j++) {
          if (output->attr.axis[j] == input->attr.axis[i] &&
              (output->attr.repeats[j] != 1 || output->attr.strides[j] != 0)) {
            isbrc = true;
            break;
          }
        }
        if (isbrc) {
          break;
        }
      }
      if (!isbrc) {
        not_loop_axis.push_back(input->attr.axis[i]);
      }
    }
  }
}

Status Optimizer::SelectLoopAxis(const ascir::HintGraph &graph, std::vector<ascir::ImplGraph> &impl_graphs) {
  (void)graph;
  for (auto &impl_graph : impl_graphs) {
    bool hasReduce = false;
    for (auto node : impl_graph.GetAllNodes()) {
      node->attr.sched.loop_axis = ge::kIdNone;
      if (node->attr.api.type != ge::ApiType::kAPITypeCompute) {
        continue;
      }
      if (ScheduleUtils::IsReduce(node)) {
        hasReduce = true;
      }
      auto axis = node->attr.sched.axis;
      std::vector<int64_t> not_loop_axis;
      FindNotLoopAxis(node, impl_graph, not_loop_axis, hasReduce);
      for (auto& s : axis) {
        if (auto it = std::find(not_loop_axis.begin(), not_loop_axis.end(), s); it != not_loop_axis.end()) {
          s = ge::kIdNone;
          continue;
        }
        auto r = impl_graph.FindAxis(s);
        if (r != nullptr && r->type == ascir::Axis::Type::kAxisTypeMerged) {
          for (auto c : r->from) {
            if (auto it = std::find(not_loop_axis.begin(), not_loop_axis.end(), c); it != not_loop_axis.end()) {
              s = ge::kIdNone;
              break;
            }
          }
        }
      }

      auto it = std::find_if(axis.rbegin(), axis.rend(), [](const auto &val) { return val != ge::kIdNone; });
      if (it != axis.rend()) {
        node->attr.sched.loop_axis = *it;
      }
      GE_ASSERT_TRUE((node->attr.sched.loop_axis != ge::kIdNone), "Can not find loop axis for node: [%s].",
                     node->GetNamePtr());
    }
  }

  return 0;
}

Status Optimizer::BufQueAlloc(const ascir::HintGraph &graph, ascir::ImplGraph &impl_graph) const {
  (void)graph;
  ScheduleResult schedule_result;
  schedule_result.schedule_groups.resize(1UL);
  schedule_result.schedule_groups[0].impl_graphs.emplace_back(impl_graph);
  GE_CHK_STATUS_RET(BufQueAllocator().AllocBufQue(schedule_result), "AllocBufQue failed");
  return ge::SUCCESS;
}

Status Optimizer::BufQueAlloc(const ascir::HintGraph &graph, std::vector<ascir::ImplGraph> &impl_graphs) {
  for (auto &impl_graph : impl_graphs) {
    GE_CHK_STATUS_RET(this->BufQueAlloc(graph, impl_graph), "AllocBufQue failed");
  }
  return ge::SUCCESS;
}

Status Optimizer::GraphPass(ascir::ImplGraph &impl_graph) const {
  return RunPass(impl_graph, RemoveWorkspace, StoreLoadCancellation, BroadcastConstToStore, ScalarTo1DTensor,
                 BroadcastCancellation);
}

Status Optimizer::Optimize(ascir::HintGraph &graph, std::vector<::ascir::ScheduleResult> &schedule_results) {
  ScheduleUtils::NormalizeAxisIds(graph);
  ScheduleUtils::SetAscGraphType(graph, ge::AscGraphType::kImplGraph);
  auto owner_graph = ge::AscGraphUtils::GetComputeGraph(graph);
  GE_ASSERT_NOTNULL(owner_graph);
  owner_graph->SetName(ascgen_utils::GenValidName(graph.GetName()));
  ascir::utils::DumpPyCode(graph);
  // 对dtype和stride的推导要放在原图上
  // 这样原图自身才是dtype和stride连续的
  // 这一步本身不是优化而是图的完整性准备。
  GE_CHK_STATUS_RET(AscGraphInfoComplete::CompleteSizeVar(graph), "CompleteSizeVar failed.");
  GE_CHK_STATUS_RET(AscGraphInfoComplete::CompleteApiInfo(graph), "CompleteApiInfo failed");
  ascir::ImplGraph optimize_graph(graph.GetName().c_str());
  optimize_graph.CopyFrom(graph);
  ascir::utils::DumpGraph(optimize_graph, "BeforeOptimize");
  GE_CHK_STATUS_RET(GraphPass(optimize_graph), "Run graph passes failed");
  GE_CHK_STATUS_RET(AscGraphInfoComplete::CompleteApiInfo(optimize_graph), "CompleteApiInfo failed");
  GE_ASSERT_GRAPH_SUCCESS(ScheduleUtils::TopologicalSorting(optimize_graph));
  // 前端如果给全局非brc/reduce的轴stride设置为了0，需要改成连续
  GE_ASSERT_SUCCESS(ChangeZeroStrideAxesContinuous(optimize_graph));
  ascir::utils::DumpGraph(optimize_graph, "AfterRunPass");

  std::vector<ScheduleTask> schedule_tasks;
  GE_CHK_STATUS_RET(ScheduleTaskGenerator::GenerateTasks(optimize_graph, schedule_tasks), "Generate tasks failed");
  for (size_t i = 0U; i < schedule_tasks.size(); ++i) {
    ::ascir::ScheduleResult schedule_result;
    GE_CHK_STATUS_RET(AutoScheduler(graph, schedule_tasks[i], schedule_result), "AutoScheduler task[%zu] failed", i);
    GELOGI("AutoScheduler task[%zu] end", i);
    schedule_results.emplace_back(schedule_result);
    ascir::utils::DumpScheduleResult(schedule_result, "AfterOptimize");
  }
  return ge::SUCCESS;
}

Status Optimizer::ChangeZeroStrideAxesContinuous(ge::AscGraph &impl_graph) const {
  std::set<int64_t> all_zero_strides_ids;
  GE_ASSERT_SUCCESS(GetContinuousZeroStrideAxes(impl_graph, all_zero_strides_ids));
  if (all_zero_strides_ids.empty()) {
    return ge::SUCCESS;
  }
  for (const auto &node : impl_graph.GetAllNodes()) {
    if (ScheduleUtils::IsBuffer(node)) {
      continue;
    }
    for (const auto &output : node->outputs()) {
      const auto &axis = output->attr.axis;
      auto &strides = output->attr.strides;
      const auto &repeats = output->attr.repeats;
      GE_ASSERT_TRUE(axis.size() == strides.size());
      GE_ASSERT_TRUE(axis.size() == repeats.size());

      for (auto it = all_zero_strides_ids.rbegin(); it != all_zero_strides_ids.rend(); ++it) {
        auto iter = std::find(axis.begin(), axis.end(), *it);
        if (iter == axis.end()) {
          continue;
        }
        size_t cur_idx = static_cast<size_t>(iter - axis.begin());
        if (cur_idx == axis.size() - 1UL) {
          strides[cur_idx] = ge::sym::kSymbolOne;
        } else {
          strides[cur_idx] = repeats[cur_idx + 1UL] * strides[cur_idx + 1UL];
        }
      }
    }
  }
  return ge::SUCCESS;
}

Status Optimizer::AutoScheduler(HintGraph &hint_graph, ScheduleTask &schedule_task, ScheduleResult &schedule_result) {
  for (auto &grouped_graph : schedule_task.grouped_graphs) {
    GE_CHK_STATUS_RET(AscGraphInfoComplete::CompleteApiInfo(grouped_graph), "CompleteApiInfo failed");
    ascir::utils::DumpGraph(grouped_graph, "BeforeAutoScheduler");
    GELOGI("AutoScheduler start: %s", grouped_graph.GetName().c_str());
    ScheduleGroup schedule_group;
    GE_CHK_STATUS_RET(AutoScheduler(hint_graph, grouped_graph, schedule_group.impl_graphs));
    GELOGI("AutoScheduler end: %s, number of tiling cases = %zu", grouped_graph.GetName().c_str(),
           schedule_group.impl_graphs.size());
    GE_CHK_STATUS_RET(SelectLoopAxis(hint_graph, schedule_group.impl_graphs));
    GELOGI("SelectLoopAxis end: %s", grouped_graph.GetName().c_str());
    schedule_result.schedule_groups.emplace_back(schedule_group);
  }
  GE_CHK_STATUS_RET(BufQueAllocator().AllocBufQue(schedule_result));
  GELOGI("AllocBufQue end");
  return ge::SUCCESS;
}