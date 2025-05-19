/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "broadcast_backward_pass.h"
#include "ge_common/ge_api_error_codes.h"
#include "post_process/post_process_util.h"
#include "post_process/scheduler_adapter/adaption_complete_node_attrs.h"

namespace ge {
namespace {
Status GetSingleNextNode(NodePtr &node, NodePtr &peer_in_node) {
  std::vector<NodePtr> peer_in_nodes;
  GE_ASSERT_SUCCESS(asc_adapt::GetPeerInNodes(node, peer_in_nodes, 0));

  // 认为每个节点只有一个输出节点
  if (peer_in_nodes.size() != 1U) {
    GELOGI("node:%s(%s) has %zu peer out nodes", node->GetName().c_str(), node->GetType().c_str(),
           peer_in_nodes.size());
    return FAILED;
  }
  peer_in_node = peer_in_nodes.at(0);
  return SUCCESS;
}

bool IsSingleInAndOutNode(const NodePtr &node) {
  // 判断单输入单输出
  auto in_data_anchor_size = node->GetAllInDataAnchorsSize();
  auto out_data_anchor_size = node->GetAllOutDataAnchorsSize();
  if (in_data_anchor_size != 1U || out_data_anchor_size != 1U) {
    return false;
  }
  // 判断输出单引用
  std::vector<NodePtr> peer_in_nodes;
  GE_ASSERT_SUCCESS(asc_adapt::GetPeerInNodes(node, peer_in_nodes, 0));
  return peer_in_nodes.size() == 1U;
}

bool IsNextViewOp(const NodePtr &cur_node, const NodePtr &next_node) {
  // 通过判断当前节点的输出信息和下一节点的输出信息是否一致，判断下一节点是否是View类算子
  AscTensorAttr *cur_output_attr;
  GE_ASSERT_SUCCESS(asc_adapt::GetOutputTensorAttr(cur_node, cur_output_attr));
  AscTensorAttr *next_output_attr;
  GE_ASSERT_SUCCESS(asc_adapt::GetOutputTensorAttr(next_node, next_output_attr));
  if ((cur_output_attr->axis != next_output_attr->axis) || (cur_output_attr->repeats != next_output_attr->repeats) ||
      (cur_output_attr->strides != next_output_attr->strides)) {
    return true;
  }
  const auto cur_opdesc = cur_node->GetOpDesc();
  GE_ASSERT_NOTNULL(cur_opdesc);
  const auto cur_attr = cur_opdesc->GetOrCreateAttrsGroup<AscNodeAttr>();
  GE_ASSERT_NOTNULL(cur_attr);

  const auto next_opdesc = next_node->GetOpDesc();
  GE_ASSERT_NOTNULL(next_opdesc);
  const auto next_attr = next_opdesc->GetOrCreateAttrsGroup<AscNodeAttr>();
  GE_ASSERT_NOTNULL(next_attr);
  if (cur_attr->sched.axis != next_attr->sched.axis) {
    return true;
  }
  return false;
}

bool CanBackward(const NodePtr &cur_node, const NodePtr &next_node) {
  if (next_node->GetType() == kStoreType) {
    // 当前节点是Store节点时不在后移
    return false;
  }
  if (IsNextViewOp(cur_node, next_node)) {
    // 下一节点是View类算子时不在后移
    return false;
  }
  return IsSingleInAndOutNode(next_node);
}

template <typename Predicate>
Status CollectNodes(NodePtr &cur_node, NodePtr &next_node, std::vector<NodePtr> &nodes, std::vector<int64_t> &topo_list,
                    Predicate condition) {
  while (condition(cur_node, next_node)) {
    nodes.push_back(next_node);
    const auto &op_desc = next_node->GetOpDesc();
    GE_ASSERT_NOTNULL(op_desc);
    topo_list.push_back(op_desc->GetId());
    cur_node = next_node;
    GE_ASSERT_SUCCESS(GetSingleNextNode(cur_node, next_node));
  }
  return SUCCESS;
}

/**
 * 节点调序逻辑：
 * step1：断开Broadcast之前节点和Broadcast边，断开Broadcast节点及之后Compute节点边，断开可后移Compute节点和不可后移节点之间的边
 * step2：链接Broadcast之前节点和可后移Compute节点，链接可后移Compute节点和Broadcast节点，链接Broadcast节点和不可后移节点
 * *
 * @param compute_nodes 可以支持Broadcast后移的计算节点列表
 * @param bro_nodes broadcast节点列表
 * @return SUCCESS/FAILED
 */
Status ReorderBroadcasts(std::vector<NodePtr> &compute_nodes, std::vector<NodePtr> &bro_nodes) {
  auto before_bro_out_anchor = bro_nodes.front()->GetInDataAnchor(0)->GetPeerOutAnchor();
  auto bro_in_anchor = bro_nodes.front()->GetInDataAnchor(0);
  auto bro_out_anchor = bro_nodes.back()->GetOutDataAnchor(0);
  auto after_comp_in_anchor = compute_nodes.back()->GetOutDataAnchor(0)->GetPeerInDataAnchors().at(0);
  auto comp_in_anchor = compute_nodes.front()->GetInDataAnchor(0);
  auto comp_out_anchor = compute_nodes.back()->GetOutDataAnchor(0);

  GE_ASSERT_GRAPH_SUCCESS(GraphUtils::RemoveEdge(before_bro_out_anchor, bro_in_anchor));
  GE_ASSERT_GRAPH_SUCCESS(GraphUtils::RemoveEdge(bro_out_anchor, comp_in_anchor));
  GE_ASSERT_GRAPH_SUCCESS(GraphUtils::RemoveEdge(comp_out_anchor, after_comp_in_anchor));

  GE_ASSERT_GRAPH_SUCCESS(GraphUtils::AddEdge(before_bro_out_anchor, comp_in_anchor));
  GE_ASSERT_GRAPH_SUCCESS(GraphUtils::AddEdge(comp_out_anchor, bro_in_anchor));
  GE_ASSERT_GRAPH_SUCCESS(GraphUtils::AddEdge(bro_out_anchor, after_comp_in_anchor));
  return SUCCESS;
}

/**
 * topo id更新逻辑：先记录当前从第一个Broadcast节点到后移节点之间的topo序列表
 * 例如：Load（id0)->Broadcast（id1）->Broadcast（id2）->Abs（id3）->Exp（id4）->Store(id5)
 * step1 调序变更位置:
 *      Load（id0)->Abs（id3）->Exp（id4）->Broadcast（id1）->Broadcast（id2）->Store(id5)
 * step2 按顺序先更新可后移计算节点再更新Broadcast节点的topo id：
 *      Load（id0)->Abs（id1）->Exp（id2）->Broadcast（id3）->Broadcast（id4）->Store(id5)
 * @param compute_nodes 可以支持Broadcast后移的计算节点列表
 * @param bro_nodes broadcast节点列表
 * @param topo_list 之前记录的topo序列表
 * @return 如果处理成功返回SUCCESS；否则返回相应的错误码
 */
Status UpdateTopoId(std::vector<NodePtr> &compute_nodes, std::vector<NodePtr> &bro_nodes,
                    const std::vector<int64_t> &topo_list) {
  size_t index = 0;
  for (const auto &comp_node : compute_nodes) {
    const auto &op_desc = comp_node->GetOpDesc();
    GE_ASSERT_NOTNULL(op_desc);
    GE_ASSERT_TRUE(index < topo_list.size(), "index:%zu is over topo list size:%zu", index, topo_list.size());
    op_desc->SetId(topo_list.at(index));
    index++;
  }
  for (const auto &bro_node : bro_nodes) {
    const auto &op_desc = bro_node->GetOpDesc();
    GE_ASSERT_NOTNULL(op_desc);
    GE_ASSERT_TRUE(index < topo_list.size(), "index:%zu is over topo list size:%zu", index, topo_list.size());
    op_desc->SetId(topo_list.at(index));
    index++;
  }
  return SUCCESS;
}

Status UpdateComputeNodesAscTensorAttr(std::vector<NodePtr> &bro_nodes, std::vector<NodePtr> &compute_nodes,
                                       const NodePtr &pre_bro_node) {
  AscTensorAttr *pre_bro_output_attr = nullptr;
  GE_ASSERT_SUCCESS(asc_adapt::GetOutputTensorAttr(pre_bro_node, pre_bro_output_attr));

  AscTensorAttr *last_bro_output_attr = nullptr;
  GE_ASSERT_SUCCESS(asc_adapt::GetOutputTensorAttr(bro_nodes.back(), last_bro_output_attr));

  std::vector<size_t> bro_axis_idx;  // 存储Broadcast轴信息
  auto pre_bro_axis = pre_bro_output_attr->axis;
  auto pre_bro_repeats = pre_bro_output_attr->repeats;
  auto pre_bro_strides = pre_bro_output_attr->strides;
  auto last_bro_repeats = last_bro_output_attr->repeats;

  for (auto index = 0U; index < pre_bro_repeats.size(); index++) {
    if ((pre_bro_repeats[index] == kSymbolOne) && (pre_bro_strides[index] == kSymbolZero)) {
      if (last_bro_repeats[index] == kSymbolOne) {
        continue;
      }
      bro_axis_idx.push_back(index);
    }
  }
  GELOGD("broadcast axis id:%s.", AutofuseUtils::VectorToStr(bro_axis_idx).c_str());

  for (const auto &compute_node : compute_nodes) {
    // 更新输出描述
    AscTensorAttr *compute_output_attr = nullptr;
    GE_ASSERT_SUCCESS(asc_adapt::GetOutputTensorAttr(compute_node, compute_output_attr));
    compute_output_attr->axis = pre_bro_axis;        // axis使用Broadcast前驱节点
    compute_output_attr->repeats = pre_bro_repeats;  // repeats使用Broadcast前驱节点

    // strides需要重新计算，不可使用前驱节点（Slice场景load不连续，计算节点应为连续)
    GE_ASSERT_SUCCESS(asc_adapt::CalculateStrides(compute_output_attr, bro_axis_idx));
  }
  return SUCCESS;
}

Status UpdateBroadcastNodesDataType(vector<NodePtr> &bro_nodes, const NodePtr &last_comp_node) {
  const auto last_comp_opdesc = last_comp_node->GetOpDesc();
  GE_ASSERT_NOTNULL(last_comp_opdesc);
  const auto comp_output_tensor_desc = last_comp_opdesc->MutableOutputDesc(0);
  GE_ASSERT_NOTNULL(comp_output_tensor_desc);
  auto last_comp_dtype = comp_output_tensor_desc->GetDataType();
  for (const auto &bro_node : bro_nodes) {
    // 更新每个Broadcast节点的DataType
    const auto bro_opdesc = bro_node->GetOpDesc();
    GE_ASSERT_NOTNULL(bro_opdesc);
    const auto bro_output_tensor_desc = bro_opdesc->MutableOutputDesc(0);
    GE_ASSERT_NOTNULL(bro_output_tensor_desc);
    bro_output_tensor_desc->SetDataType(last_comp_dtype);
  }
  return SUCCESS;
}

/**
 * 实现后移Broadcast逻辑
 *
 * @param compute_nodes 可以移到Broadcast节点前的计算节点列表
 * @param bro_nodes 可以后移的Broadcast节点列表
 * @param topo_list 收集移动前的顺序 Broadcast节点列+计算节点列的topo id列表
 * @param pre_bro_node Broadcast节点列的前驱节点，用于移动后计算节点的属性更新
 * @return 如果处理成功返回SUCCESS；否则返回相应的错误码
 */
Status BroadcastBackwardReally(std::vector<NodePtr> &compute_nodes, std::vector<NodePtr> &bro_nodes,
                               const std::vector<int64_t> &topo_list, const NodePtr &pre_bro_node) {
  // Broadcast节点调序
  GE_ASSERT_SUCCESS(ReorderBroadcasts(compute_nodes, bro_nodes));

  // 更新后移后的topo id
  GE_ASSERT_SUCCESS(UpdateTopoId(compute_nodes, bro_nodes, topo_list));

  // 更新可移动计算节点的输出shape描述tensor
  GE_ASSERT_SUCCESS(UpdateComputeNodesAscTensorAttr(bro_nodes, compute_nodes, pre_bro_node));

  // 更新Broadcast节点的data_type(计算节点中存在Cast移动后需要更新Broadcast保持精度)
  GE_ASSERT_SUCCESS(UpdateBroadcastNodesDataType(bro_nodes, compute_nodes.back()));
  return SUCCESS;
}

/**
 * Broadcast节点位置后移，目的是性能优化，减少算子计算成本：
 * 1.找到Broadcast节点链列表，如果后续节点是Store证明已经是循环外提后无需操作
 * 2.通过判断后续节点是是单输入单输出且单引用且非Store节点记录Broadcast节点列表和可后移的节点列表
 * 3.通过anchor间断边加边将Broadcast节点进行后移
 * 4.递补更新后移后的topo id及更新计算节点的Tensor信息
 */
Status BroadcastBackward(AscGraph &graph, [[maybe_unused]] const NodePtr &asc_node) {
  bool is_changed = false;  // 记录是否产生变化，用于决定最后是否调用整图排序
  for (const auto &input_node : graph.GetInputNodes()) {
    if (input_node->GetType() != kDataType) {
      // 非Data节点的Broadcast不进行后移（Scalar、Const）
      continue;
    }
    std::vector<NodePtr> load_nodes;  // 获取输入节点的所有输出分支，此处列表存储Load节点列表
    GE_ASSERT_SUCCESS(asc_adapt::GetPeerInNodes(input_node, load_nodes, 0));
    for (const auto &load_node : load_nodes) {
      GE_ASSERT_TRUE(load_node->GetType() == kLoadType || load_node->GetType() == kGatherType, "node:%s(%s) is not Load node", load_node->GetName().c_str(),
                     load_node->GetType().c_str());
      NodePtr cur_node = load_node;
      NodePtr next_node = load_node;

      // Load节点多引用暂不处理, 反推后若有Broadcast节点会代替Load多引用，证明不存在Broadcast节点
      if (GetSingleNextNode(cur_node, next_node) != SUCCESS) {
        continue;
      }

      // 跳过 Cast 节点
      while ((next_node->GetType() == kCastType) && IsSingleInAndOutNode(next_node)) {
        cur_node = next_node;
        GE_ASSERT_SUCCESS(GetSingleNextNode(cur_node, next_node));
      }

      // 当前节点多引用、没有Broadcast节点不做处理
      if (!IsSingleInAndOutNode(cur_node) || (next_node->GetType() != kBroadcastType)) {
        GELOGD("cur_node:%s(%s)`s out anchor size is %u ,next_node:%s(%s) no need backward.",
               cur_node->GetName().c_str(), cur_node->GetType().c_str(), cur_node->GetAllOutDataAnchorsSize(),
               next_node->GetName().c_str(), next_node->GetType().c_str());
        continue;
      }

      std::vector<int64_t> topo_list;      // 记录原始的Broadcast+可后移计算节点的topo id 列表
      std::vector<NodePtr> bro_nodes;      // 记录Broadcast节点列表
      std::vector<NodePtr> compute_nodes;  // 记录Broadcast可后移的计算节点列表
      NodePtr pre_bro_node = cur_node;     // 记录后移前Broadcast的前驱节点，用于属性更新

      // 收集 Broadcast 节点, 当前多引用的Broadcast节点不处理
      CollectNodes(cur_node, next_node, bro_nodes, topo_list, [](NodePtr &cur_node, NodePtr &next_node) {
        return IsSingleInAndOutNode(next_node) && next_node->GetType() == kBroadcastType;
      });

      // 收集可后移的计算节点
      CollectNodes(cur_node, next_node, compute_nodes, topo_list,
                   [](NodePtr &cur_node, NodePtr &next_node) { return CanBackward(cur_node, next_node); });

      GELOGI("Processing node %s(%s) with %zu Broadcast nodes and %zu compute nodes.", load_node->GetName().c_str(),
             load_node->GetType().c_str(), bro_nodes.size(), compute_nodes.size());

      // 当存在broadcast节点且后续存在可后移节点时 进行调序
      if (bro_nodes.empty() || compute_nodes.empty()) {
        continue;
      }
      is_changed = true;
      GE_ASSERT_SUCCESS(BroadcastBackwardReally(compute_nodes, bro_nodes, topo_list, pre_bro_node));
    }
  }
  if (is_changed) {
    asc_adapt::TopologicalSorting(AscGraphUtils::GetComputeGraph(graph));
  }
  return SUCCESS;
}
}  // namespace

Status BroadcastBackwardPass::Run(const ComputeGraphPtr &graph) {
  GE_ASSERT_SUCCESS(asc_adapt::ProcessAscBackendNodes(graph, BroadcastBackward, "broadcast_backward_pass"));
  GELOGI("Graph %s completed BroadcastBackward successfully.", graph->GetName().c_str());
  return SUCCESS;
}
}  // namespace ge
