/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "dflow/compiler/partition/heterogeneous_partition/heterogeneous_partitioner.h"
#include <queue>
#include "common/checker.h"
#include "common/debug/log.h"
#include "common/plugin/ge_util.h"
#include "dflow/inc/data_flow/model/pne_model.h"
#include "graph/utils/graph_utils.h"
#include "graph/partition/partition_utils.h"
#include "graph/debug/ge_attr_define.h"
#include "dflow/base/manager/process_node_engine_manager.h"
#include "dflow/compiler/partition/flow_graph_partition/flow_graph_partitioner.h"
#include "graph/utils/op_type_utils.h"

namespace ge {
namespace {
constexpr const char_t *kHeterogeneousGraphName = "HeterEngineGraph";
constexpr uint32_t kMinNeedMergeSize = 2U;
}  // namespace
graphStatus HeterogeneousPartitioner::Partition() {
  auto ret = PreProcessGraph();
  if (ret == NOT_CHANGED) {
    return GRAPH_SUCCESS;
  }
  GE_CHK_GRAPH_STATUS_RET(ret, "[Call][PreProcessGraph] failed, ret:%u", ret);
  GE_ASSERT_TRUE(AttrUtils::SetBool(*root_graph_, ATTR_NAME_PARALLEL_SHARDED, true),
                 "[Set][Attr] parallel partitioned flag on root graph[%s] failed.", root_graph_->GetName().c_str());
  GE_CHK_GRAPH_STATUS_RET(ret, "[Call][PreProcessGraph] failed, graph[%s].", root_graph_->GetName().c_str());

  auto partitioner = GeneratePartitioner();
  GE_ASSERT_NOTNULL(partitioner, "[Generate][Partitioner] failed, graph[%s]", root_graph_->GetName().c_str());
  GE_CHK_GRAPH_STATUS_RET(partitioner->Partition(), "[Call][Partition] failed of graph[%s].",
                          root_graph_->GetName().c_str());
  GE_CHK_GRAPH_STATUS_RET(PostProcessGraph(), "[Call][PostProcessGraph] failed of graph[%s].",
                          root_graph_->GetName().c_str());

  return GRAPH_SUCCESS;
}

std::unique_ptr<GraphPartitioner> HeterogeneousPartitioner::GeneratePartitioner() {
  std::unique_ptr<BaseMergePolicy> merge_policy = MakeUnique<HeterogeneousMergePolicy>();
  GE_ASSERT_NOTNULL(merge_policy, "[New][MergePolicy] failed, graph[%s].", root_graph_->GetName().c_str());
  std::unique_ptr<BaseSubgraphBuildPolicy> build_policy = MakeUnique<HeterogeneousBuildPolicy>();
  GE_ASSERT_NOTNULL(build_policy, "[New][BuildPolicy] failed, graph[%s].", root_graph_->GetName().c_str());
  return partitioner_builder_.AppendMergePolicy(merge_policy)
      .SetSubgraphBuilderPolicy(build_policy)
      .Build(kHeterogeneousGraphName);
}

bool HeterogeneousPartitioner::IsPartitionNeeded() const {
  // Judge whether the root_graph_ needs to be partitioned by HeterogeneousPartitioner
  for (const auto &node : root_graph_->GetDirectNode()) {
    GE_CHECK_NOTNULL(node);
    const std::string pne_engine = GetPneEngineName(node);
    if ((!pne_engine.empty()) && (pne_engine != PNE_ID_NPU)) {
      return true;
    }
  }
  return false;
}

std::string HeterogeneousPartitioner::GetPneEngineName(const NodePtr &node) const {
  // Get the engine attribute of node
  std::string pne_engine;
  if (!AttrUtils::GetStr(node->GetOpDesc(), ATTR_NAME_PROCESS_NODE_ENGINE_ID, pne_engine)) {
    GELOGD("[Get][PneEngineName] empty, node_name[%s].", node->GetName().c_str());
  }
  return pne_engine;
}

std::string HeterogeneousPartitioner::GetPartitionCalledEngineName(const ComputeGraphPtr &subgraph) const {
  // Get the engine attribute of partitionedcall
  std::string pne_engine;
  for (const auto &node : subgraph->GetDirectNode()) {
    if (node->GetType() != DATA && (!PartitionUtils::IsOutNode(node))) {
      pne_engine = GetPneEngineName(node);
      return pne_engine;
    }
  }
  return pne_engine;
}

graphStatus HeterogeneousPartitioner::CheckInitEngine() const {
  // Check the validity of the engine attribute of the node
  const auto check_attr = [](const NodePtr &node) {
    return node->GetOpDesc()->HasAttr(ATTR_NAME_PROCESS_NODE_ENGINE_ID);
  };
  for (const auto &node : root_graph_->GetDirectNode()) {
    GE_CHECK_NOTNULL(node);
    if (check_attr(node)) {
      const auto &pne_engine = GetPneEngineName(node);
      if (ProcessNodeEngineManager::GetInstance().IsEngineRegistered(pne_engine)) {
        continue;
      } else {
        GELOGE(GRAPH_FAILED,
               "[Get][pne_engine] failed, graph name[%s], node_name[%s],"
               " _process_node_engine_id can only be set to %s, %s, %s, but set %s.",
               root_graph_->GetName().c_str(), node->GetName().c_str(), PNE_ID_NPU.c_str(), PNE_ID_CPU.c_str(),
               PNE_ID_UDF.c_str(), pne_engine.c_str());
        return GRAPH_FAILED;
      }
    }
  }
  return GRAPH_SUCCESS;
};

graphStatus HeterogeneousPartitioner::SetGraphEngineId(ComputeGraphPtr &cur_subgraph, const string &engine_id) const {
  // Set the engine attribute of cur_subgraph by engine_id
  GE_ASSERT_TRUE(ge::AttrUtils::SetStr(cur_subgraph, ATTR_NAME_PROCESS_NODE_ENGINE_ID, engine_id),
                 "[Set][Str] %s:%s to graph[%s] failed.", ATTR_NAME_PROCESS_NODE_ENGINE_ID.c_str(), engine_id.c_str(),
                 cur_subgraph->GetName().c_str());
  return GRAPH_SUCCESS;
}

graphStatus HeterogeneousPartitioner::PreProcessGraph() {
  if (!IsPartitionNeeded()) {
    GELOGI("Do not need heterogeneous partition of graph[%s].", root_graph_->GetName().c_str());
    GE_ASSERT_TRUE(AttrUtils::SetBool(root_graph_, ATTR_NAME_PARALLEL_SHARDED, false),
                   "[Set][Attr] parallel partitioned flag on root graph[%s] failed.", root_graph_->GetName().c_str());
    return NOT_CHANGED;
  }

  // 1) Check the validity of ATTR_NAME_PROCESS_NODE_ENGINE_ID
  GE_CHK_GRAPH_STATUS_RET(CheckInitEngine());

  // 2) if op/partitionedcall has not been mark ENGINE NAME, assign ENGINE NAME to NPU
  for (const auto &node : root_graph_->GetDirectNode()) {
    std::string dst_pne_engine;
    const auto &op_desc = node->GetOpDesc();
    GE_ASSERT_NOTNULL(op_desc);
    if ((!AttrUtils::GetStr(op_desc, ATTR_NAME_PROCESS_NODE_ENGINE_ID, dst_pne_engine)) &&
        (!OpTypeUtils::IsDataNode(node->GetType()))) {
      (void)AttrUtils::SetStr(op_desc, ATTR_NAME_PROCESS_NODE_ENGINE_ID, PNE_ID_NPU);
    }
  }
  // 3) check variable is ref
  GE_ASSERT_GRAPH_SUCCESS(PartitionUtils::CheckWritableVarNode(root_graph_),
                          "[Call][CheckWritableVarNode] failed, graph[%s].", root_graph_->GetName().c_str());

  // 4) preprocess for flow graph, in case attribute dismiss
  GE_CHK_GRAPH_STATUS_RET(FlowGraphPartitioner::SupplementFlowAttr(root_graph_),
                          "[Call][SupplementFlowAttr] failed, graph[%s].", root_graph_->GetName().c_str());
  GELOGD("PreProcessGraph finished, graph_name[%s].", root_graph_->GetName().c_str());
  return GRAPH_SUCCESS;
}

void HeterogeneousPartitioner::SetHostGraphVarPlacement(const ComputeGraphPtr &graph) {
  for (auto &node : graph->GetAllNodes()) {
    if ((node->GetType() == ge::VARIABLE) ||
        (node->GetType() == ge::VARIABLEV2) ||
        (node->GetType() == ge::CONSTANTOP)) {
      (void) AttrUtils::SetStr(node->GetOpDesc(), ATTR_VARIABLE_PLACEMENT, "host");
      GELOGD("Set node[%s] attr[%s] to host", node->GetName().c_str(), ATTR_VARIABLE_PLACEMENT.c_str());
    }
  }
}

graphStatus HeterogeneousPartitioner::GetNeedMergePartitionedCalls(const NodePtr &root_netoutput,
                                                                   std::set<NodePtr> &need_merge_partitioned_calls,
                                                                   std::vector<ComputeGraphPtr> &need_merge_subgraphs,
                                                                   bool &is_merged) const {
  //  input_node is partitionedcall
  for (const auto &input_node : root_netoutput->GetInAllNodes()) {
    GE_ASSERT_NOTNULL(input_node);
    GELOGD("input_node: %s.", input_node->GetName().c_str());
    if (input_node->GetType() != PARTITIONEDCALL) {
      GELOGD("input_node: %s type: %s.", input_node->GetName().c_str(), input_node->GetType().c_str());
      continue;
    }
    const auto &op_desc = input_node->GetOpDesc();
    GE_ASSERT_NOTNULL(op_desc);
    const auto &subgraph_name = op_desc->GetSubgraphInstanceName(0U);
    const auto &subgraph = root_graph_->GetSubgraph(subgraph_name);
    GE_ASSERT_NOTNULL(subgraph, "[Get][SubGraph] failed, graph[%s]", subgraph_name.c_str());
    GELOGD("subgraph: %s, engine: %s.", subgraph->GetName().c_str(), GetPartitionCalledEngineName(subgraph).c_str());
    if (GetPartitionCalledEngineName(subgraph) == PNE_ID_NPU) {
      bool is_need_merge = IsNeedMerge(input_node);
      if (is_need_merge) {
        need_merge_partitioned_calls.emplace(input_node);
      }
      GELOGD("input_node: %s, is_need_merge: %d.",
             (input_node->GetName() + "_" + GetPartitionCalledEngineName(subgraph)).c_str(), is_need_merge);
    }
  }
  if (need_merge_partitioned_calls.size() < kMinNeedMergeSize) {
    return GRAPH_SUCCESS;
  }
  //  统计所有需要合并的NPU子图 need_merge_partitioned_calls
  for (const auto &need_merge_partitioned_call : need_merge_partitioned_calls) {
    const auto &subgraph_names = need_merge_partitioned_call->GetOpDesc()->GetSubgraphInstanceNames();
    for (const auto &subgraph_name : subgraph_names) {
      const auto &subgraph = root_graph_->GetSubgraph(subgraph_name);
      GE_ASSERT_NOTNULL(subgraph);
      need_merge_subgraphs.push_back(subgraph);
    }
  }
  is_merged = true;
  GELOGI("need_merge_partitioned_calls size: %zu.", need_merge_partitioned_calls.size());
  return GRAPH_SUCCESS;
}

bool HeterogeneousPartitioner::IsNeedMerge(const NodePtr &partitionedcall) {
  // this is a filter, decide whether partitionedcall need to be merged
  // 获取需要合并的NP子图（partitionedcall）need_merge_partitioned_calls
  // 1. 要求这些NPU子图除了DATA，没有其他的输入节点
  // 2. 要求这些NPU子图除了NetOutut没有其他输出节点
  static std::set<std::string> kNeedMergeInType{DATA, GETNEXT, QUEUE_DATA, CONSTANT, PARTITIONEDCALL};
  for (const auto &pt_input_node : partitionedcall->GetInAllNodes()) {
    if (kNeedMergeInType.count(pt_input_node->GetType()) == 0UL) {
      return false;
    }
  }
  return true;
}

graphStatus HeterogeneousPartitioner::MergeDuplicateDataNodes(const ComputeGraphPtr &merged_subgraph,
                                                              const std::vector<std::string> &datas_to_merge) {
  const auto merge_to = merged_subgraph->FindNode(datas_to_merge[0]);
  GE_ASSERT_NOTNULL(merge_to, "[Get][Node] %s failed.", datas_to_merge[0].c_str());
  for (int32_t i = 1; i < static_cast<int32_t>(datas_to_merge.size()); i++) {
    const auto merge_from = merged_subgraph->FindNode(datas_to_merge[i]);
    GE_ASSERT_NOTNULL(merge_from, "[Get][Node] %s failed.", datas_to_merge[i].c_str());
    auto peer_data_anchors = merge_from->GetOutDataAnchor(0)->GetPeerInDataAnchors();
    GE_ASSERT_NOTNULL(merge_from->GetOutDataAnchor(0), "[Get][Node] %s out0 failed.", datas_to_merge[i].c_str());
    for (const auto &peer_data_anchor : peer_data_anchors) {
      GE_ASSERT_GRAPH_SUCCESS(GraphUtils::RemoveEdge(merge_from->GetOutDataAnchor(0), peer_data_anchor),
                              "[Remove][Edge] from %s to %s", merge_from->GetNamePtr(),
                              peer_data_anchor->GetOwnerNode()->GetNamePtr());
      GE_ASSERT_GRAPH_SUCCESS(GraphUtils::AddEdge(merge_to->GetOutDataAnchor(0), peer_data_anchor),
                              "[Add][Edge] from %s to %s", merge_to->GetNamePtr(),
                              peer_data_anchor->GetOwnerNode()->GetNamePtr());
    }
    GELOGI("Merge data[%s] to data[%s] on graph[%s]", merge_from->GetNamePtr(), merge_to->GetNamePtr(),
           merged_subgraph->GetName().c_str());
    GE_ASSERT_GRAPH_SUCCESS(GraphUtils::RemoveJustNode(merged_subgraph, merge_from), "[Remove][Node] %s from graph %s",
                            merge_from->GetNamePtr(), merged_subgraph->GetName().c_str());
  }
  return GRAPH_SUCCESS;
}

graphStatus HeterogeneousPartitioner::MergeSubgraphsDatas(
    const std::map<std::string, std::pair<NodePtr, int32_t>> &sub_data_to_root_data,
    const ComputeGraphPtr &merged_subgraph, const OpDescPtr &merge_partitioned_call_op) {
  std::map<NodePtr, std::vector<std::string>> root_data_2_all_merged_data;
  for (const auto &iter : sub_data_to_root_data) {
    const auto data_node = iter.second.first;
    root_data_2_all_merged_data[data_node].emplace_back(iter.first);
  }
  // if multi data is ref to the unique data, merge them
  for (const auto &iter : root_data_2_all_merged_data) {
    if (iter.second.size() > 1) {
      MergeDuplicateDataNodes(merged_subgraph, iter.second);
    }
  }
  // remark data index
  int32_t data_index = 0;
  for (const auto &node : merged_subgraph->GetDirectNode()) {
    if (node->GetType() == DATA) {
      // rename data_node according to the data_index
      const auto &op_desc = node->GetOpDesc();
      GE_ASSERT_NOTNULL(op_desc);
      (void)AttrUtils::SetInt(op_desc, ATTR_NAME_INDEX, data_index);
      (void)AttrUtils::SetInt(op_desc, ATTR_NAME_PARENT_NODE_INDEX, data_index);
      GE_ASSERT_GRAPH_SUCCESS(merge_partitioned_call_op->AddInputDesc(op_desc->GetOutputDesc(0)),
                              "[Add][PartitionedCall] input failed, op[%s]", merge_partitioned_call_op->GetNamePtr());
      ++data_index;
    }
  }
  return GRAPH_SUCCESS;
}

graphStatus HeterogeneousPartitioner::PreProcessForMergeSubgraphs(
    const std::map<std::string, std::pair<NodePtr, int32_t>> &sub_data_to_root_data,
    const std::vector<ComputeGraphPtr> &need_merge_subgraphs, ComputeGraphPtr &merged_subgraph,
    OpDescPtr &merge_partitioned_call_op, std::vector<NodePtr> &need_merge_netoutputs) {
  GE_CHECK_NOTNULL(merged_subgraph);
  // 拷贝所有的subgraph，merged_subgraph会包含多个netoutput，并且data节点的node_index和parent_node_index是不准确的，需要刷新
  for (const auto &src_compute_graph : need_merge_subgraphs) {
    const int32_t depth = 0;
    std::map<ConstNodePtr, NodePtr> node_old_2_new;
    std::map<ConstOpDescPtr, OpDescPtr> op_desc_old_2_new;
    GE_CHK_GRAPH_STATUS_RET(GraphUtils::CopyComputeGraph(src_compute_graph, merged_subgraph,
                                                         node_old_2_new, op_desc_old_2_new, depth),
                            "[Copy][ComputeGraph] failed, merged_subgraph:%s.", merged_subgraph->GetName().c_str());
  }
  GE_ASSERT_GRAPH_SUCCESS(MergeSubgraphsDatas(sub_data_to_root_data, merged_subgraph, merge_partitioned_call_op));

  for (const auto &node : merged_subgraph->GetDirectNode()) {
    if (node->GetType() != NETOUTPUT) {
      continue;
    }
    need_merge_netoutputs.push_back(node);
  }
  if (need_merge_netoutputs.size() < kMinNeedMergeSize) {
    GELOGE(GRAPH_FAILED, "need_merge_netoutputs size: %zu is smaller than %zu.", need_merge_netoutputs.size(),
           kMinNeedMergeSize);
  }
  // make sure the sequence of merge netoutput is unique
  std::sort(need_merge_netoutputs.begin(), need_merge_netoutputs.end(),
            [](const NodePtr &a, const NodePtr &b) -> bool {
    if (a->GetAllInDataAnchorsSize() == b->GetAllInDataAnchorsSize()) {
      return a->GetOpDesc()->GetId() < b->GetOpDesc()->GetId();
    }
    return a->GetAllInDataAnchorsSize() > b->GetAllInDataAnchorsSize();
  });
  return GRAPH_SUCCESS;
}

graphStatus HeterogeneousPartitioner::GetRootNetoutputs(const ge::ComputeGraphPtr &root_graph,
                                                        std::vector<NodePtr> &root_netoutput_nodes) {
  for (const auto &node : root_graph->GetDirectNode()) {
    GE_CHECK_NOTNULL(node);
    if (node->GetType() == NETOUTPUT) {
      root_netoutput_nodes.push_back(node);
    }
  }
  GE_ASSERT_TRUE(!root_netoutput_nodes.empty(),
                 "graph: %s do not have net output node!",
                 root_graph->GetName().c_str());
  return GRAPH_SUCCESS;
}

graphStatus HeterogeneousPartitioner::GetDataAndNetoutputRelation(
    const std::vector<ComputeGraphPtr> &need_merge_subgraphs, const NodePtr &root_netoutput,
    std::map<std::string, std::pair<NodePtr, int32_t>> &sub_data_to_root_data,
    std::map<int32_t, std::pair<std::string, int32_t>> &root_netoutput_in_2_sub_node) {
  // sub_data_to_root_data: 保存sub_data节点 映射到根图的data节点和对应的out_index
  // sub_node_to_root_netoutput: 保存sub_node 映射到根图的netoutput节点和对应的input_index
  for (const auto &subgraph : need_merge_subgraphs) {
    for (const auto &cur_node : subgraph->GetDirectNode()) {
      if (cur_node->GetType() == DATA) {
        int32_t in_idx = -1;
        NodePtr root_data = nullptr;
        int32_t out_idx = -1;
        GE_CHK_GRAPH_STATUS_RET(PartitionUtils::GetParentDataAndOutIdx(cur_node, in_idx, root_data, out_idx),
                                "GetParentDataAndOutIdx failed!");
        sub_data_to_root_data.emplace(cur_node->GetName(), std::pair<NodePtr, int32_t>(root_data, out_idx));
      }
      if (cur_node->GetType() == NETOUTPUT) {
        const auto &cur_node_op = cur_node->GetOpDesc();
        GE_ASSERT_NOTNULL(cur_node_op);
        for (size_t in_tensor_idx = 0U; in_tensor_idx < cur_node_op->GetAllInputsDesc().size(); ++in_tensor_idx) {
          int32_t in_idx = -1;
          NodePtr got_root_netoutput = nullptr;
          GE_CHK_GRAPH_STATUS_RET(PartitionUtils::GetParentNetoutputAndInIdx(cur_node, in_tensor_idx,
                                                                             got_root_netoutput, in_idx),
                                  "GetParentNetoutputAndInIdx failed!");
          if (root_netoutput == got_root_netoutput) {
            const auto &parent_node = subgraph->GetParentNode();
            GE_ASSERT_NOTNULL(parent_node);
            root_netoutput_in_2_sub_node.emplace(
                in_idx, std::pair<std::string, int32_t>(
                            cur_node->GetName() + "_" + std::to_string(cur_node->GetOpDesc()->GetId()), in_tensor_idx));
            GELOGI("Record inner netoutput[%s, in:%d]->root netoutput[%s, in:%d].", cur_node->GetName().c_str(),
                   in_tensor_idx, root_netoutput->GetName().c_str(), in_idx);
          }
        }
      }
    }
  }
  return GRAPH_SUCCESS;
}

graphStatus HeterogeneousPartitioner::MakeMergedPartitionedCallOp(const vector<NodePtr> &need_merge_netoutputs,
                                                                  const OpDescPtr &merge_partitioned_call_op) {
  for (const auto &netoutput : need_merge_netoutputs) {
    const auto &netoutput_op_desc = netoutput->GetOpDesc();
    GE_ASSERT_NOTNULL(netoutput_op_desc);
    for (int32_t i = 0; i < static_cast<int32_t>(netoutput_op_desc->GetAllInputsSize()); i++) {
      const auto &input_desc = netoutput_op_desc->GetInputDesc(i);
      GE_ASSERT_GRAPH_SUCCESS(merge_partitioned_call_op->AddOutputDesc(input_desc),
                              "[Add][InputDesc] to op:%s failed, input index %d of %s",
                              merge_partitioned_call_op->GetNamePtr(), i, netoutput->GetNamePtr());
    }
  }
  return GRAPH_SUCCESS;
}

graphStatus HeterogeneousPartitioner::MakeMergedSubNetOutputOp(
    const vector<NodePtr> &need_merge_netoutputs, OpDescPtr &merged_sub_netoutput_op,
    std::map<std::pair<std::string, int32_t>, int32_t> &sub_node_in_2_pc_out) {
  std::atomic<int32_t> id{0};
  merged_sub_netoutput_op = MakeShared<OpDesc>("MergedNpu_" + NODE_NAME_NET_OUTPUT + std::to_string(id++), NETOUTPUT);
  GE_ASSERT_NOTNULL(merged_sub_netoutput_op);
  int32_t base_index = 0;
  for (const auto &netoutput : need_merge_netoutputs) {
    const auto &netoutput_op_desc = netoutput->GetOpDesc();
    GE_ASSERT_NOTNULL(netoutput_op_desc);
    for (int32_t i = 0; i < static_cast<int32_t>(netoutput_op_desc->GetAllInputsSize()); i++) {
      const auto &input_desc = netoutput_op_desc->GetInputDesc(i);
      GE_ASSERT_GRAPH_SUCCESS(merged_sub_netoutput_op->AddInputDesc(input_desc));
      GE_ASSERT_GRAPH_SUCCESS(merged_sub_netoutput_op->AddOutputDesc(input_desc));
      sub_node_in_2_pc_out.emplace(std::pair<std::string, int32_t>(
                                       netoutput->GetName() + "_" + std::to_string(netoutput->GetOpDesc()->GetId()), i),
                                   base_index + i);
    }
    base_index += netoutput_op_desc->GetAllInputsSize();
  }
  return GRAPH_SUCCESS;
}

graphStatus HeterogeneousPartitioner::UpdateMergedNetOutputRelation(const vector<NodePtr> &need_merge_netoutputs,
                                                                    const NodePtr &merged_netoutput) {
  int32_t op_base_index = 0;
  const auto &merged_netoutput_opdesc = merged_netoutput->GetOpDesc();
  for (const auto &cur_netoutput : need_merge_netoutputs) {
    const auto &netoutput_op_desc = cur_netoutput->GetOpDesc();
    GE_ASSERT_NOTNULL(netoutput_op_desc);
    // 1. 添加数据边关系 添加连边关系  (获取netout_put的输入节点和out_idx，连接到当前net_output上
    for (const auto &input_anchor : cur_netoutput->GetAllInDataAnchors()) {
      const auto index = AnchorUtils::GetIdx(input_anchor) + op_base_index;
      const auto &peer_out_data_anchor = input_anchor->GetPeerOutAnchor();
      GE_ASSERT_NOTNULL(peer_out_data_anchor);
      const auto &peer_node = peer_out_data_anchor->GetOwnerNode();
      GE_ASSERT_NOTNULL(peer_node);
      GE_CHK_STATUS_RET_NOLOG(GraphUtils::AddEdge(peer_node->GetOutDataAnchor(peer_out_data_anchor->GetIdx()),
                                                  merged_netoutput->GetInDataAnchor(index)));
      const auto &merge_input_tensor_desc = merged_netoutput_opdesc->MutableInputDesc(index);
      const auto &merge_output_tensor_desc = merged_netoutput_opdesc->MutableOutputDesc(index);
      (void)AttrUtils::SetInt(merge_input_tensor_desc, ATTR_NAME_PARENT_NODE_INDEX, index);
      (void)AttrUtils::SetInt(merge_output_tensor_desc, ATTR_NAME_PARENT_NODE_INDEX, index);
      GELOGI("Add edge from peer_node:%s, out_idx:%d to node:%s, input_idx:%d.", peer_node->GetName().c_str(),
             peer_out_data_anchor->GetIdx(), merged_netoutput->GetName().c_str(), index);
    }
    op_base_index += static_cast<int32_t>(cur_netoutput->GetAllInDataAnchorsSize());
    // 2.  添加subgraph当中的netoutput控制边关系  输入控制边 && 输出控制边
    const auto &inside_in_control_anchor = cur_netoutput->GetInControlAnchor();
    GE_ASSERT_NOTNULL(inside_in_control_anchor);
    const auto &inside_peer_out_control_anchors = inside_in_control_anchor->GetPeerOutControlAnchors();
    for (const auto &inside_peer_out_control_anchor : inside_peer_out_control_anchors) {
      GE_CHK_GRAPH_STATUS_RET(inside_peer_out_control_anchor->LinkTo(merged_netoutput->GetInControlAnchor()));
    }
    const auto &inside_out_control_anchor = cur_netoutput->GetOutControlAnchor();
    GE_ASSERT_NOTNULL(inside_out_control_anchor);
    const auto &inside_peer_in_control_anchors = inside_out_control_anchor->GetPeerInControlAnchors();
    for (const auto &peer_in_control_anchor : inside_peer_in_control_anchors) {
      GE_CHK_GRAPH_STATUS_RET(merged_netoutput->GetOutControlAnchor()->LinkTo(peer_in_control_anchor));
    }
  }
  return GRAPH_SUCCESS;
}

graphStatus HeterogeneousPartitioner::MergeSubNetOutputs(
    const vector<NodePtr> &need_merge_netoutputs, const ComputeGraphPtr &merged_subgraph,
    std::map<std::pair<std::string, int32_t>, int32_t> &sub_node_in_2_pc_out) {
  OpDescPtr merged_sub_netoutput_op;
  GE_ASSERT_GRAPH_SUCCESS(MakeMergedSubNetOutputOp(need_merge_netoutputs, merged_sub_netoutput_op,
                                                   sub_node_in_2_pc_out),
                          "[Make][MergedSubNetOutputOp] failed.");
  const auto &merged_netoutput = merged_subgraph->AddNode(merged_sub_netoutput_op);
  GE_ASSERT_NOTNULL(merged_netoutput);
  const auto &merged_netoutput_opdesc = merged_netoutput->GetOpDesc();
  GE_ASSERT_NOTNULL(merged_netoutput_opdesc);
  GE_ASSERT_GRAPH_SUCCESS(UpdateMergedNetOutputRelation(need_merge_netoutputs, merged_netoutput));
  // 删除merged_subgraphNPU子图中原有的netout_put
  GE_DUMP(merged_subgraph, "merged_subgraph_before_del");
  for (const auto &cur_netoutput : need_merge_netoutputs) {
    merged_subgraph->RemoveNode(cur_netoutput);
  }
  GE_DUMP(merged_subgraph, "merged_subgraph_after_del");
  return GRAPH_SUCCESS;
}

graphStatus HeterogeneousPartitioner::UpdatePartitionedCallControlAnchors(
    const std::set<NodePtr> &need_merge_partitioned_calls, NodePtr &root_merged_partitioned_call) {
  // 更新root_graph的partitionedcall的控制边关系
  for (const auto &pc_node : need_merge_partitioned_calls) {
    const auto &in_control_anchor = pc_node->GetInControlAnchor();
    GE_ASSERT_NOTNULL(in_control_anchor);
    const auto &peer_out_control_anchors = in_control_anchor->GetPeerOutControlAnchors();
    for (const auto &peer_out_control_anchor : peer_out_control_anchors) {
      GE_CHK_GRAPH_STATUS_RET(peer_out_control_anchor->LinkTo(root_merged_partitioned_call->GetInControlAnchor()));
    }
    const auto &out_control_anchor = pc_node->GetOutControlAnchor();
    GE_ASSERT_NOTNULL(out_control_anchor);
    const auto &peer_in_control_anchors = out_control_anchor->GetPeerInControlAnchors();
    for (const auto &peer_in_control_anchor : peer_in_control_anchors) {
      GE_CHK_GRAPH_STATUS_RET(root_merged_partitioned_call->GetOutControlAnchor()->LinkTo(peer_in_control_anchor));
    }
  }
  return GRAPH_SUCCESS;
}

graphStatus HeterogeneousPartitioner::RelinkRootNetOutputInDataAnchors(
    const NodePtr &root_netoutput,
    const std::map<int32_t, std::pair<std::string, int32_t>> &root_netoutput_in_2_sub_node,
    const std::map<std::pair<std::string, int32_t>, int32_t> &sub_node_2_pc_out,
    NodePtr &root_merged_partitioned_call) {
  const auto &root_netoutput_op_desc = root_netoutput->GetOpDesc();
  GE_ASSERT_NOTNULL(root_netoutput_op_desc);
  const auto &root_merged_partitioned_call_op_desc = root_merged_partitioned_call->GetOpDesc();
  GE_ASSERT_NOTNULL(root_merged_partitioned_call_op_desc);
  for (const auto &root_netoutput_in_data : root_netoutput->GetAllInDataAnchors()) {
    const auto &in_data_index = AnchorUtils::GetIdx(root_netoutput_in_data);
    const auto iter = root_netoutput_in_2_sub_node.find(in_data_index);
    // if net output inputs is part merged, index may can not find
    if (iter == root_netoutput_in_2_sub_node.cend()) {
      continue;
    }
    const auto iter2 = sub_node_2_pc_out.find(iter->second);
    GE_ASSERT_TRUE(iter2 != sub_node_2_pc_out.cend(), "[SubNode][ToPartitionedCallIn] failed, SubNode[%s:%d]",
                   iter->second.first.c_str(), iter->second.second);
    const auto &peer_out_data_anchor = root_netoutput_in_data->GetPeerOutAnchor();
    GE_ASSERT_NOTNULL(peer_out_data_anchor);
    GE_ASSERT_GRAPH_SUCCESS(GraphUtils::RemoveEdge(peer_out_data_anchor, root_netoutput_in_data));
    GE_ASSERT_GRAPH_SUCCESS(
        GraphUtils::AddEdge(root_merged_partitioned_call->GetOutDataAnchor(iter2->second), root_netoutput_in_data));
    root_netoutput_op_desc->UpdateInputDesc(in_data_index,
                                            root_merged_partitioned_call_op_desc->GetOutputDesc(iter2->second));
    GELOGI("Add edge from node: %s, out_idx: %d to node: %s, in_idx: %d.", root_merged_partitioned_call->GetNamePtr(),
           iter2->second, root_netoutput_op_desc->GetNamePtr(), in_data_index);
  }
  return GRAPH_SUCCESS;
}

graphStatus HeterogeneousPartitioner::RelinkRootDataAnchors(
    const ComputeGraphPtr &merged_subgraph,
    const std::map<std::string, std::pair<NodePtr, int32_t>> &sub_data_to_root_data) {
  for (const auto &node : merged_subgraph->GetDirectNode()) {
    if (node->GetType() != DATA) {
      continue;
    }
    const std::map<std::string, std::pair<NodePtr, int32_t>>::const_iterator iter =
        sub_data_to_root_data.find(node->GetName());
    if (iter == sub_data_to_root_data.cend()) {
      GELOGI("can not find the node:%s in sub_data_to_root_data.", node->GetName().c_str());
      continue;
    }
    const auto &root_data_node = iter->second.first;
    GE_ASSERT_NOTNULL(root_data_node);
    int32_t parent_index = -1;
    GE_ASSERT_TRUE(AttrUtils::GetInt(node->GetOpDesc(), ATTR_NAME_PARENT_NODE_INDEX, parent_index),
                   "Get data parent index failed.");
    const auto &parent_node = node->GetOwnerComputeGraph()->GetParentNode();
    GE_ASSERT_NOTNULL(parent_node);
    const auto &dst_data_anchor = parent_node->GetInDataAnchor(parent_index);
    const int32_t out_idx = iter->second.second;
    GE_ASSERT_GRAPH_SUCCESS(GraphUtils::AddEdge(root_data_node->GetOutDataAnchor(out_idx), dst_data_anchor),
                            "Failed to add Edge from %s:%d -> %s:%d.", root_data_node->GetNamePtr(), out_idx,
                            parent_node->GetNamePtr(), AnchorUtils::GetIdx(dst_data_anchor));
    GELOGI("Add edge from node: %s, out_idx: %d -> node: %s, in_idx: %d.", root_data_node->GetNamePtr(), out_idx,
           parent_node->GetNamePtr(), parent_index);
  }
  return GRAPH_SUCCESS;
}

void HeterogeneousPartitioner::RemovePartitionedCallsAndSubgraphs(
    const std::set<NodePtr> &need_merge_partitioned_calls,
    const std::vector<ComputeGraphPtr> &need_merge_subgraphs) {
  // 删除原有的NPU子图中的subgraph
  for (const auto &subgraph : need_merge_subgraphs) {
    root_graph_->RemoveSubgraph(subgraph->GetName());
  }
  // 删除原有的NPU子图中的paretitionedcall
  for (const auto &partitionedcall : need_merge_partitioned_calls) {
    root_graph_->RemoveNode(partitionedcall);
  }
}

graphStatus HeterogeneousPartitioner::DoMergeNPUSubgraphs() {
  bool is_merged = false;
  std::vector<NodePtr> root_netoutput_nodes;
  GE_CHK_GRAPH_STATUS_RET(GetRootNetoutputs(root_graph_, root_netoutput_nodes));
  for (const auto &root_netoutput : root_netoutput_nodes) {
    std::set<NodePtr> need_merge_partitioned_calls;
    std::vector<ComputeGraphPtr> need_merge_subgraphs;
    GE_CHK_GRAPH_STATUS_RET(GetNeedMergePartitionedCalls(root_netoutput, need_merge_partitioned_calls,
                                                         need_merge_subgraphs, is_merged));
    if (need_merge_partitioned_calls.size() < kMinNeedMergeSize) {
      GELOGI("need_merge_partitioned_calls size: %zu, is smaller than %zu.", need_merge_subgraphs.size(),
             kMinNeedMergeSize);
      continue;
    }
    std::map<std::string, std::pair<NodePtr, int32_t>> sub_data_to_root_data;
    std::map<int32_t, std::pair<std::string, int32_t>> root_netoutput_in_2_sub_node;
    GE_CHK_GRAPH_STATUS_RET(GetDataAndNetoutputRelation(need_merge_subgraphs, root_netoutput, sub_data_to_root_data,
                                                        root_netoutput_in_2_sub_node));
    ComputeGraphPtr merged_subgraph = MakeShared<ComputeGraph>("Merged_Subgraph_" + root_netoutput->GetName());
    GE_CHECK_NOTNULL(merged_subgraph);
    OpDescPtr merge_partitioned_call_op = MakeShared<OpDesc>(merged_subgraph->GetName(), PARTITIONEDCALL);
    std::vector<NodePtr> need_merge_netoutputs;
    GE_CHK_GRAPH_STATUS_RET(PreProcessForMergeSubgraphs(sub_data_to_root_data, need_merge_subgraphs, merged_subgraph,
                                                        merge_partitioned_call_op, need_merge_netoutputs));
    GE_ASSERT_GRAPH_SUCCESS(MakeMergedPartitionedCallOp(need_merge_netoutputs, merge_partitioned_call_op),
                            "[Make][MergedPartitionedCallOp] failed.");
    std::map<std::pair<std::string, int32_t>, int32_t> sub_node_2_pc_out;
    GE_CHK_GRAPH_STATUS_RET(MergeSubNetOutputs(need_merge_netoutputs, merged_subgraph, sub_node_2_pc_out));
    GE_CHK_GRAPH_STATUS_RET(merge_partitioned_call_op->AddSubgraphName(merged_subgraph->GetName()));
    merge_partitioned_call_op->SetSubgraphInstanceName(0U, merged_subgraph->GetName());
    auto root_merged_partitioned_call = root_graph_->AddNode(merge_partitioned_call_op);
    GE_ASSERT_NOTNULL(root_merged_partitioned_call, "[Add][Node] %s failed.", merge_partitioned_call_op->GetNamePtr());
    merged_subgraph->SetParentNode(root_merged_partitioned_call);
    merged_subgraph->SetParentGraph(root_graph_);
    GE_CHK_GRAPH_STATUS_RET(root_graph_->AddSubgraph(merged_subgraph->GetName(), merged_subgraph));
    GE_CHK_GRAPH_STATUS_RET(UpdatePartitionedCallControlAnchors(need_merge_partitioned_calls,
                                                                root_merged_partitioned_call));
    GE_CHK_GRAPH_STATUS_RET(RelinkRootNetOutputInDataAnchors(root_netoutput, root_netoutput_in_2_sub_node,
                                                             sub_node_2_pc_out, root_merged_partitioned_call));
    GE_CHK_GRAPH_STATUS_RET(RelinkRootDataAnchors(merged_subgraph, sub_data_to_root_data));
    RemovePartitionedCallsAndSubgraphs(need_merge_partitioned_calls, need_merge_subgraphs);
  }
  GE_CHK_GRAPH_STATUS_RET(root_graph_->TopologicalSorting());
  GE_DUMP(root_graph_, "HeterogeneousAfterMerge");
  return GRAPH_SUCCESS;
}

graphStatus HeterogeneousPartitioner::PostProcessGraph() {
  GE_DUMP(root_graph_, "HeterogeneousBeforeMerge");
  GE_CHK_GRAPH_STATUS_RET(DoMergeNPUSubgraphs());
  for (const auto &node : root_graph_->GetDirectNode()) {
    GE_CHECK_NOTNULL(node);
    if (node->GetType() != PARTITIONEDCALL) {
      continue;
    }
    const auto &subgraph_name = node->GetOpDesc()->GetSubgraphInstanceName(0U);
    auto subgraph = root_graph_->GetSubgraph(subgraph_name);
    GE_ASSERT_NOTNULL(subgraph, "[Check][Subgraph] failed, subgraph is nullptr, subgraph_name[%s], root_graph[%s].",
                      subgraph_name.c_str(), root_graph_->GetName().c_str());
    const std::string &pne_engine = GetPartitionCalledEngineName(subgraph);
    if ((pne_engine == PNE_ID_CPU) ||
        (pne_engine == PNE_ID_PS)) {
      SetHostGraphVarPlacement(subgraph);
    }
    // set engine name to subgraph
    GE_CHK_GRAPH_STATUS_RET(SetGraphEngineId(subgraph, pne_engine), "[Call][SetGraphEngineId] failed.");
    (void)AttrUtils::SetStr(node->GetOpDesc(), ATTR_NAME_PROCESS_NODE_ENGINE_ID, pne_engine);
    GE_ASSERT_GRAPH_SUCCESS(PartitionUtils::SetSubgraphGraphId(root_graph_, subgraph),
                            "[Call][SetSubgraphGraphId] failed, graph[%s].", subgraph->GetName().c_str());
  }
  return GRAPH_SUCCESS;
}
}  // namespace ge
