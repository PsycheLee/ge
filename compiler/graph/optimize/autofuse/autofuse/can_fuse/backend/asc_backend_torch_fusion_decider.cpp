/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR graph1 PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/
#include "asc_backend_torch_fusion_decider.h"
#include "common/checker.h"
#include "fusion_decider_registry.h"
#include "graph/utils/node_utils.h"
#include "graph/utils/op_desc_utils.h"
#include "utils/autofuse_attrs.h"
#include "can_fuse/strategy/fusion_strategy_registry.h"
#include "utils/autofuse_utils.h"
#include "graph/utils/type_utils.h"
#include "graph/debug/ge_util.h"
#include "graph/debug/ge_attr_define.h"
#include "graph/utils/graph_utils.h"
#include "graph/ascendc_ir/ascendc_ir_core/ascendc_ir.h"
#include "utils/auto_fuse_config.h"
#include "post_process/post_process_util.h"
#include "post_process/scheduler_adapter/torch_adaption_fallback_load.h"

namespace ge {
namespace {
Status FindReduceType(const NodePtr &node, const NodePtr &asc_node, const ComputeGraphPtr &graph,
                      const AscTensorAttr *output_desc_tensor_attr, AutoFuseAttrs *attr) {
  for (size_t index = 0U; index < output_desc_tensor_attr->axis.size(); index++) {
    if ((output_desc_tensor_attr->repeats[index] == kSymbolOne) &&
        (output_desc_tensor_attr->strides[index] == kSymbolZero)) {
      auto graph_attr = graph->GetAttrsGroup<AscGraphAttr>();
      GE_ASSERT_NOTNULL(graph_attr);
      auto axis_id = output_desc_tensor_attr->axis[index];
      for (const auto &graph_axis : graph_attr->axis) {
        if ((graph_axis->id == axis_id) && (graph_axis->size != kSymbolOne)) {
          GELOGI("node: %s(%s) have reduction node: %s(%s).", node->GetNamePtr(), node->GetType().c_str(),
                 asc_node->GetNamePtr(), asc_node->GetType().c_str());
          GetInterAttrs(attr).fuse_type |= (1UL << static_cast<uint64_t>(loop::FuseType::kReduction));
          break;
        }
      }
    }
  }
  return SUCCESS;
}

Status CompleteAutoFuseAttr(const NodePtr &node) {
  auto op_desc = node->GetOpDescBarePtr();
  GE_ASSERT_NOTNULL(op_desc);
  auto attr = op_desc->GetOrCreateAttrsGroup<AutoFuseAttrs>();
  GE_ASSERT_NOTNULL(attr);
  auto asc_graph = attr->GetAscGraph();
  GE_ASSERT_NOTNULL(asc_graph);
  const auto graph = AscGraphUtils::GetComputeGraph(*asc_graph);
  GetInterAttrs(attr).fuse_type = (1UL << static_cast<uint64_t>(loop::FuseType::kPointwise));

  for (auto &asc_node : graph->GetAllNodes()) {
    if (asc_node->GetType() == kTransposeType) {
      GetInterAttrs(attr).fuse_type |= (1UL << static_cast<uint64_t>(loop::FuseType::kTranspose));
      GELOGI("node: %s(%s) have transpose node: %s(%s).", node->GetNamePtr(), node->GetType().c_str(),
             asc_node->GetNamePtr(), asc_node->GetType().c_str());
      continue;
    }
    if (asc_node->GetType() == kConcatType) {
      GetInterAttrs(attr).fuse_type |= (1UL << static_cast<uint64_t>(loop::FuseType::kConcat));
      GELOGI("node: %s(%s) have concat node: %s(%s).", node->GetNamePtr(), node->GetType().c_str(),
             asc_node->GetNamePtr(), asc_node->GetType().c_str());
      continue;
    }
    GE_ASSERT_NOTNULL(asc_node);
    auto asc_node_op_desc = asc_node->GetOpDesc();
    GE_ASSERT_NOTNULL(asc_node_op_desc);

    for (auto &output_desc : asc_node_op_desc->GetAllOutputsDescPtr()) {
      GE_ASSERT_NOTNULL(output_desc);
      auto output_desc_tensor_attr = output_desc->GetAttrsGroup<AscTensorAttr>();
      GE_ASSERT_NOTNULL(output_desc_tensor_attr);
      GE_ASSERT_TRUE(output_desc_tensor_attr->axis.size() == output_desc_tensor_attr->repeats.size());
      GE_ASSERT_TRUE(output_desc_tensor_attr->axis.size() == output_desc_tensor_attr->strides.size());
      // 如果tensor的repeat是1，stride是0，且graph上对应的轴size不为1，说明是reduce node
      GE_ASSERT_SUCCESS(FindReduceType(node, asc_node, graph, output_desc_tensor_attr, attr));
    }
  }

  return SUCCESS;
}

bool IsProduct(const ge::Expression &target, const std::deque<ge::Expression> &vec, uint32_t &size) {
  ge::Expression product = kSymbolOne;
  for (size_t i = 0U; i < vec.size(); ++i) {
    product = product * vec[i];
    if (target == product) {
      size = ++i;
      return true;
    }
  }
  return false;
}

/*
根据两个graph的轴大小找到拆封轴和映射关系
图1：std::vector<int> graph1 = {6, 4, 5}; // s0 * s1, s2, s3
图2：std::vector<int> graph2 = {2, 3, 20}; // s0, s1, s2 * s3
输出：base: 2 3 4 5
输出：node1_map:
 6: 0 1
 4: 2
 5: 3
输出：node2_map:
 2: 0
 3: 1
 20: 2 3
*/
bool FindSplitAxisMap(const std::vector<ge::Expression> &node1_size, const std::vector<int64_t> &node1_axis,
                      const std::vector<ge::Expression> &node2_size, const std::vector<int64_t> &node2_axis,
                      AxisMapInfo &map_info) {
  std::deque<ge::Expression> node1_deque(node1_size.begin(), node1_size.end());
  std::deque<ge::Expression> node2_deque(node2_size.begin(), node2_size.end());
  uint32_t node1_index = 0U;
  uint32_t node2_index = 0U;
  uint32_t base_index = 0U;

  auto process_deque = [&map_info, &base_index](
                           std::deque<ge::Expression> &source_deque, std::deque<ge::Expression> &target_deque,
                           const std::vector<int64_t> &source_axis, const std::vector<int64_t> &target_axis,
                           const std::vector<AxisPtr> &source_node_axis, const std::vector<AxisPtr> &target_node_axis,
                           std::unordered_map<int64_t, std::vector<int64_t>> &source_map, uint32_t &source_index,
                           std::unordered_map<int64_t, std::vector<int64_t>> &target_map,
                           uint32_t &target_index) -> bool {
    while (!source_deque.empty()) {
      uint32_t size = 0U;
      if (target_deque.empty()) {
        map_info.base.push_back(source_deque.front());
        map_info.base_axis.push_back(source_node_axis[source_index]);
        source_map[source_axis[source_index]].push_back(base_index++);
        source_index++;
        source_deque.pop_front();
        continue;
      }
      if (IsProduct(source_deque.front(), target_deque, size)) {
        for (uint32_t j = 0U; j < size; ++j) {
          map_info.base.push_back(target_deque[j]);
          map_info.base_axis.push_back(target_node_axis[target_index]);
          target_map[target_axis[target_index]].push_back(base_index);
          source_map[source_axis[source_index]].push_back(base_index);
          base_index++;
          target_index++;
        }
        source_index++;
        target_deque.erase(target_deque.begin(), target_deque.begin() + size);
        source_deque.pop_front();
        return true;
      } else {
        return false;
      }
    }
    return true;
  };

  while (!node1_deque.empty() || !node2_deque.empty()) {
    bool found = false;
    found = process_deque(node1_deque, node2_deque, node1_axis, node2_axis, map_info.node1_axis, map_info.node2_axis,
                          map_info.node1_map, node1_index, map_info.node2_map, node2_index);
    if (found && !node1_deque.empty()) {
      continue;
    }

    found = process_deque(node2_deque, node1_deque, node2_axis, node1_axis, map_info.node2_axis, map_info.node2_axis,
                          map_info.node2_map, node2_index, map_info.node1_map, node1_index);
    if (!found) {
      return false;
    }
  }
  return true;
}

Status UpdateSchedAxis(const std::unordered_map<int64_t, std::vector<int64_t>> &node_map, std::vector<int64_t> &axis) {
  std::vector<int64_t> temp;
  for (const auto &key : axis) {
    auto iter = node_map.find(key);
    if (iter != node_map.end()) {
      temp.insert(temp.end(), iter->second.begin(), iter->second.end());
    } else {
      return FAILED;
    }
  }
  axis = temp;
  return SUCCESS;
}

Status UpdateTensorRepeats(const std::unordered_map<int64_t, std::vector<int64_t>> &node_map,
                           const std::vector<int64_t> &axis, const std::vector<ge::Expression> &base,
                           std::vector<ge::Expression> &repeats) {
  std::vector<ge::Expression> temp;
  auto origin_index = 0U;
  for (const auto &key : axis) {
    auto iter = node_map.find(key);
    if (iter != node_map.end()) {
      // 如果只有一个映射关系，说明不是拆轴，这个时候使用元素轴信息，reduce场景下base信息size是1，不是真正的轴大小
      if (iter->second.size() == 1U) {
        temp.push_back(repeats[origin_index]);
        origin_index++;
        continue;
      }
      for (const auto index : iter->second) {
        GE_ASSERT_TRUE(static_cast<size_t>(index) < base.size());
        temp.push_back(base[static_cast<size_t>(index)]);
      }
    } else {
      return FAILED;
    }
    origin_index++;
  }
  repeats = temp;
  return SUCCESS;
}

// 根据 node_map 和 axis 的映射关系，将 strides 向量中的每个步长表达式拆分为多个子表达式，并更新 strides
Status UpdateTensorStrides(const std::unordered_map<int64_t, std::vector<int64_t>> &node_map,
                           const std::vector<int64_t> &axis, const std::vector<ge::Expression> &base,
                           std::vector<ge::Expression> &strides) {
  auto stride_index = 0U;
  std::vector<ge::Expression> temp;
  for (const auto &key : axis) {
    auto iter = node_map.find(key);
    if (iter != node_map.end()) {
      if (iter->second.size() == 1U) {
        temp.push_back(strides[stride_index]);
        stride_index++;
        continue;
      }
      GE_ASSERT_TRUE(iter->second.size() > 0U);
      std::vector<ge::Expression> split_stride;
      ge::Expression cur_stride = strides[stride_index];
      // 根据stride计算规则，需要反序计算
      for (auto index = 0U; index < iter->second.size(); index++) {
        auto sub_index = iter->second.size() - 1U - index;
        GE_ASSERT_TRUE(static_cast<size_t>(iter->second[sub_index]) < base.size());
        split_stride.push_back(cur_stride);
        cur_stride = cur_stride * base[static_cast<size_t>(iter->second[sub_index])];
      }
      std::reverse(split_stride.begin(), split_stride.end());
      temp.insert(temp.end(), split_stride.begin(), split_stride.end());
      stride_index++;
    } else {
      return FAILED;
    }
  }
  strides = temp;
  return SUCCESS;
}

Status UpdateGraphAxis(const std::unordered_map<int64_t, std::vector<int64_t>> &node_map,
                       const std::vector<ge::Expression> &base, const std::vector<AxisPtr> &base_axis,
                       std::vector<AxisPtr> &axis) {
  std::vector<AxisPtr> temp;
  for (const auto &key : axis) {
    auto iter = node_map.find(key->id);
    if (iter != node_map.end()) {
      if (iter->second.size() == 1U) {
        auto graph_axis = ComGraphMakeShared<Axis>();
        GE_ASSERT_NOTNULL(graph_axis);
        *graph_axis = *key;
        graph_axis->id = iter->second[0];
        temp.push_back(graph_axis);
        continue;
      }
      for (const auto index : iter->second) {
        GE_ASSERT_TRUE(static_cast<size_t>(index) < base.size());
        auto graph_axis = ComGraphMakeShared<Axis>();
        GE_ASSERT_NOTNULL(graph_axis);
        // 轴的信息还是需要继承的，比如轴名
        *graph_axis = *base_axis[index];
        graph_axis->id = index;
        graph_axis->size = base[static_cast<size_t>(index)];
        temp.push_back(graph_axis);
      }
    } else {
      return FAILED;
    }
  }
  axis = temp;
  return SUCCESS;
}

Status GetGraphAxis(const NodePtr &node, const std::vector<int64_t> &axis, std::vector<AxisPtr> &node_axis) {
  ComputeGraphPtr graph;
  GE_ASSERT_SUCCESS(BackendUtils::GetNodeFusedGraph(node, graph));
  auto graph_attr = graph->GetAttrsGroup<AscGraphAttr>();
  GE_ASSERT_NOTNULL(graph_attr);

  for (const auto axis_id : axis) {
    for (auto &axis_info : graph_attr->axis) {
      if (axis_id == axis_info->id) {
        node_axis.push_back(axis_info);
      }
    }
  }
  GE_ASSERT_TRUE(node_axis.size() == axis.size());
  return SUCCESS;
}

// 根据轴映射关系，尝试拆轴
Status SplitSubGraphAxisInfo(const ComputeGraphPtr &graph,
                             const std::unordered_map<int64_t, std::vector<int64_t>> &node_map,
                             const std::vector<ge::Expression> &base, const std::vector<AxisPtr> &base_axis) {
  for (auto &asc_node : graph->GetAllNodes()) {
    GE_ASSERT_NOTNULL(asc_node);
    auto asc_node_op_desc = asc_node->GetOpDesc();
    GE_ASSERT_NOTNULL(asc_node_op_desc);
    AscNodeAttr *asc_node_attr = asc_node_op_desc->GetAttrsGroup<AscNodeAttr>();
    GE_ASSERT_NOTNULL(asc_node_attr);
    GE_ASSERT_SUCCESS(UpdateSchedAxis(node_map, asc_node_attr->sched.axis));

    for (auto &output_desc : asc_node_op_desc->GetAllOutputsDescPtr()) {
      GE_ASSERT_NOTNULL(output_desc);
      auto output_desc_tensor_attr = output_desc->GetAttrsGroup<AscTensorAttr>();
      GE_ASSERT_NOTNULL(output_desc_tensor_attr);
      GE_ASSERT_TRUE(output_desc_tensor_attr->axis.size() == output_desc_tensor_attr->repeats.size());
      GE_ASSERT_TRUE(output_desc_tensor_attr->axis.size() == output_desc_tensor_attr->strides.size());
      GE_ASSERT_SUCCESS(
          UpdateTensorRepeats(node_map, output_desc_tensor_attr->axis, base, output_desc_tensor_attr->repeats));
      GE_ASSERT_SUCCESS(
          UpdateTensorStrides(node_map, output_desc_tensor_attr->axis, base, output_desc_tensor_attr->strides));
      GE_ASSERT_SUCCESS(UpdateSchedAxis(node_map, output_desc_tensor_attr->axis));
    }
  }
  auto graph_attr = graph->GetAttrsGroup<AscGraphAttr>();
  GE_ASSERT_NOTNULL(graph_attr);
  GE_ASSERT_SUCCESS(UpdateGraphAxis(node_map, base, base_axis, graph_attr->axis));
  for (auto &axis_info : graph_attr->axis) {
    GELOGD("after split axis info: axis name(%s), axis id(%ld), axis size(%s), graph name(%s).",
           axis_info->name.c_str(), axis_info->id, std::string(axis_info->size.Str().get()).c_str(),
           graph->GetName().c_str());
  }
  return SUCCESS;
}

Status GetPreNodeAndAnchor(const NodePtr &node, const int32_t index, NodePtr &peer_node,
                           InDataAnchorPtr &in_anchor) {
  GE_ASSERT_TRUE(node->GetAllInDataAnchors().size() > static_cast<size_t>(index));
  in_anchor = node->GetAllInDataAnchors().at(index);
  GE_ASSERT_NOTNULL(in_anchor);
  const auto &peer_out_anchor = in_anchor->GetPeerOutAnchor();
  GE_ASSERT_NOTNULL(peer_out_anchor);
  peer_node = peer_out_anchor->GetOwnerNode();
  GE_ASSERT_NOTNULL(peer_node);
  GELOGD("get node %s(%s) pre node %s(%s).", node->GetNamePtr(), node->GetType().c_str(), peer_node->GetNamePtr(),
         peer_node->GetType().c_str());
  return SUCCESS;
}

Status GetSubgraphOutputIndex(const NodePtr &parent_node, const InDataAnchorPtr &peer_in_anchor, uint32_t &anchor_index,
                              uint32_t &node_index) {
  anchor_index = 0U;
  node_index = 0U;
  for (auto node_output = 0U; node_output < parent_node->GetAllOutDataAnchorsSize(); node_output++) {
    const auto node_out_anchor = parent_node->GetOutDataAnchor(node_output);
    GE_ASSERT_NOTNULL(node_out_anchor);
    for (const auto &node_peer_anchor : node_out_anchor->GetPeerInDataAnchors()) {
      if (node_peer_anchor == peer_in_anchor) {
        return SUCCESS;
      }
      node_index++;
    }
    if (node_out_anchor->GetPeerInDataAnchors().empty()) {
      node_index++;
    }
    anchor_index++;
  }
  return FAILED;
}

Status GetPreAscNode(const NodePtr &parent_node, const InDataAnchorPtr &peer_in_anchor, NodePtr &asc_node) {
  auto anchor_index = 0U;
  auto node_index = 0U;
  GE_ASSERT_SUCCESS(GetSubgraphOutputIndex(parent_node, peer_in_anchor, anchor_index, node_index));
  auto autofuse_attr = BackendUtils::GetNodeAutoFuseAttr(parent_node);
  GE_ASSERT_NOTNULL(autofuse_attr);
  GELOGI("node: %s, output num=%zu, node_index=%u.", parent_node->GetName().c_str(),
         GetInterAttrs(autofuse_attr).fused_subgraph_outputs.size(), node_index);
  const auto &subgraph_output_nodes = GetInterAttrs(autofuse_attr).fused_subgraph_outputs;
  GE_ASSERT_TRUE(subgraph_output_nodes.size() > node_index);
  auto output_node = subgraph_output_nodes.at(node_index);
  auto asc_node_in_anchor = output_node->GetInDataAnchor(0);
  GE_ASSERT_NOTNULL(asc_node_in_anchor);
  auto in_anchor_peer = asc_node_in_anchor->GetPeerOutAnchor();
  GE_ASSERT_NOTNULL(in_anchor_peer);
  asc_node = in_anchor_peer->GetOwnerNode();
  GELOGD("get pre asc node %s(%s) node_index=%u.", asc_node->GetNamePtr(), asc_node->GetType().c_str(), node_index);
  return SUCCESS;
}

Status GetPreAscNodeAttrs(const NodePtr &parent_node, const InDataAnchorPtr &peer_in_anchor, std::vector<int64_t> &axis,
                          std::vector<ge::Expression> &repeats) {
  NodePtr asc_node;
  GE_ASSERT_SUCCESS(GetPreAscNode(parent_node, peer_in_anchor, asc_node));
  GE_ASSERT_NOTNULL(asc_node);
  auto asc_node_op_desc = asc_node->GetOpDesc();
  GE_ASSERT_NOTNULL(asc_node_op_desc);
  auto asc_node_output_desc = asc_node_op_desc->MutableOutputDesc(0);
  GE_ASSERT_NOTNULL(asc_node_output_desc);
  auto asc_node_output_tensor_attr = asc_node_output_desc->GetAttrsGroup<AscTensorAttr>();
  GE_ASSERT_NOTNULL(asc_node_output_tensor_attr);
  repeats = asc_node_output_tensor_attr->repeats;
  axis = asc_node_output_tensor_attr->axis;
  GE_ASSERT_TRUE(axis.size() == repeats.size());
  return SUCCESS;
}

Status GetPreNodeAttrs(const NodePtr &node, const int32_t index, std::vector<int64_t> &axis,
                       std::vector<ge::Expression> &repeats) {
  NodePtr peer_node;
  InDataAnchorPtr in_anchor;
  GE_ASSERT_SUCCESS(GetPreNodeAndAnchor(node, index, peer_node, in_anchor));

  if (peer_node->GetType() == kAscBackendType) {
    ComputeGraphPtr graph;
    GE_ASSERT_SUCCESS(BackendUtils::GetNodeFusedGraph(peer_node, graph));
    GE_ASSERT_SUCCESS(BackendUtils::UpdateSubgraphOutputAttr(graph, peer_node));
    GE_ASSERT_SUCCESS(GetPreAscNodeAttrs(peer_node, in_anchor, axis, repeats));
  } else {
    // nothing, 共同输入是普通ge node，没有axis和repeats属性
  }
  return SUCCESS;
}

Status GetPreStoreNode(const NodePtr &node, const int32_t index, NodePtr &store_node) {
  NodePtr peer_node;
  InDataAnchorPtr in_anchor;
  GE_ASSERT_SUCCESS(GetPreNodeAndAnchor(node, index, peer_node, in_anchor));
  ComputeGraphPtr graph;
  GE_ASSERT_SUCCESS(BackendUtils::GetNodeFusedGraph(peer_node, graph));
  GE_ASSERT_SUCCESS(BackendUtils::UpdateSubgraphOutputAttr(graph, peer_node));
  GE_ASSERT_SUCCESS(GetPreAscNode(peer_node, in_anchor, store_node));
  GE_ASSERT_NOTNULL(store_node);
  return SUCCESS;
}

Status GetCurAscNodeAttrs(const NodePtr &parent_node, const int32_t index, std::vector<int64_t> &axis,
                          std::vector<ge::Expression> &repeats) {
  ComputeGraphPtr graph;
  GE_ASSERT_SUCCESS(BackendUtils::GetNodeFusedGraph(parent_node, graph));
  const auto subgraph_input_nodes = graph->GetInputNodes();
  GE_ASSERT_TRUE(subgraph_input_nodes.size() > static_cast<size_t>(index));
  auto data_node = subgraph_input_nodes.at(index);
  GE_ASSERT_NOTNULL(data_node);
  GELOGD("get cur node %s(%s) index=%d.", data_node->GetNamePtr(), data_node->GetType().c_str(), index);
  const auto load_node = BackendUtils::GetDataNextNode(data_node);
  GE_ASSERT_NOTNULL(load_node);
  auto node_op_desc = load_node->GetOpDesc();
  GE_ASSERT_NOTNULL(node_op_desc);
  auto node_output_desc = node_op_desc->MutableOutputDesc(0);
  GE_ASSERT_NOTNULL(node_output_desc);
  auto node_tensor_attr = node_output_desc->GetAttrsGroup<AscTensorAttr>();
  GE_ASSERT_NOTNULL(node_tensor_attr);
  repeats = node_tensor_attr->repeats;
  axis = node_tensor_attr->axis;
  GE_ASSERT_TRUE(axis.size() == repeats.size());
  return SUCCESS;
}

Status GetCurAscLoadNode(const ComputeGraphPtr &graph, const int32_t index, NodePtr &load_node) {
  const auto subgraph_input_nodes = graph->GetInputNodes();
  GE_ASSERT_TRUE(subgraph_input_nodes.size() > static_cast<size_t>(index));
  auto data_node = subgraph_input_nodes.at(index);
  GE_ASSERT_NOTNULL(data_node);
  GELOGD("get cur node %s(%s) index=%d.", data_node->GetNamePtr(), data_node->GetType().c_str(), index);
  load_node = BackendUtils::GetDataNextNode(data_node);
  GE_ASSERT_NOTNULL(load_node);
  return SUCCESS;
}

Status RemoveTransposeOp(const ComputeGraphPtr &graph) {
  std::vector<NodePtr> del_nodes;
  for (const auto &node : graph->GetAllNodes()) {
    if (node->GetType() == kTransposeType) {
      del_nodes.push_back(node);
    }
  }
  for (const auto &node : del_nodes) {
    const auto src_anchor = node->GetInDataAnchor(0)->GetPeerOutAnchor();
    GE_ASSERT_GRAPH_SUCCESS(ge::GraphUtils::RemoveEdge(src_anchor, node->GetInDataAnchor(0)));
    for (const auto &dst_anchor : node->GetOutDataAnchor(0)->GetPeerInDataAnchors()) {
      GE_ASSERT_GRAPH_SUCCESS(ge::GraphUtils::RemoveEdge(node->GetOutDataAnchor(0), dst_anchor));
      GE_ASSERT_GRAPH_SUCCESS(ge::GraphUtils::AddEdge(src_anchor, dst_anchor));
    }

    GELOGD("Remove node %s %s from asc_graph:%s.", node->GetName().c_str(), node->GetType().c_str(),
           graph->GetName().c_str());
    GE_ASSERT_GRAPH_SUCCESS(GraphUtils::RemoveJustNode(graph, node), "[Remove][JustNode] failed, graph:%s, node:%s.",
                            graph->GetName().c_str(), node->GetName().c_str());
    NodeUtils::UnlinkAll(*node);
  }
  return SUCCESS;
}

template <typename Container, typename ValueType>
size_t FindIndex(const Container &container, const ValueType &value) {
  auto it = std::find(container.begin(), container.end(), value);
  if (it == container.end()) {
    return static_cast<size_t>(-1);
  }
  return std::distance(container.begin(), it);
}

Status SwapSchedAxis(const std::vector<std::pair<int64_t, int64_t>> &transpose_info, std::vector<int64_t> &sched_axis) {
  if (sched_axis.empty()) {
    return SUCCESS;
  }
  for (const auto info : transpose_info) {
    auto index1 = FindIndex(sched_axis, info.first);
    if (index1 == static_cast<size_t>(-1)) {
      return FAILED;
    }

    auto index2 = FindIndex(sched_axis, info.second);
    if (index2 == static_cast<size_t>(-1)) {
      return FAILED;
    }
    std::swap(sched_axis[index1], sched_axis[index2]);
  }
  return SUCCESS;
}

Status SwapTensorInfo(const std::vector<std::pair<int64_t, int64_t>> &transpose_info, const std::vector<int64_t> &axis,
                      std::vector<ge::Expression> &data) {
  if (axis.empty()) {
    return SUCCESS;
  }
  for (const auto info : transpose_info) {
    auto index1 = FindIndex(axis, info.first);
    if (index1 == static_cast<size_t>(-1)) {
      return FAILED;
    }

    auto index2 = FindIndex(axis, info.second);
    if (index2 == static_cast<size_t>(-1)) {
      return FAILED;
    }
    std::swap(data[index1], data[index2]);
  }
  return SUCCESS;
}

Status SwapGraphAxis(const std::vector<std::pair<int64_t, int64_t>> &transpose_info, std::vector<AxisPtr> &axis) {
  if (axis.empty()) {
    return SUCCESS;
  }
  for (const auto info : transpose_info) {
    auto find_index = [&axis](const auto &value) -> size_t {
      auto it =
          std::find_if(axis.begin(), axis.end(), [value](const AxisPtr &axis_ptr) { return axis_ptr->id == value; });
      if (it == axis.end()) {
        return static_cast<size_t>(-1);
      }
      return std::distance(axis.begin(), it);
    };

    auto index1 = find_index(info.first);
    if (index1 == static_cast<size_t>(-1)) {
      return FAILED;
    }

    auto index2 = find_index(info.second);
    if (index2 == static_cast<size_t>(-1)) {
      return FAILED;
    }
    std::swap(axis[index1], axis[index2]);
  }
  return SUCCESS;
}

Status UpdateContinueStrides(const std::vector<ge::Expression> &repeats, std::vector<ge::Expression> &strides) {
  auto size = repeats.size();
  if (size > 0U) {
    strides[size - 1U] = kSymbolOne;
    for (auto index = 0U; index < size - 1U; index++) {
      auto sub_index = size - 1U - index;
      strides[sub_index - 1U] = repeats[sub_index] * strides[sub_index];
    }
    for (auto index = 0U; index < size - 1U; index++) {
      if (repeats[index] == kSymbolOne) {
        strides[index] = kSymbolZero;
      }
    }
  }
  return SUCCESS;
}

bool CheckValidTranspose(const ComputeGraphPtr &graph, const std::vector<std::pair<int64_t, int64_t>> &transpose_info) {
  auto graph_attr = graph->GetAttrsGroup<AscGraphAttr>();
  GE_ASSERT_NOTNULL(graph_attr);
  const auto &axis = graph_attr->axis;

  auto find_axis = [&axis](const int64_t id) -> bool {
    auto it = std::find_if(axis.begin(), axis.end(), [id](const AxisPtr &axis_ptr) { return axis_ptr->id == id; });
    return it != axis.end();
  };

  for (const auto &info : transpose_info) {
    if (!find_axis(info.first)) {
      return false;
    }

    if (!find_axis(info.second)) {
      return false;
    }
  }

  return true;
}

Status ApplyTransposeOp(const ComputeGraphPtr &graph, const std::vector<std::pair<int64_t, int64_t>> &transpose_info) {
  for (auto &asc_node : graph->GetAllNodes()) {
    if ((asc_node->GetType() == kLoadType) || (asc_node->GetType() == kStoreType) ||
        (asc_node->GetType() == kOutputType)) {
      continue;
    }

    GE_ASSERT_NOTNULL(asc_node);
    auto asc_node_op_desc = asc_node->GetOpDesc();
    GE_ASSERT_NOTNULL(asc_node_op_desc);
    AscNodeAttr *asc_node_attr = asc_node_op_desc->GetAttrsGroup<AscNodeAttr>();
    GE_ASSERT_NOTNULL(asc_node_attr);
    GE_ASSERT_SUCCESS(SwapSchedAxis(transpose_info, asc_node_attr->sched.axis));
    for (auto &output_desc : asc_node_op_desc->GetAllOutputsDescPtr()) {
      GE_ASSERT_NOTNULL(output_desc);
      auto output_desc_tensor_attr = output_desc->GetAttrsGroup<AscTensorAttr>();
      GE_ASSERT_NOTNULL(output_desc_tensor_attr);
      GE_ASSERT_TRUE(output_desc_tensor_attr->axis.size() == output_desc_tensor_attr->repeats.size());
      GE_ASSERT_TRUE(output_desc_tensor_attr->axis.size() == output_desc_tensor_attr->strides.size());
      GELOGD("swap before tensor: repeats(%s), strides(%s), axis(%s).",
             AutofuseUtils::VectorToStr(output_desc_tensor_attr->repeats).c_str(),
             AutofuseUtils::VectorToStr(output_desc_tensor_attr->strides).c_str(),
             AutofuseUtils::VectorToStr(output_desc_tensor_attr->axis).c_str());
      GE_ASSERT_SUCCESS(
          SwapTensorInfo(transpose_info, output_desc_tensor_attr->axis, output_desc_tensor_attr->repeats));
      GE_ASSERT_SUCCESS(
          SwapTensorInfo(transpose_info, output_desc_tensor_attr->axis, output_desc_tensor_attr->strides));
      GE_ASSERT_SUCCESS(UpdateContinueStrides(output_desc_tensor_attr->repeats, output_desc_tensor_attr->strides));
      GE_ASSERT_SUCCESS(SwapSchedAxis(transpose_info, output_desc_tensor_attr->axis));
      GELOGD("swap after tensor: repeats(%s), strides(%s), axis(%s).",
             AutofuseUtils::VectorToStr(output_desc_tensor_attr->repeats).c_str(),
             AutofuseUtils::VectorToStr(output_desc_tensor_attr->strides).c_str(),
             AutofuseUtils::VectorToStr(output_desc_tensor_attr->axis).c_str());
    }
  }
  auto graph_attr = graph->GetAttrsGroup<AscGraphAttr>();
  GE_ASSERT_NOTNULL(graph_attr);
  for (auto &axis_info : graph_attr->axis) {
    GELOGD("swap before axis info: axis name(%s), axis id(%ld), axis size(%s).", axis_info->name.c_str(), axis_info->id,
           std::string(axis_info->size.Str().get()).c_str());
  }
  GE_ASSERT_SUCCESS(SwapGraphAxis(transpose_info, graph_attr->axis));
  for (auto &axis_info : graph_attr->axis) {
    GELOGD("swap after axis info: axis name(%s), axis id(%ld), axis size(%s).", axis_info->name.c_str(), axis_info->id,
           std::string(axis_info->size.Str().get()).c_str());
  }
  return SUCCESS;
}

template <typename GetNextNodeFunc>
Status GetTransposeInfo(NodePtr &node, std::vector<std::pair<int64_t, int64_t>> &transpose_info,
                        const std::string &node_type, GetNextNodeFunc get_next_node) {
  NodePtr cur_node = node;
  std::vector<int64_t> axis;
  while ((cur_node->GetType() == node_type) || (cur_node->GetType() == kBroadcastType) ||
         (cur_node->GetType() == kTransposeType)) {
    const auto next_node = get_next_node(cur_node);
    GE_ASSERT_NOTNULL(next_node);
    auto node_op_desc = cur_node->GetOpDesc();
    GE_ASSERT_NOTNULL(node_op_desc);
    auto node_output_desc = node_op_desc->MutableOutputDesc(0);
    GE_ASSERT_NOTNULL(node_output_desc);
    auto node_tensor_attr = node_output_desc->GetAttrsGroup<AscTensorAttr>();
    GE_ASSERT_NOTNULL(node_tensor_attr);
    GELOGD("node name:%s(%s) sched axis(%s)", cur_node->GetName().c_str(), cur_node->GetType().c_str(),
           AutofuseUtils::VectorToStr(node_tensor_attr->axis).c_str());
    if (cur_node->GetType() != kTransposeType) {
      axis = node_tensor_attr->axis;
      cur_node = next_node;
      continue;
    }
    GE_ASSERT_TRUE(axis.size() == node_tensor_attr->axis.size());
    for (auto index = 0U; index < axis.size(); index++) {
      if (axis[index] != node_tensor_attr->axis[index]) {
        transpose_info.push_back(std::make_pair(axis[index], node_tensor_attr->axis[index]));
        break;
      }
    }
    axis = node_tensor_attr->axis;
    cur_node = next_node;
  }
  return SUCCESS;
}

Status GetLoadTransposeInfo(NodePtr &load_node, std::vector<std::pair<int64_t, int64_t>> &transpose_info) {
  return GetTransposeInfo(load_node, transpose_info, kLoadType, [](NodePtr cur_node) -> NodePtr {
    auto out_anchor = cur_node->GetOutDataAnchor(0);
    GE_ASSERT_NOTNULL(out_anchor);
    auto out_size = out_anchor->GetPeerInDataAnchors().size();
    GE_ASSERT_TRUE(out_size > 0U);
    auto out_anchor_peer = out_anchor->GetPeerInDataAnchors().at(0);
    GE_ASSERT_NOTNULL(out_anchor_peer);
    return out_anchor_peer->GetOwnerNode();
  });
}

Status GetStoreTransposeInfo(NodePtr &store_node, std::vector<std::pair<int64_t, int64_t>> &transpose_info) {
  return GetTransposeInfo(store_node, transpose_info, kStoreType, [](NodePtr cur_node) -> NodePtr {
    auto in_anchor = cur_node->GetInDataAnchor(0);
    GE_ASSERT_NOTNULL(in_anchor);
    auto out_anchor_peer = in_anchor->GetPeerOutAnchor();
    GE_ASSERT_NOTNULL(out_anchor_peer);
    return out_anchor_peer->GetOwnerNode();
  });
}

// 根据graph的链接关系变换ascgraph循环轴，如果有垂直融合通过变换前序graph的循环轴，load不变，其他都变换；
// 水平融合变换两个graph
Status TuningSubgraphTransposeAxis(const NodePtr &node2, const ComputeGraphPtr &graph1, const ComputeGraphPtr &graph2,
                                   const NodeFuseInfo &fuse_info) {
  std::vector<std::pair<int64_t, int64_t>> transpose_info;
  NodePtr load_node;
  NodePtr store_node;

  GE_ASSERT_SUCCESS(asc_adapt::TorchFallback(graph1));
  GE_ASSERT_SUCCESS(asc_adapt::TorchFallback(graph2));
  if (!fuse_info.GetNode1ToNode2LinkMap().empty()) {
    for (const auto &subgraph_link : fuse_info.GetNode1ToNode2LinkMap()) {
      // 先保证前序node的store和循环轴一致
      GE_ASSERT_SUCCESS(GetPreStoreNode(node2, subgraph_link.second, store_node));
      GE_ASSERT_SUCCESS(GetStoreTransposeInfo(store_node, transpose_info));
      if (!transpose_info.empty()) {
        GE_ASSERT_SUCCESS(ApplyTransposeOp(graph1, transpose_info));
      }
      transpose_info.clear();
      // 把后续的transpose更新到前序
      GE_ASSERT_SUCCESS(GetCurAscLoadNode(graph2, subgraph_link.second, load_node));
      GE_ASSERT_SUCCESS(GetLoadTransposeInfo(load_node, transpose_info));
      GELOGD("graph %s get transpose info %s.", graph2->GetName().c_str(),
             AutofuseUtils::VectorPairToStr(transpose_info).c_str());
      if (transpose_info.empty()) {
        return SUCCESS;
      }
      // 校验transpose能否在需要变化的graph上找到对应的轴
      if (!CheckValidTranspose(graph1, transpose_info)) {
        GELOGD("graph %s can't find transpose aixs by graph %s.", graph1->GetName().c_str(), graph2->GetName().c_str());
        return FAILED;
      }
      GE_ASSERT_SUCCESS(ApplyTransposeOp(graph1, transpose_info));
      GE_ASSERT_SUCCESS(RemoveTransposeOp(graph1));
      GE_ASSERT_SUCCESS(RemoveTransposeOp(graph2));
      break;
    }
  } else {
    // 水平融合是两个图都需要变换
    for (const auto &same_input : fuse_info.GetSameInputMap()) {
      auto process_transpose = [&](const ComputeGraphPtr &graph, const int32_t input_index) -> Status {
        transpose_info.clear();
        GE_ASSERT_SUCCESS(GetCurAscLoadNode(graph, input_index, load_node));
        GE_ASSERT_SUCCESS(GetLoadTransposeInfo(load_node, transpose_info));
        GELOGD("graph %s get transpose info %s.", graph->GetName().c_str(),
               AutofuseUtils::VectorPairToStr(transpose_info).c_str());
        if (!transpose_info.empty()) {
          GE_ASSERT_SUCCESS(ApplyTransposeOp(graph, transpose_info));
          GE_ASSERT_SUCCESS(RemoveTransposeOp(graph));
        }
        return SUCCESS;
      };
      GE_ASSERT_SUCCESS(process_transpose(graph1, same_input.first));
      GE_ASSERT_SUCCESS(process_transpose(graph2, same_input.second));
      break;
    }
  }
  return SUCCESS;
}

Status FlashSubgraphAxis(const NodePtr &node1, const NodePtr &node2, const NodeFuseInfo &fuse_info,
                         AxisMapInfo &map_info) {
  ComputeGraphPtr compute_graph1;
  ComputeGraphPtr compute_graph2;
  GE_ASSERT_SUCCESS(BackendUtils::GetNodeFusedGraph(node1, compute_graph1));
  GE_ASSERT_SUCCESS(BackendUtils::GetNodeFusedGraph(node2, compute_graph2));
  GE_ASSERT_SUCCESS(SplitSubGraphAxisInfo(compute_graph1, map_info.node1_map, map_info.base, map_info.base_axis));
  GE_ASSERT_SUCCESS(SplitSubGraphAxisInfo(compute_graph2, map_info.node2_map, map_info.base, map_info.base_axis));
  GE_ASSERT_SUCCESS(TuningSubgraphTransposeAxis(node2, compute_graph1, compute_graph2, fuse_info));
  // todo, slice反推？
  return SUCCESS;
}

Status GroupMergeCheck(const NodePtr &node1, const NodePtr &node2, const AscGraph &graph1, const AscGraph &graph2) {
  // 判断group merge是否成功
  optimize::autoschedule::AxisGroup axes_group1;
  if (GenAscGraphAxisGroup(graph1, axes_group1) != SUCCESS) {
    GELOGD("node %s(%s) convert group axis failed, can fuse false", node1->GetNamePtr(), node1->GetType().c_str());
    return FAILED;
  }
  optimize::autoschedule::AxisGroup axes_group2;
  if (GenAscGraphAxisGroup(graph2, axes_group2) != SUCCESS) {
    GELOGD("node %s(%s) convert group axis failed, can fuse false", node2->GetNamePtr(), node2->GetType().c_str());
    return FAILED;
  }
  optimize::autoschedule::AxisGroup merged_axes_group;
  if (!BackendUtils::IsCanMergeAxisGroup(axes_group1, axes_group2, merged_axes_group)) {
    GELOGD("node %s(%s) and node %s(%s) axis group merge failed, can fuse false", node1->GetNamePtr(),
           node1->GetType().c_str(), node2->GetNamePtr(), node2->GetType().c_str());
    return FAILED;
  }
  return SUCCESS;
}

Status TryMergeSubgraph(const NodePtr &node1, const NodePtr &node2, const NodeFuseInfo &fuse_info,
                        AxisMapInfo &map_info) {
  // 在canfuse阶段，需要临时拷贝一份ascgraph用来做graph merge，因为不确定是否真的能融合
  auto asc_graph1 = BackendUtils::GetNodeFusedAscGraph(node1);
  GE_ASSERT_NOTNULL(asc_graph1);
  AscGraph temp1_graph(asc_graph1->GetName().c_str());
  temp1_graph.CopyFrom(*asc_graph1);
  auto asc_graph2 = BackendUtils::GetNodeFusedAscGraph(node2);
  GE_ASSERT_NOTNULL(asc_graph2);
  AscGraph temp2_graph(asc_graph2->GetName().c_str());
  temp2_graph.CopyFrom(*asc_graph2);

  const auto compute_graph1 = AscGraphUtils::GetComputeGraph(temp1_graph);
  const auto compute_graph2 = AscGraphUtils::GetComputeGraph(temp2_graph);
  GE_ASSERT_SUCCESS(SplitSubGraphAxisInfo(compute_graph1, map_info.node1_map, map_info.base, map_info.base_axis));
  GE_ASSERT_SUCCESS(SplitSubGraphAxisInfo(compute_graph2, map_info.node2_map, map_info.base, map_info.base_axis));

  auto get_graph_axis = [](const std::vector<AxisPtr> &axis_info_list) -> std::vector<int64_t> {
    std::vector<int64_t> axes;
    for (auto &axis_info : axis_info_list) {
      axes.push_back(axis_info->id);
    }
    return axes;
  };
  auto graph_attr1 = compute_graph1->GetAttrsGroup<AscGraphAttr>();
  GE_ASSERT_NOTNULL(graph_attr1);
  auto graph_attr2 = compute_graph2->GetAttrsGroup<AscGraphAttr>();
  GE_ASSERT_NOTNULL(graph_attr2);
  std::vector<int64_t> axis1 = get_graph_axis(graph_attr1->axis);
  std::vector<int64_t> axis2 = get_graph_axis(graph_attr2->axis);

  GELOGD("get graph axis info, node %s(%s) axis(%s), node %s(%s) axis(%s).", node1->GetNamePtr(),
         node1->GetType().c_str(), AutofuseUtils::VectorToStr(axis1).c_str(), node2->GetNamePtr(),
         node2->GetType().c_str(), AutofuseUtils::VectorToStr(axis2).c_str());

  if (axis1 != axis2) {
    // 判断轴是否是顺序子集关系，子集关系认为也是可以循环合并的，后期schedue adapter补轴实现
    if (!BackendUtils::CheckAxisSubsetRelation(axis1, axis2)) {
      GELOGI("sched axis diffrent and not subset relation, try tuning subgraph transpose axis.");
      // 如果不是循序子集尝试做transpose轴变换
      if (TuningSubgraphTransposeAxis(node2, compute_graph1, compute_graph2, fuse_info) != SUCCESS) {
        GELOGI("tuning subgraph transpose axis failed, can fuse false.");
        return FAILED;
      }
    }
  }

  // 判断group merge是否成功
  if (GroupMergeCheck(node1, node2, temp1_graph, temp2_graph) != SUCCESS) {
    return FAILED;
  }
  return SUCCESS;
}
}  // namespace

Status AscBackendTorchFusionDecider::UnifySubgraphAxis(const NodePtr &node1, const NodePtr &node2,
                                                       const NodeFuseInfo &fuse_info, AxisMapInfo &map_info) {
  std::vector<int64_t> node1_axis;
  std::vector<ge::Expression> node1_size;
  std::vector<int64_t> node2_axis;
  std::vector<ge::Expression> node2_size;
  // 映射只需要选择一个链接关系，优先垂直
  if (!fuse_info.GetNode1ToNode2LinkMap().empty()) {
    for (const auto &subgraph_link : fuse_info.GetNode1ToNode2LinkMap()) {
      GE_ASSERT_SUCCESS(GetPreNodeAttrs(node2, subgraph_link.second, node1_axis, node1_size));
      GELOGD("get node %s(%s) pre store info: index=%d, repeats=%s, axis=%s.", node2->GetNamePtr(),
             node2->GetType().c_str(), subgraph_link.second, AutofuseUtils::VectorToStr(node1_size).c_str(),
             AutofuseUtils::VectorToStr(node1_axis).c_str());
      GE_ASSERT_SUCCESS(GetGraphAxis(node1, node1_axis, map_info.node1_axis));
      GE_ASSERT_SUCCESS(GetCurAscNodeAttrs(node2, subgraph_link.second, node2_axis, node2_size));
      GELOGD("get node %s(%s) cur load info: index=%d, repeats=%s, axis=%s.", node2->GetNamePtr(),
             node2->GetType().c_str(), subgraph_link.second, AutofuseUtils::VectorToStr(node2_size).c_str(),
             AutofuseUtils::VectorToStr(node2_axis).c_str());
      GE_ASSERT_SUCCESS(GetGraphAxis(node2, node2_axis, map_info.node2_axis));
      break;
    }
  } else {
    for (const auto &same_input : fuse_info.GetSameInputMap()) {
      GE_ASSERT_SUCCESS(GetCurAscNodeAttrs(node1, same_input.first, node1_axis, node1_size));
      GELOGD("get node %s(%s) cur load info: index=%d, repeats=%s, axis=%s.", node1->GetNamePtr(),
             node1->GetType().c_str(), same_input.first, AutofuseUtils::VectorToStr(node1_size).c_str(),
             AutofuseUtils::VectorToStr(node1_axis).c_str());
      GE_ASSERT_SUCCESS(GetGraphAxis(node1, node1_axis, map_info.node1_axis));
      GE_ASSERT_SUCCESS(GetCurAscNodeAttrs(node2, same_input.second, node2_axis, node2_size));
      GELOGD("get node %s(%s) cur load info: index=%d, repeats=%s, axis=%s.", node2->GetNamePtr(),
             node2->GetType().c_str(), same_input.second, AutofuseUtils::VectorToStr(node2_size).c_str(),
             AutofuseUtils::VectorToStr(node2_axis).c_str());
      GE_ASSERT_SUCCESS(GetGraphAxis(node2, node2_axis, map_info.node2_axis));
      break;
    }
  }

  if (!FindSplitAxisMap(node1_size, node1_axis, node2_size, node2_axis, map_info)) {
    GELOGD("node %s(%s) and node %s(%s) can't align axis info, can fuse false.", node1->GetNamePtr(),
           node1->GetType().c_str(), node2->GetNamePtr(), node2->GetType().c_str());
    return FAILED;
  }
  GE_ASSERT_TRUE(map_info.base_axis.size() == map_info.base.size());
  GELOGD("node %s(%s) and node %s(%s) unify succ, axis map:%s.", node1->GetNamePtr(), node1->GetType().c_str(),
         node2->GetNamePtr(), node2->GetType().c_str(), map_info.ToString().c_str());
  return SUCCESS;
}

bool AscBackendTorchFusionDecider::CheckFusionStrategy(const NodePtr &node1, const NodePtr &node2) {
  ComputeGraphPtr graph1;
  ComputeGraphPtr graph2;
  GELOGI("AscBackendGraphFuse:can fuse check, node: %s(%s) and node %s(%s).", node1->GetNamePtr(),
         node1->GetType().c_str(), node2->GetNamePtr(), node2->GetType().c_str());

  if (BackendUtils::IsCanFuseBlackList(node1) || BackendUtils::IsCanFuseBlackList(node2)) {
    return false;
  }
  if (!BackendUtils::IsBackendFuseNode(node1) || !BackendUtils::IsBackendFuseNode(node2)) {
    return false;
  }
  GE_ASSERT_SUCCESS(CompleteAutoFuseAttr(node1));
  GE_ASSERT_SUCCESS(CompleteAutoFuseAttr(node2));

  const auto fuse_type = BackendUtils::GetAllFuseType(node1, node2);
  for (const auto fusion_strategy : FusionStrategyRegistry::Instance().Get(fuse_type)) {
    if (fusion_strategy != nullptr) {
      if (!fusion_strategy->CanFuse(node1, node2)) {
        return false;
      }
    }
  }

  GELOGD("dump node:%s(%s) asc subgraph info:", node1->GetNamePtr(), node1->GetType().c_str());
  BackendUtils::DumpAscGraph(node1);
  GELOGD("dump node:%s(%s) asc subgraph info:", node2->GetNamePtr(), node2->GetType().c_str());
  BackendUtils::DumpAscGraph(node2);

  if (!BackendUtils::CanMergeLoopByStrategy(node1, node2)) {
    GELOGI("AscBackendGraphFuse: check AscBackend graph fuse, node: %s(%s) and node %s(%s) can't loop merge.",
           node1->GetNamePtr(), node1->GetType().c_str(), node2->GetNamePtr(), node2->GetType().c_str());
    return false;
  }

  GE_ASSERT_SUCCESS(BackendUtils::GetNodeFusedGraph(node1, graph1));
  GE_ASSERT_SUCCESS(BackendUtils::GetNodeFusedGraph(node2, graph2));
  GE_ASSERT_SUCCESS(BackendUtils::UpdateSubgraphOutputAttr(graph1, node1));
  GE_ASSERT_SUCCESS(BackendUtils::UpdateSubgraphOutputAttr(graph2, node2));
  return true;
}

bool AscBackendTorchFusionDecider::CanFuse(const NodePtr &node1, const NodePtr &node2) {
  // 检查基础融合策略
  if (!CheckFusionStrategy(node1, node2)) {
    return false;
  }
  // 尝试做轴映射，映射成功需要刷新ascgraph，如果无法映射融合失败
  NodeFuseInfo node_fuse_info;
  GE_ASSERT_SUCCESS(node_fuse_info.UpdateNodeFuseInfo(node1, node2));
  AxisMapInfo map_info;
  if (UnifySubgraphAxis(node1, node2, node_fuse_info, map_info) != SUCCESS) {
    GELOGD("node %s(%s) and node %s(%s) can't unify subgraph axis, can fuse false.", node1->GetNamePtr(),
           node1->GetType().c_str(), node2->GetNamePtr(), node2->GetType().c_str());
    return false;
  }

  if (TryMergeSubgraph(node1, node2, node_fuse_info, map_info) != SUCCESS) {
    GELOGD("node %s(%s) and node %s(%s) can't merge axis, can fuse false.", node1->GetNamePtr(),
           node1->GetType().c_str(), node2->GetNamePtr(), node2->GetType().c_str());
    return false;
  }

  GELOGI("AscBackendGraphFuse:node: %s(%s) and node %s(%s) can fuse.", node1->GetNamePtr(), node1->GetType().c_str(),
         node2->GetNamePtr(), node2->GetType().c_str());
  return true;
}

NodePtr AscBackendTorchFusionDecider::Fuse(const NodePtr &node1, const NodePtr &node2) {
  ComputeGraphPtr graph1;
  ComputeGraphPtr graph2;
  NodeFuseInfo node_fuse_info;
  GE_ASSERT_SUCCESS(node_fuse_info.UpdateNodeFuseInfo(node1, node2));
  const auto &orgin_graph = node1->GetOwnerComputeGraph();
  GE_ASSERT_SUCCESS(BackendUtils::GetNodeFusedGraph(node1, graph1));
  GE_ASSERT_SUCCESS(BackendUtils::GetNodeFusedGraph(node2, graph2));
  GELOGI("AscBackendGraphFuse: before fuse AscBackend graph: %s, fuse node: %s(%s) and %s(%s).",
         orgin_graph->GetName().c_str(), node1->GetNamePtr(), node1->GetType().c_str(), node2->GetNamePtr(),
         node2->GetType().c_str());
  ge::GraphUtils::DumpGEGraphToOnnx(*orgin_graph, orgin_graph->GetName() + "_" + node1->GetName() + "_" +
                                                      node2->GetName() + "_AscBackend_fuse_before");
  orgin_graph->Dump();
  GE_ASSERT_SUCCESS(BackendUtils::UpdateSubgraphOutputAttr(graph1, node1));
  GE_ASSERT_SUCCESS(BackendUtils::UpdateSubgraphOutputAttr(graph2, node2));
  AxisMapInfo map_info;
  GE_ASSERT_SUCCESS(UnifySubgraphAxis(node1, node2, node_fuse_info, map_info));
  GE_ASSERT_SUCCESS(FlashSubgraphAxis(node1, node2, node_fuse_info, map_info));
  GELOGD("dump node:%s(%s) asc subgraph split info:", node1->GetNamePtr(), node1->GetType().c_str());
  BackendUtils::DumpAscGraph(node1);
  GELOGD("dump node:%s(%s) asc subgraph split info:", node2->GetNamePtr(), node2->GetType().c_str());
  BackendUtils::DumpAscGraph(node2);
  const auto merged_graph = MergeAscGraphByLoop(graph1, graph2, node1, node2, node_fuse_info);
  GE_ASSERT_NOTNULL(merged_graph);
  auto new_node = FuseNode(node1, node2, merged_graph, node_fuse_info);
  GE_ASSERT_NOTNULL(new_node);
  GELOGI("AscBackendGraphFuse: merged asc graph: %s, parent node: %s(%s).", merged_graph->GetName().c_str(),
         new_node->GetNamePtr(), new_node->GetType().c_str());
  GELOGD("dump node:%s(%s) asc subgraph merged info:", new_node->GetNamePtr(), new_node->GetType().c_str());
  BackendUtils::DumpAscGraph(new_node);
  ge::GraphUtils::DumpGEGraphToOnnx(*merged_graph, new_node->GetName() + "_Asc_subgraph_merged");
  merged_graph->Dump();

  GELOGI("AscBackendGraphFuse: after fuse AscBackend graph: %s, fuse node: %s(%s) and %s(%s).",
         orgin_graph->GetName().c_str(), node1->GetNamePtr(), node1->GetType().c_str(), node2->GetNamePtr(),
         node2->GetType().c_str());
  ge::GraphUtils::DumpGEGraphToOnnx(*orgin_graph, orgin_graph->GetName() + "_" + node1->GetName() + "_" +
                                                      node2->GetName() + "_AscBackend_fuse_after");
  orgin_graph->Dump();
  GE_ASSERT_SUCCESS(BackendUtils::UpdateSubgraphOutputAttr(merged_graph, new_node));
  GE_ASSERT_SUCCESS(UpdateSubgraphAxisAttr(new_node, node1, node2));
  return new_node;
}

REGISTER_FUSION_DECIDER(AscBackendTorchFusionDecider, AutoFuseFwkType::kTorch);
}  // namespace ge
