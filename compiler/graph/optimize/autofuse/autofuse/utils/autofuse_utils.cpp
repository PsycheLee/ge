/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "autofuse_utils.h"
#include <stdexcept>
#include <queue>
#include <numeric>
#include <google/protobuf/text_format.h>
#include "autofuse_attrs.h"
#include "utils/graph_utils.h"
#include "common/ge_common/ge_types.h"
#include "utils/node_utils.h"
#include "can_fuse/backend/backend_utils.h"
#include "graph/detail/model_serialize_imp.h"
#include "attribute_group/attr_group_symbolic_desc.h"

namespace ge {
int64_t AutofuseUtils::GenUniqueNumber() {
  static int64_t number = 0;
  return number++;
}

NodePtr AutofuseUtils::ConvertAscBackendNodeToAscGraphNode(const ComputeGraphPtr compute_graph, const NodePtr &node) {
  auto asc_graph_op_desc = std::make_shared<ge::OpDesc>(node->GetName(), "AscGraph");
  GE_ASSERT_NOTNULL(asc_graph_op_desc);
  auto new_node = compute_graph->AddNode(asc_graph_op_desc);
  GE_ASSERT_NOTNULL(new_node);
  GE_ASSERT_GRAPH_SUCCESS(ge::NodeUtils::AppendInputAnchor(new_node, node->GetAllInDataAnchorsSize()));
  GE_ASSERT_GRAPH_SUCCESS(ge::NodeUtils::AppendOutputAnchor(new_node, node->GetAllOutDataAnchorsSize()));
  GE_ASSERT_SUCCESS(new_node->SetOwnerComputeGraph(compute_graph));
  auto asc_graph = BackendUtils::GetNodeFusedAscGraph(node);
  GE_ASSERT_NOTNULL(asc_graph);
  std::string asc_graph_str;
  GE_ASSERT_SUCCESS(AscGraphUtils::SerializeToReadable(*asc_graph, asc_graph_str));
  GE_ASSERT_TRUE(AttrUtils::SetStr(asc_graph_op_desc, "ascgraph", asc_graph_str));
  std::vector<int32_t> node1_output_map(node->GetAllOutDataAnchorsSize());
  const std::vector<int32_t> node2_output_map(0);
  std::iota(node1_output_map.begin(), node1_output_map.end(), 0);
  GE_ASSERT_SUCCESS(
      BackendUtils::CreateNewNodeOutputDescAttr(new_node, node, nullptr, node1_output_map, node2_output_map));
  std::vector<int32_t> node1_input_map(node->GetAllInDataAnchorsSize());
  const std::vector<int32_t> node2_input_map(0);
  std::iota(node1_input_map.begin(), node1_input_map.end(), 0);
  GE_ASSERT_SUCCESS(
      BackendUtils::CreateNewNodeInputDescAttr(new_node, node, nullptr, node1_input_map, node2_input_map));
  return new_node;
}

Status AutofuseUtils::SerilizeAscBackend(const NodePtr &node, std::string &output) {
  proto::GraphDef graph_proto;
  ComputeGraphPtr compute_graph;
  // 给ascbackend node创建子图
  compute_graph =
      ComGraphMakeShared<ComputeGraph>("FusedComputeGraph_" + std::to_string(AutofuseUtils::GenUniqueNumber()));
  GE_ASSERT_NOTNULL(compute_graph);

  if (node->GetType() == kAscBackendType) {
    auto new_node = ConvertAscBackendNodeToAscGraphNode(compute_graph, node);
    GE_ASSERT_NOTNULL(new_node);
    GE_ASSERT_SUCCESS(BackendUtils::CreateSubGraphInput(compute_graph, new_node, node->GetAllInDataAnchorsSize()));

    std::vector<uint32_t> node_output_index(node->GetOutDataNodesSize());
    std::iota(node_output_index.begin(), node_output_index.end(), 0);
    GE_ASSERT_SUCCESS(
        BackendUtils::CreateSubGraphOutput(compute_graph, new_node, node->GetOutDataNodesSize(), node_output_index));
  } else if (node->GetType() == kFusedAscBackendType) {
    auto fused_compute_graph = BackendUtils::GetNodeFusedComputeGraph(node);
    GE_ASSERT_NOTNULL(fused_compute_graph);
    std::unordered_map<std::string, NodePtr> all_new_nodes;
    for (const auto &asc_graph_node : fused_compute_graph->GetDirectNode()) {
      GE_ASSERT_NOTNULL(asc_graph_node);
      const auto &op_desc = asc_graph_node->GetOpDesc();
      NodePtr new_node;
      if (asc_graph_node->GetType() == kAscBackendType) {
        new_node = ConvertAscBackendNodeToAscGraphNode(compute_graph, asc_graph_node);
        GE_ASSERT_NOTNULL(new_node);
      } else {
        auto new_op_desc = ge::OpDescUtils::GetOpDescFromOperator(OpDescUtils::CreateOperatorFromOpDesc(op_desc));
        GE_ASSERT_NOTNULL(new_op_desc);
        new_node = compute_graph->AddNode(new_op_desc);
      }
      GE_ASSERT_NOTNULL(new_node);
      all_new_nodes[new_node->GetName()] = new_node;
    }

    for (const auto &src_node : fused_compute_graph->GetDirectNode()) {
      GE_ASSERT_GRAPH_SUCCESS(GraphUtils::RelinkGraphEdges(src_node, "", all_new_nodes));
    }
  } else {
    GELOGD("node %s(%s) no need serialize.", node->GetNamePtr(), node->GetType().c_str());
    return SUCCESS;
  }
  ge::GraphUtils::DumpGEGraphToOnnx(*compute_graph, compute_graph->GetName() + "_serialize");
  compute_graph->Dump();
  // 序列化compute graph
  const ModelSerializeImp serialize_imp;
  GE_ASSERT_TRUE(serialize_imp.SerializeGraph(compute_graph, &graph_proto, false));
  GE_ASSERT_TRUE(google::protobuf::TextFormat::PrintToString(graph_proto, &output), "SerializeToReadable failed.");
  return SUCCESS;
}
}  // namespace ge
