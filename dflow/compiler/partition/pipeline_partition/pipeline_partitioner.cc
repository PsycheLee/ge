/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "dflow/compiler/partition/pipeline_partition/pipeline_partitioner.h"
#include <memory>
#include <string>
#include <vector>
#include "common/plugin/ge_util.h"
#include "framework/common/debug/ge_log.h"
#include "framework/common/debug/log.h"
#include "framework/common/types.h"
#include "graph/debug/ge_attr_define.h"
#include "graph/utils/graph_utils.h"
#include "graph/utils/op_desc_utils.h"
#include "graph/partition/base_cluster.h"
#include "graph/partition/partition_utils.h"
#include "graph/utils/node_utils.h"

namespace ge {
namespace {
constexpr int32_t kDefaultTSubModelIndex = -1;
constexpr size_t kMinSubModelNum = 2;
constexpr char_t kAttrSubmodelIndex[] = "_submodel_index";
constexpr char_t kPipelineName[] = "PipelineGraph";
}  // namespace
std::unique_ptr<GraphPartitioner> PipelinePartitioner::GeneratePartitioner() {
  std::unique_ptr<BaseMergePolicy> merge_policy = MakeUnique<PipelineMergePolicy>();
  GE_ASSERT_NOTNULL(merge_policy, "[New][MergePolicy] failed, graph:[%s].", root_graph_->GetName().c_str());
  std::unique_ptr<BaseSubgraphBuildPolicy> build_policy = MakeUnique<PipelineBuildPolicy>();
  GE_ASSERT_NOTNULL(build_policy, "[New][BuildPolicy] failed, graph:[%s].", root_graph_->GetName().c_str());
  return partitioner_builder_.AppendMergePolicy(merge_policy)
      .SetSubgraphBuilderPolicy(build_policy)
      .Build(kPipelineName);
}

graphStatus PipelinePartitioner::CheckPipelinePartitionResult() const {
  std::vector<ComputeGraphPtr> independent_compile_graphs;
  GE_ASSERT_GRAPH_SUCCESS(GraphUtils::GetIndependentCompileGraphs(root_graph_, independent_compile_graphs),
                          "[Get][IndependentCompileGraph] for Graph:[%s] failed.", root_graph_->GetName().c_str());
  if (independent_compile_graphs.size() < kMinSubModelNum) {
    GELOGE(GRAPH_FAILED,
           "[Check][Result] of pipeline partition failed, graph:[%s]. Only one sub model generated, please check "
           "whether the split node is correct.",
           root_graph_->GetName().c_str());
    return GRAPH_FAILED;
  }
  return GRAPH_SUCCESS;
}

graphStatus PipelinePartitioner::MarkNodesModelIndex() {
  std::map<std::string, NodePtr> last_nodes;
  for (const auto &node : root_graph_->GetDirectNode()) {
    GE_ASSERT_NOTNULL(node);
    auto op_desc = node->GetOpDesc();
    GE_ASSERT_NOTNULL(op_desc, "[Get][OpDesc] OpDesc is nullptr, graph:[%s].", root_graph_->GetName().c_str());
    if (AttrUtils::HasAttr(op_desc, ATTR_NAME_OUTPUT_PIPELINE)) {
      std::string output_pipeline_id;
      (void)AttrUtils::GetStr(op_desc, ATTR_NAME_OUTPUT_PIPELINE, output_pipeline_id);
      last_nodes[output_pipeline_id] = node;
      GELOGD("Output pipeline:[%s], update cutting node to node:[%s].", output_pipeline_id.c_str(),
             node->GetName().c_str());
    }
  }

  std::set<NodePtr> cut_points;
  for (const auto &it : last_nodes) {
    cut_points.emplace(it.second);
  }

  // Mark kAttrSubmodelIndex for each node according to topo order and attr ATTR_NAME_OUTPUT_PIPELINE
  int32_t sub_model_index = 0;
  for (const auto &node : root_graph_->GetDirectNode()) {
    GE_ASSERT_NOTNULL(node);
    auto op_desc = node->GetOpDesc();
    GE_ASSERT_NOTNULL(op_desc, "[Get][OpDesc] OpDesc is nullptr, graph:[%s], node:[%s].",
                      root_graph_->GetName().c_str(), node->GetName().c_str());
    GE_ASSERT_TRUE(AttrUtils::SetInt(op_desc, kAttrSubmodelIndex, sub_model_index),
                   "[Set][Attr] sub model index on node:[%s] failed.", node->GetName().c_str());
    if (cut_points.find(node) != cut_points.end()) {
      ++sub_model_index;
      GELOGD("Meeting cutting node:[%s], update sub_model_index to [%d].", node->GetName().c_str(), sub_model_index);
    }
  }
  return GRAPH_SUCCESS;
}

graphStatus PipelinePartitioner::Partition() {
  GE_CHECK_NOTNULL(root_graph_);
  GE_ASSERT_GRAPH_SUCCESS(root_graph_->TopologicalSorting(), "[Call][TopologicalSorting] failed in graph:[%s].",
                          root_graph_->GetName().c_str());
  auto ret = PreProcessGraph();
  if (ret == NOT_CHANGED) {
    GE_ASSERT_TRUE(AttrUtils::SetBool(*root_graph_, ATTR_NAME_PARALLEL_SHARDED, false),
                   "[Set][Attr] parallel partitioned flag on root graph:[%s] failed.", root_graph_->GetName().c_str());
    return GRAPH_SUCCESS;
  }

  GE_ASSERT_GRAPH_SUCCESS(ret, "[Call][PreProcessGraph] failed, ret:%u.", ret);
  GE_ASSERT_TRUE(AttrUtils::SetBool(*root_graph_, ATTR_NAME_PARALLEL_SHARDED, true),
                 "[Set][Attr] parallel partitioned flag on root graph:[%s] failed.", root_graph_->GetName().c_str());
  GE_ASSERT_GRAPH_SUCCESS(ret, "[Call][PreProcessGraph] failed, graph:[%s].", root_graph_->GetName().c_str());

  auto partitioner = GeneratePartitioner();
  GE_ASSERT_NOTNULL(partitioner, "[Generate][Partitioner] failed, graph:[%s]", root_graph_->GetName().c_str());
  GE_ASSERT_GRAPH_SUCCESS(partitioner->Partition(), "[Call][Partition] failed of graph:[%s].",
                          root_graph_->GetName().c_str());
  GE_ASSERT_GRAPH_SUCCESS(PostProcessGraph(), "[Call][PostProcessGraph] failed of graph:[%s].",
                          root_graph_->GetName().c_str());

  return GRAPH_SUCCESS;
}

bool PipelinePartitioner::IsPipelineNeeded() {
  for (const auto &node : root_graph_->GetDirectNode()) {
    GE_ASSERT_NOTNULL(node->GetOpDesc());
    if (AttrUtils::HasAttr(node->GetOpDesc(), ATTR_NAME_OUTPUT_PIPELINE)) {
      GELOGI("Attribute \"_output_pipeline\" was set, node:[%s]", node->GetName().c_str());
      return true;
    }
  }
  return false;
}

graphStatus PipelinePartitioner::CopyTensorAttrs(const OpDescPtr &dst_desc, const NodePtr &src_node) {
  GE_ASSERT_NOTNULL(src_node, "[Check][Param] Input param src node is nullptr.");
  GE_ASSERT_NOTNULL(dst_desc, "[Check][Param] Input param dst opdesc is nullptr.");

  const auto &src_desc = src_node->GetOpDesc();
  GE_ASSERT_NOTNULL(src_desc, "[Check][Param] Input param src node opdesc is nullptr.");
  dst_desc->CopyAttrsFrom(*src_desc);

  for (uint32_t i = 0U; i < src_node->GetAllInDataAnchorsSize(); ++i) {
    auto input_desc = dst_desc->MutableInputDesc(i);
    if (input_desc == nullptr) {
      continue;
    }
    input_desc->CopyAttrsFrom(src_desc->GetInputDesc(i));
  }

  for (uint32_t i = 0U; i < src_node->GetAllOutDataAnchorsSize(); ++i) {
    auto output_desc = dst_desc->MutableOutputDesc(i);
    GE_ASSERT_NOTNULL(output_desc, "[Check][Param] dst node:[%s] of %i out opdesc is nullptr.",
                      dst_desc->GetName().c_str(), i);
    output_desc->CopyAttrsFrom(src_desc->GetOutputDesc(i));
  }
  return GRAPH_SUCCESS;
}

graphStatus PipelinePartitioner::AddConstNodeAndRelinkEdges(
    const NodePtr &node, const std::map<int32_t, vector<InDataAnchorPtr>> &sub_model_index_to_anchors) const {
  auto iter = sub_model_index_to_anchors.begin();
  auto op_desc = node->GetOpDesc();
  GE_ASSERT_NOTNULL(op_desc, "[Check][Param] Input param op_desc not valid");
  GE_ASSERT_TRUE(AttrUtils::SetInt(op_desc, kAttrSubmodelIndex, iter->first),
                 "[Set][Attr] sub model index on node:[%s] failed.", node->GetName().c_str());
  ++iter;
  while (iter != sub_model_index_to_anchors.end()) {
    OpDescPtr const_op_desc = OpDescUtils::CopyOpDesc(node->GetOpDesc());
    GE_ASSERT_NOTNULL(const_op_desc, "[Copy][OpDesc] from node:[%s] failed.", node->GetName().c_str());
    GE_ASSERT_GRAPH_SUCCESS(CopyTensorAttrs(const_op_desc, node), "[Copy][TensorAttrs] from node:[%s] failed.",
                            node->GetName().c_str());
    const_op_desc->SetName(node->GetName() + "_" + std::to_string(iter->first));

    GeTensorPtr weight = nullptr;
    if (AttrUtils::MutableTensor(node->GetOpDesc(), ATTR_NAME_WEIGHTS, weight)) {
      GeTensor copy_weight = weight->Clone();
      GE_ASSERT_TRUE(AttrUtils::SetTensor(const_op_desc, ATTR_NAME_WEIGHTS, copy_weight),
                     "[Set][Tensor]copy ATTR_NAME_WEIGHTS for node:[%s] failed.", const_op_desc->GetName().c_str());
    }
    NodePtr const_node = root_graph_->AddNode(const_op_desc);
    GE_ASSERT_NOTNULL(const_node, "[Add][Node]:[%s] to graph:[%s] failed", const_op_desc->GetName().c_str(),
                      root_graph_->GetName().c_str());
    GE_ASSERT_TRUE(AttrUtils::SetInt(const_op_desc, kAttrSubmodelIndex, iter->first),
                   "[Set][Attr] sub model index on node:[%s] failed.", const_node->GetName().c_str());
    (void)AttrUtils::SetListStr(const_op_desc, ATTR_NAME_DATA_DUMP_ORIGIN_OP_NAMES,
                                std::move(std::vector<std::string>()));
    for (const auto &in_data_anchor : iter->second) {
      GE_ASSERT_GRAPH_SUCCESS(GraphUtils::RemoveEdge(node->GetOutDataAnchor(0), in_data_anchor),
                              "[Remove][Edge] between node:[%s] and node:[%s] failed.", node->GetName().c_str(),
                              in_data_anchor->GetOwnerNode()->GetName().c_str());
      GE_ASSERT_GRAPH_SUCCESS(GraphUtils::AddEdge(const_node->GetOutDataAnchor(0), in_data_anchor),
                              "[Add][Edge] from node:[%s] to node:[%s] failed.", const_node->GetName().c_str(),
                              in_data_anchor->GetOwnerNode()->GetName().c_str());
    }
    ++iter;
  }
  return GRAPH_SUCCESS;
}

graphStatus PipelinePartitioner::AdjustInputNodes() const {
  for (const auto &node : root_graph_->GetDirectNode()) {
    const bool is_input_node =
        ((node->GetType() == CONSTANT) || (node->GetType() == CONSTANTOP)) && node->GetInNodes().empty();
    if (is_input_node) {
      // key: sub_model_index   value: vector of InDataAnchor
      std::map<int32_t, std::vector<InDataAnchorPtr>> sub_model_index_to_anchors;
      for (const auto &anchor : node->GetAllOutDataAnchors()) {
        const auto &peer_in_anchors = anchor->GetPeerInDataAnchors();
        for (const auto &peer_in_anchor : peer_in_anchors) {
          GE_ASSERT_NOTNULL(peer_in_anchor, "[Check][Param] Input param peer_in_anchor not valid.");
          int32_t sub_model_index = kDefaultTSubModelIndex;
          const auto &owner_node = peer_in_anchor->GetOwnerNode();
          GE_ASSERT_NOTNULL(owner_node, "[Check][Param] Input param owner_node not valid.");
          auto op_desc = owner_node->GetOpDesc();
          GE_ASSERT_NOTNULL(op_desc, "[Check][Param] Input param op_desc not valid");
          GE_ASSERT_TRUE(AttrUtils::GetInt(op_desc, kAttrSubmodelIndex, sub_model_index),
                         "[Get][Attr] sub model index on node:[%s] failed.", node->GetName().c_str());
          if (sub_model_index_to_anchors.find(sub_model_index) == sub_model_index_to_anchors.end()) {
            sub_model_index_to_anchors.insert({sub_model_index, {peer_in_anchor}});
          } else {
            sub_model_index_to_anchors[sub_model_index].emplace_back(peer_in_anchor);
          }
        }
      }
      if (sub_model_index_to_anchors.size() == 1UL) {
        int32_t sub_model_index = kDefaultTSubModelIndex;
        auto op_desc = node->GetOpDesc();
        GE_ASSERT_NOTNULL(op_desc, "[Check][Param] Input param op_desc not valid");
        GE_ASSERT_TRUE(AttrUtils::GetInt(op_desc, kAttrSubmodelIndex, sub_model_index),
                       "[Get][Attr] sub model index on node:[%s] failed.", node->GetName().c_str());
        auto connected_output_sub_model_index = sub_model_index_to_anchors.cbegin()->first;
        if (sub_model_index != connected_output_sub_model_index) {
          GE_ASSERT_TRUE(AttrUtils::SetInt(op_desc, kAttrSubmodelIndex, connected_output_sub_model_index),
                         "[Set][Attr] sub model index on node:[%s] failed.", node->GetName().c_str());
        }
      } else {
        GE_ASSERT_GRAPH_SUCCESS(AddConstNodeAndRelinkEdges(node, sub_model_index_to_anchors),
                                "[Call][AddConstNodeAndRelinkEdges] failed, node:[%s].", node->GetName().c_str());
      }
    }
  }
  return GRAPH_SUCCESS;
}

graphStatus PipelinePartitioner::PreProcessGraph() {
  GE_ASSERT_NOTNULL(root_graph_, "[Check][Param] Graph is nullptr.");
  if (!IsPipelineNeeded()) {
    GELOGI("Skip pipeline partition as no pipeline attribute specified or split node not support.");
    GE_ASSERT_TRUE(AttrUtils::SetBool(*root_graph_, ATTR_NAME_PIPELINE_PARTITIONED, false),
                   "[Set][Attr] pipeline partitioned flag on root graph:[%s] failed.", root_graph_->GetName().c_str());
    return NOT_CHANGED;
  }
  GELOGD("Start pipeline partition graph:[%s].", root_graph_->GetName().c_str());
  GE_ASSERT_TRUE(AttrUtils::SetBool(*root_graph_, ATTR_NAME_PIPELINE_PARTITIONED, true),
                 "[Set][Attr] pipeline partitioned flag on root_graph:[%s] failed.", root_graph_->GetName().c_str());

  // Mark _submodel_index attribute to node
  GE_ASSERT_GRAPH_SUCCESS(MarkNodesModelIndex(), "[Call][MarkNodesModelIndex] failed, root_graph:[%s].",
                          root_graph_->GetName().c_str());
  // Adjust the input_node if it is a CONSTANT
  GE_ASSERT_GRAPH_SUCCESS(AdjustInputNodes(), "[Split][InputNodes] failed, root_graph:[%s].",
                          root_graph_->GetName().c_str());
  // Since const add may added in graph, so topological sorting is needed.
  GE_CHK_GRAPH_STATUS_RET(root_graph_->TopologicalSorting(),
                          "[Call][TopologicalSorting] for graph failed, graph_id: %u.", root_graph_->GetGraphID());
  return GRAPH_SUCCESS;
}

graphStatus PipelinePartitioner::PostProcessGraph() {
  // The code of "Merge clusters belong to the same sub_model_index" was deleted during code reconstruction
  const auto &graph_status = CheckPipelinePartitionResult();
  if (graph_status != GRAPH_SUCCESS) {
    GELOGE(graph_status, "[Check][Result] of pipeline partition failed, graph:[%s].", root_graph_->GetName().c_str());
    return graph_status;
  }
  GE_ASSERT_GRAPH_SUCCESS(root_graph_->TopologicalSorting(), "[Call][TopologicalSorting] failed, graph:[%s].",
                          root_graph_->GetName().c_str());
  // Set GraphId to subgraph
  for (const auto &node : root_graph_->GetDirectNode()) {
    GE_CHECK_NOTNULL(node);
    if (node->GetType() != PARTITIONEDCALL) {
      continue;
    }
    const auto &subgraph_name = node->GetOpDesc()->GetSubgraphInstanceName(0U);
    auto subgraph = root_graph_->GetSubgraph(subgraph_name);
    GE_ASSERT_NOTNULL(subgraph,
                      "[Check][Subgraph] failed, subgraph is nullptr, node:[%s] subgraph_name:[%s], root_graph:[%s].",
                      node->GetName().c_str(), subgraph_name.c_str(), root_graph_->GetName().c_str());
    GE_ASSERT_GRAPH_SUCCESS(PartitionUtils::SetSubgraphGraphId(root_graph_, subgraph),
                            "[Call][SetSubgraphGraphId] failed, graph:[%s].", subgraph->GetName().c_str());
  }
  GELOGD("Finish pipeline partition graph:[%s].", root_graph_->GetName().c_str());
  return GRAPH_SUCCESS;
}
}  // namespace ge
