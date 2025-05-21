/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "root_graph_builder.h"
#include <vector>
#include "graph/utils/graph_utils.h"
#include "common/types.h"
#include "common/checker.h"
#include "common/util/mem_utils.h"
#include "graph/debug/ge_attr_define.h"
#include "graph/ge_local_context.h"
#include "graph/utils/op_type_utils.h"
#include "graph/preprocess/graph_prepare.h"
#include "framework/common/debug/log.h"
#include "common/helper/offline_model_config_parser.h"
#include "register/optimization_option_registry.h"
#include <common/option_supportion_checker.h>

namespace ge {
namespace {
const std::string kRootGraphName = "CombineRootGraph";
const std::string kRootModelName = "RootModel";
constexpr int32_t kDataOutputAnchorIndex = 0;

template<typename T>
bool CheckVectorsValid(const std::vector<std::vector<T>> &check_vector, const size_t target_size) {
  if (check_vector.empty() || check_vector.size() == 1UL) {
    return true;
  }
  for (const auto &check_vector_mem : check_vector) {
    if (check_vector_mem.size() != target_size) {
      return false;
    }
  }
  return true;
}
} // namespace

RootGraphBuilder::RootGraphBuilder(std::vector<ComputeGraphPtr> subgraphs) :
    subgraphs_(std::move(subgraphs)) {}

Status RootGraphBuilder::BuildRootGraph(const std::map<std::string, std::string> &options) {
  root_graph_ = MakeShared<ComputeGraph>(kRootGraphName);
  GE_CHECK_NOTNULL(root_graph_);
  for (auto &subgraph : subgraphs_) {
    GE_CHECK_NOTNULL(subgraph);
    GE_ASSERT_SUCCESS(PreProcessSubgraph(subgraph, options),
                      "Pre-Process subgraph %s failed.", subgraph->GetName().c_str());
    GE_ASSERT_SUCCESS(MarkAttribute(subgraph), "Mark attribute for subgraph %s failed.",
                      subgraph->GetName().c_str());
    subgraph->SetParentGraph(root_graph_);
    GE_ASSERT_SUCCESS(MakePartitionedCallNode(subgraph),
                      "[Call][MakePartitionedCallOp] failed, subgraph name:%s.", subgraph->GetName().c_str());
    GE_ASSERT_SUCCESS(root_graph_->AddSubgraph(subgraph), "[Add][Subgraph] %s to root graph:%s failed.",
                      subgraph->GetName().c_str(), root_graph_->GetName().c_str());
  }
  if (OfflineModelConfigParser::Instance().IsTensorParallel()) {
    GELOGI("Connect partitioned call node with Data and netoutput directly");
    GE_ASSERT_SUCCESS(ConnectPartitionedCallNodesWithoutRelation(),
                      "[Connect][PartitionedCall] without relation failed");
  } else {
    GELOGI("Connect partitioned call node with flow relation.");
      GE_ASSERT_SUCCESS(ConnectPartitionedCallNodesWithRelation(), "[Connect][PartitionedCall] with relation failed");
  }
  GE_ASSERT_SUCCESS(root_graph_->TopologicalSorting(), "[Call][TopologicalSorting] failed, root_graph[%s].",
                    root_graph_->GetName().c_str());
  GE_DUMP(root_graph_, "RootGraphAfterCombine");
  return SUCCESS;
}

Status RootGraphBuilder::PreProcessSubgraph(const ComputeGraphPtr &graph,
                                            const std::map<std::string, std::string> &options) const {
  GE_ASSERT_GRAPH_SUCCESS(GetThreadLocalContext().GetOo().Initialize(
      GetThreadLocalContext().GetAllOptions(), OptionRegistry::GetInstance().GetRegisteredOptTable(), GetAllGeOptionNames()));
  std::map<int32_t, GeTensor> index_to_input_tensors;
  int32_t index = 0;
  for (const auto &node : graph->GetDirectNode()) {
    GE_CHECK_NOTNULL(node);
    if (OpTypeUtils::IsDataNode(node->GetType())) {
      const auto op_desc = node->GetOpDesc();
      GE_CHECK_NOTNULL(op_desc);
      int32_t attr_index = index;
      if (!AttrUtils::HasAttr(op_desc, ATTR_NAME_INDEX)) {
        (void)AttrUtils::SetInt(op_desc, ATTR_NAME_INDEX, attr_index);
        GELOGI("Update ATTR_NAME_INDEX for [%s][%d]", op_desc->GetName().c_str(), attr_index);
      } else {
        (void)AttrUtils::GetInt(op_desc, ATTR_NAME_INDEX, attr_index);
        GELOGI("Get ATTR_NAME_INDEX for [%s][%d]", op_desc->GetName().c_str(), attr_index);
      }
      ++index;
      const GeTensorDesc &data_in_desc = op_desc->GetInputDesc(0);
      GeTensorDesc tensor_desc(data_in_desc.GetShape(), data_in_desc.GetFormat(), data_in_desc.GetDataType());
      index_to_input_tensors[attr_index] = GeTensor(tensor_desc);
      GELOGI("Get input desc:[%s][%d] for node:%s", tensor_desc.GetShape().ToString().c_str(),
             tensor_desc.GetDataType(), node->GetName().c_str());
    }
  }
  std::vector<GeTensor> input_tensors;
  input_tensors.resize(index_to_input_tensors.size());
  for (const auto &iter : index_to_input_tensors) {
    GE_ASSERT_TRUE(input_tensors.size() > static_cast<size_t>(iter.first),
                   "input index[%d] is bigger than input size[%zu]", iter.first, input_tensors.size());
    input_tensors[iter.first] = iter.second;
    GELOGI("input type is %d", iter.second.GetTensorDesc().GetDataType());
  }
  GE_ASSERT_SUCCESS(GraphPrepare().NormalizeGraph(graph, options, input_tensors),
                    "[Normalize] failed, graph_name = %s", graph->GetName().c_str());
  return SUCCESS;
}

Status RootGraphBuilder::MarkAttribute(const ComputeGraphPtr subgraph) const {
  std::string logic_device_id;
  GE_CHK_STATUS_RET(OfflineModelConfigParser::Instance().GetLogicDeviceId(subgraph->GetName(), logic_device_id),
                    "Get logic deviceid by parser failed.");
  (void)AttrUtils::SetStr(subgraph, ATTR_NAME_LOGIC_DEV_ID, logic_device_id);
  (void)AttrUtils::SetBool(root_graph_, ATTR_NAME_PARALLEL_SHARDED, true);
  return SUCCESS;
}

Status RootGraphBuilder::MakePartitionedCallNode(const ComputeGraphPtr &subgraph) {
  const std::string &subgraph_name = subgraph->GetName();
  auto partitioned_call_op =
      MakeShared<OpDesc>(subgraph_name + "_PartitionedCall_" + subgraph_name, PARTITIONEDCALL);
  GE_ASSERT_NOTNULL(partitioned_call_op, "[New][Memory] for partition op failed.");
  GE_ASSERT_SUCCESS(partitioned_call_op->AddSubgraphName(subgraph_name), "[Add][SubgraphName] %s for op:%s.",
                    subgraph_name.c_str(), partitioned_call_op->GetName().c_str());
  GE_ASSERT_SUCCESS(partitioned_call_op->SetSubgraphInstanceName(0, subgraph_name),
                    "[Call][SetSubgraphInstanceName] for op:%s failed, index:0, name:%s.",
                    partitioned_call_op->GetName().c_str(), subgraph_name.c_str());
  size_t input_parent_node_index = 0UL;
  size_t output_parent_node_index = 0UL;
  for (const auto &node : subgraph->GetDirectNode()) {
    const auto op_desc = node->GetOpDesc();
    GE_ASSERT_NOTNULL(op_desc);
    if (node->GetType() == DATA) {
      const auto anchor = node->GetOutDataAnchor(0);
      GE_ASSERT_NOTNULL(anchor);
      GE_ASSERT_SUCCESS(partitioned_call_op->AddInputDesc(node->GetOpDesc()->GetOutputDesc(anchor->GetIdx())),
                        "[Add][InputDesc] to op:%s failed.", partitioned_call_op->GetName().c_str());
      GE_ASSERT_TRUE(AttrUtils::SetInt(op_desc, ATTR_NAME_PARENT_NODE_INDEX, input_parent_node_index),
                     "[Set][Attr] %s on subgraph data node:%s failed.", ATTR_NAME_PARENT_NODE_INDEX.c_str(),
                     op_desc->GetName().c_str());
      ++input_parent_node_index;
    }
    if (op_desc->GetType() == NETOUTPUT) {
      for (const auto &anchor : node->GetAllInDataAnchors()) {
        GE_ASSERT_NOTNULL(anchor);
        GE_ASSERT_SUCCESS(partitioned_call_op->AddOutputDesc(op_desc->GetInputDesc(anchor->GetIdx())),
                          "[Add][OutputDesc] to op:%s failed.", partitioned_call_op->GetName().c_str());
        GE_ASSERT_TRUE(AttrUtils::SetInt(op_desc, ATTR_NAME_PARENT_NODE_INDEX, output_parent_node_index),
                       "[Set][Attr] %s on subgraph data node:%s failed.", ATTR_NAME_PARENT_NODE_INDEX.c_str(),
                       op_desc->GetName().c_str());
        ++output_parent_node_index;
      }
    }
  }
  auto partitioned_call_node = root_graph_->AddNode(partitioned_call_op);
  GE_ASSERT_NOTNULL(partitioned_call_node, "[Add][Node] %s to graph:%s failed.",
                    partitioned_call_op->GetName().c_str(), root_graph_->GetName().c_str());
  GE_ASSERT_SUCCESS(partitioned_call_node->SetOwnerComputeGraph(root_graph_),
                    "[Set][OwnerComputeGraph] %s for node:%s failed.", root_graph_->GetName().c_str(),
                    partitioned_call_node->GetName().c_str());
  subgraph->SetParentNode(partitioned_call_node);
  src_model_name_to_partitioned_nodes_[subgraph_name] = partitioned_call_node;
  return SUCCESS;
}

Status RootGraphBuilder::ConnectPartitionedCallNodesWithoutRelation() {
  const auto netoutput_op = MakeShared<OpDesc>(root_graph_->GetName() + "_" + "Netoutput", ge::NETOUTPUT);
  GE_CHECK_NOTNULL(netoutput_op);
  for (const auto &name_and_partitioned_node : src_model_name_to_partitioned_nodes_) {
    auto &curr_partitioned_call = name_and_partitioned_node.second;
    const auto partition_op = curr_partitioned_call->GetOpDesc();
    GE_CHECK_NOTNULL(partition_op);

    std::vector<DataAnchorPtr> partition_in_anchors;
    std::vector<GeTensorDesc> input_descs;
    for (const auto &anchor : curr_partitioned_call->GetAllInDataAnchors()) {
      GE_CHECK_NOTNULL(anchor);
      partition_in_anchors.emplace_back(anchor);
      input_descs.emplace_back(partition_op->GetInputDesc(anchor->GetIdx()));
    }
    all_input_anchors_.emplace_back(partition_in_anchors);
    all_input_desc_.emplace_back(input_descs);
    if (netoutput_node_ == nullptr) {
      for (const auto &tensor_desc : partition_op->GetAllOutputsDescPtr()) {
        GE_CHECK_NOTNULL(tensor_desc);
        netoutput_op->AddInputDesc(*tensor_desc);
        netoutput_op->AddOutputDesc(*tensor_desc);
      }
      netoutput_node_ = root_graph_->AddNode(netoutput_op);
      GE_ASSERT_NOTNULL(netoutput_node_, "[Call][AddNode] Failed add netoutput node:%s to subgraph:%s.",
                        netoutput_op->GetName().c_str(), root_graph_->GetName().c_str());
      const int32_t num_outputs = static_cast<int32_t>(partition_op->GetOutputsSize());
      for (int32_t i = 0; i < num_outputs; ++i) {
        auto src_anchor = curr_partitioned_call->GetOutDataAnchor(i);
        GE_CHECK_NOTNULL(src_anchor);
        GE_ASSERT_SUCCESS(GraphUtils::AddEdge(src_anchor, netoutput_node_->GetInDataAnchor(i)),
                          "Add src edge failed.");
      }
    } else {
      GE_CHK_GRAPH_STATUS_RET(curr_partitioned_call->GetOutControlAnchor()->
                              LinkTo(netoutput_node_->GetInControlAnchor()));
    }
  }
  GE_CHK_STATUS_RET_NOLOG(ConnectInputEdge());
  GE_ASSERT_SUCCESS(netoutput_node_->SetOwnerComputeGraph(root_graph_),
                    "[Set][OwnerGraph] %s of netoutput node:%s failed.", root_graph_->GetName().c_str(),
                    netoutput_node_->GetName().c_str());
  return SUCCESS;
}

Status RootGraphBuilder::ConnectPartitionedCallNodesWithRelation() {
  for (const auto &name_and_partitioned_node : src_model_name_to_partitioned_nodes_) {
    const std::string &src_model_name = name_and_partitioned_node.first;
    auto &curr_partitioned_node = name_and_partitioned_node.second;
    std::map<std::string, std::map<uint32_t, uint32_t>> input_name_to_indices;
    std::map<std::string, std::map<uint32_t, uint32_t>> output_name_to_indices;
    OfflineModelConfigParser::Instance().GetRelatedSubmodelnameAndIndices(src_model_name, input_name_to_indices,
                                                                          output_name_to_indices);
    GE_ASSERT_TRUE(!input_name_to_indices.empty());
    GE_ASSERT_TRUE(!output_name_to_indices.empty());
    GE_ASSERT_SUCCESS(ConnectInputEdge(input_name_to_indices, curr_partitioned_node),
                      "Add input edge for partitioned = %s failed.", curr_partitioned_node->GetName().c_str());
    GE_ASSERT_SUCCESS(ConnectOutputEdge(output_name_to_indices, curr_partitioned_node),
                      "Add output edge for partitioned = %s failed.", curr_partitioned_node->GetName().c_str());
  }
  GE_ASSERT_SUCCESS(CreatNetoutput(), "Create netoutput failed for root graph.");
  return SUCCESS;
}

Status RootGraphBuilder::ConnectInputEdge(const std::map<std::string, std::map<uint32_t, uint32_t>>
                                          &input_name_to_indices, const NodePtr curr_partitioned_call) {
  for (const auto &input_info : input_name_to_indices) {
    if (input_info.first == kRootModelName) {
      for (const auto &dst_index_to_src : input_info.second) {
        GELOGD("Prepare to add edge from data node index:%u to partition:%s index :%u",
               dst_index_to_src.second,
               curr_partitioned_call->GetName().c_str(), dst_index_to_src.first);
        const auto &input_desc = curr_partitioned_call->GetOpDesc()->GetInputDesc(dst_index_to_src.first);
        NodePtr data_node;
        GE_ASSERT_SUCCESS(CreateDataNode(input_desc, data_node, dst_index_to_src.second),
                          "Failed to create data node");
        auto src_anchor = data_node->GetOutDataAnchor(0);
        auto dst_anchor = curr_partitioned_call->GetInDataAnchor(dst_index_to_src.first);
        GE_CHECK_NOTNULL(src_anchor);
        GE_CHECK_NOTNULL(dst_anchor);
        GE_ASSERT_SUCCESS(GraphUtils::AddEdge(src_anchor, dst_anchor),
                          "Fail to add edge from partition:%s index:%u to partition:%s index :%u",
                          data_node->GetName().c_str(), dst_index_to_src.second,
                          curr_partitioned_call->GetName().c_str(), dst_index_to_src.first);
      }
    } else {
      GE_ASSERT_TRUE(src_model_name_to_partitioned_nodes_.count(input_info.first) != 0UL,
                     "Can not find source model name %s in record partitioned node", input_info.first.c_str());
      auto &src_partitioned_node = src_model_name_to_partitioned_nodes_[input_info.first];
      for (const auto &dst_index_and_src : input_info.second) {
        GELOGD("Prepare to add edge from partition:%s index:%u to partition:%s index :%u",
               src_partitioned_node->GetName().c_str(), dst_index_and_src.second,
               curr_partitioned_call->GetName().c_str(), dst_index_and_src.first);
        auto src_anchor = src_partitioned_node->GetOutDataAnchor(dst_index_and_src.second);
        auto dst_anchor = curr_partitioned_call->GetInDataAnchor(dst_index_and_src.first);
        GE_CHECK_NOTNULL(src_anchor);
        GE_CHECK_NOTNULL(dst_anchor);
        if (dst_anchor->GetPeerAnchorsSize() != 0UL) {
          GELOGD("Submodel %s index %u has already been add anchor",
                 curr_partitioned_call->GetName().c_str(), dst_index_and_src.first);
          continue;
        }
        GE_ASSERT_SUCCESS(GraphUtils::AddEdge(src_anchor, dst_anchor),
                          "Fail to add edge from partition:%s index:%u to partition:%s index :%u",
                          src_partitioned_node->GetName().c_str(), dst_index_and_src.second,
                          curr_partitioned_call->GetName().c_str(), dst_index_and_src.first);
      }
    }
  }
  return SUCCESS;
}

Status RootGraphBuilder::ConnectInputEdge() {
  GE_ASSERT_TRUE(!all_input_anchors_.empty());
  const size_t input_target_num = all_input_anchors_.at(0UL).size();
  GE_CHK_BOOL_RET_STATUS(CheckVectorsValid(all_input_anchors_, input_target_num) &&
                         CheckVectorsValid(all_input_desc_, input_target_num), FAILED,
                         "Invalid model input number in multiple resource model with relation scenario.");
  const size_t data_num = all_input_anchors_.at(0UL).size();
  const size_t partitioned_node_num =  all_input_anchors_.size();
  for (size_t i = 0; i < data_num; ++i) {
    std::vector<DataAnchorPtr> input_anchors;
    GeTensorDesc input_desc;
    for (size_t j = 0; j < partitioned_node_num; ++j) {
      input_anchors.emplace_back(all_input_anchors_[j][i]);
      input_desc = all_input_desc_[j][i];
    }
    NodePtr data_node;
    GE_ASSERT_SUCCESS(CreateDataNode(input_desc, data_node, i),
                      "Failed to create data node");
    auto src_anchor = data_node->GetOutDataAnchor(kDataOutputAnchorIndex);
    GE_CHECK_NOTNULL(src_anchor);
    for (size_t idx = 0UL; idx < input_anchors.size(); ++idx) {
      auto dst_anchor = input_anchors[idx];
      GE_CHECK_NOTNULL(dst_anchor);
      GE_ASSERT_SUCCESS(GraphUtils::AddEdge(src_anchor, dst_anchor),
                        "Add src edge failed.");
    }
  }
  return SUCCESS;
}

Status RootGraphBuilder::ConnectOutputEdge(const std::map<std::string, std::map<uint32_t, uint32_t>>
                                           &output_name_to_indices, const NodePtr curr_partitioned_call) {
  for (const auto &output_info : output_name_to_indices) {
    if (output_info.first == kRootModelName) {
      for (const auto &src_and_dst : output_info.second) {
        GELOGD("Prepare to add edge from partitioned node:%s index:%u to net output index :%u",
               curr_partitioned_call->GetName().c_str(), src_and_dst.first, src_and_dst.second);
        const auto &input_desc = curr_partitioned_call->GetOpDesc()->GetOutputDesc(src_and_dst.first);
        idx_to_output_desc_[src_and_dst.second] = input_desc;
        auto src_anchor = curr_partitioned_call->GetOutDataAnchor(src_and_dst.first);
        GE_CHECK_NOTNULL(src_anchor);
        idx_to_output_anchor_[src_and_dst.second] = src_anchor;
      }
    } else {
      GE_ASSERT_TRUE(src_model_name_to_partitioned_nodes_.count(output_info.first) != 0UL,
                     "Can not find source model name %s in record partitioned node", output_info.first.c_str());
      auto &dst_partitioned_node = src_model_name_to_partitioned_nodes_[output_info.first];
      for (const auto &src_and_dst : output_info.second) {
        GELOGD("Prepare to add edge from partition:%s index:%u to partition:%s index :%u",
               curr_partitioned_call->GetName().c_str(), src_and_dst.first,
               dst_partitioned_node->GetName().c_str(), src_and_dst.second);
        auto src_anchor = curr_partitioned_call->GetOutDataAnchor(src_and_dst.first);
        auto dst_anchor = dst_partitioned_node->GetInDataAnchor(src_and_dst.second);
        GE_CHECK_NOTNULL(src_anchor);
        GE_CHECK_NOTNULL(dst_anchor);
        GE_ASSERT_SUCCESS(GraphUtils::AddEdge(src_anchor, dst_anchor),
                          "Fail to add edge from partition:%s index:%u to partition:%s index :%u",
                          curr_partitioned_call->GetName().c_str(), src_and_dst.second,
                          dst_partitioned_node->GetName().c_str(), src_and_dst.first);
      }
    }
  }
  return SUCCESS;
}

Status RootGraphBuilder::CreateDataNode(const GeTensorDesc &input_desc, NodePtr &data_node,
                                        const uint32_t data_index) {
  const auto data_op = MakeShared<OpDesc>("Data_" + std::to_string(data_index), DATA);
  (void)AttrUtils::SetInt(data_op, ATTR_NAME_INDEX, data_index);
  GELOGD("Set attr index:%ld for data op:%s", data_index, data_op->GetName().c_str());

  GE_ASSERT_SUCCESS(data_op->AddInputDesc(input_desc),
                    "[Add][InputDesc] to op:%s failed.", data_op->GetName().c_str());
  GE_ASSERT_SUCCESS(data_op->AddOutputDesc(input_desc),
                    "[Add][OutputDesc] to op:%s failed.", data_op->GetName().c_str());
  data_node = root_graph_->AddNode(data_op);
  GE_ASSERT_NOTNULL(data_node, "[Add][Node] %s to subgraph:%s failed.", data_op->GetName().c_str(),
                    root_graph_->GetName().c_str());
  GE_ASSERT_SUCCESS(data_node->SetOwnerComputeGraph(root_graph_), "[Set][OwnerGraph] %s of data node:%s failed.",
                    root_graph_->GetName().c_str(), data_node->GetName().c_str());
  return SUCCESS;
}

Status RootGraphBuilder::CreatNetoutput() {
  const auto net_output_op = MakeShared<OpDesc>(root_graph_->GetName() + "_" + NODE_NAME_NET_OUTPUT, ge::NETOUTPUT);
  GE_ASSERT_NOTNULL(net_output_op, "[New][Memory] for netoutput op failed.");
  for (size_t i = 0UL; i < idx_to_output_desc_.size(); ++i) {
    GeTensorDesc input_desc;
    GE_ASSERT_SUCCESS(net_output_op->AddInputDesc(input_desc), "[Add][InputDesc] to op:%s failed.",
                      net_output_op->GetName().c_str());
  }
  for (const auto &id_and_desc : idx_to_output_desc_) {
    GE_ASSERT_SUCCESS(net_output_op->UpdateInputDesc(id_and_desc.first, id_and_desc.second));
  }
  auto net_output_node = root_graph_->AddNode(net_output_op);
  GE_ASSERT_NOTNULL(net_output_node, "[Call][AddNode] Failed add netoutput node:%s to subgraph:%s.",
                    net_output_op->GetName().c_str(), root_graph_->GetName().c_str());
  GE_ASSERT_SUCCESS(net_output_node->SetOwnerComputeGraph(root_graph_),
                    "[Set][OwnerGraph] %s of netoutput node:%s failed.", root_graph_->GetName().c_str(),
                    net_output_node->GetName().c_str());
  for (const auto &id_and_anchor : idx_to_output_anchor_) {
    auto dst_anchor = net_output_node->GetInDataAnchor(id_and_anchor.first);
    GE_CHECK_NOTNULL(id_and_anchor.second);
    GE_CHECK_NOTNULL(dst_anchor);
    GE_ASSERT_SUCCESS(GraphUtils::AddEdge(id_and_anchor.second, dst_anchor),
                      "Fail to add edge from partitioned call node to netoutput index :%u", id_and_anchor.first);
  }
  return SUCCESS;
}
} // namespace ge
