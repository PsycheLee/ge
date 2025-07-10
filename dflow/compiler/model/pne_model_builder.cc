/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "dflow/compiler/model/pne_model_builder.h"
#include "common/model/model_relation.h"
#include "graph/debug/ge_attr_define.h"
#include "graph/manager/util/rt_context_util.h"
#include "dflow/compiler/partition/graph_deployment_optimizer_impl.h"

namespace ge {
namespace {
uint32_t kDataOutputTensorIndex = 0U;
}  // namespace

std::atomic<uint32_t> PneModelBuilder::inner_graph_id_gen_{2000000000};

PneModelBuilder::PneModelBuilder(ProcessNodeEngine &engine,
                                 ComputeGraphPtr pne_graph,
                                 const std::map<std::string, std::string> &options)
    : engine_(&engine), pne_graph_(std::move(pne_graph)), options_(&options) {
  engine_name_ = engine.GetEngineName();
}

PneModelBuilder::~PneModelBuilder() {
  for (const auto inner_graph_id : added_graph_ids_) {
    engine_->RemoveGraph(inner_graph_id);
  }
}

void PneModelBuilder::SetIsFuzzStage(const bool is_fuzz_stage) {
  is_fuzz_stage_ = is_fuzz_stage;
}

void PneModelBuilder::SetIsEnginePartitioned(bool is_engine_partitioned) {
  is_engine_partitioned_ = is_engine_partitioned;
}

bool PneModelBuilder::IsParallelPartitioned() const {
  return is_parallel_partitioned_;
}

Status PneModelBuilder::BuildModel(const std::vector<GeTensor> &inputs, PneModelPtr &pne_model) {
  GE_CHECK_NOTNULL(pne_graph_);
  GE_CHK_STATUS_RET_NOLOG(PreBuildModel());
  GE_CHK_STATUS_RET_NOLOG(OptimizeGraph(inputs));
  if (is_fuzz_stage_) {
    return SUCCESS;
  }
  GE_CHK_STATUS_RET_NOLOG(BuildGraph(pne_model));
  RtContextUtil::GetInstance().DestroyRtContexts(pne_graph_->GetSessionID(), pne_graph_->GetGraphID());
  GELOGI("[Build][PneModel] successfully, graph = %s, engine = %s",
         pne_graph_->GetName().c_str(),
         engine_name_.c_str());
  return SUCCESS;
}

Status PneModelBuilder::ParallelPartition() {
  GE_CHECK_NOTNULL(pne_graph_);
  auto ret = engine_->ParallelPartition(pne_graph_);
  if (ret == NOT_CHANGED) {
    GELOGD("[ParallelPartition] NOT_CHANGED, name = %s, engine = %s",
           pne_graph_->GetName().c_str(), engine_name_.c_str());
    return SUCCESS;
  }
  GE_CHK_BOOL_RET_SPECIAL_STATUS(ret == SUSPEND, SUSPEND,
                                 "[ParallelPartition] returned SUSPEND, graph = %s, engine = %s",
                                 pne_graph_->GetName().c_str(),
                                 engine_name_.c_str());
  GE_CHK_STATUS_RET(ret, "[ParallelPartition] failed, graph = %s, engine = %s",
                    pne_graph_->GetName().c_str(),
                    engine_name_.c_str());
  is_parallel_partitioned_ = true;
  GELOGD("[ParallelPartition] succeeded, name = %s, engine = %s", pne_graph_->GetName().c_str(), engine_name_.c_str());
  return SUCCESS;
}

Status PneModelBuilder::PreBuildModel() {
  if (is_parallel_partitioned_) {
    subgraphs_ = pne_graph_->GetAllSubgraphs();
    if (!GraphDeploymentOptimizerImpl::CanFuseVars(subgraphs_)) {
      GraphDeploymentOptimizerImpl::DisableVariableFusion();
    }
  } else if (is_engine_partitioned_) {
    subgraphs_.emplace_back(pne_graph_);
  } else {
    GELOGD("Graph [%s] was NOT partitioned by any means", pne_graph_->GetName().c_str());
    return SUCCESS;
  }

  for (const auto &subgraph : subgraphs_) {
    subgraph->SetGraphID(inner_graph_id_gen_++);
    std::string session_graph_id =
        std::to_string(pne_graph_->GetSessionID()) + "_" + std::to_string(subgraph->GetGraphID());
    (void)AttrUtils::SetStr(subgraph, ATTR_NAME_SESSION_GRAPH_ID, session_graph_id);
    // 将子图所包含所有子图的session_graph_id同步刷新，避免并行编译时子图session_graph_id重复导致的算子编译报错
    for (const auto &graph : subgraph->GetAllSubgraphs()) {
      (void)AttrUtils::SetStr(graph, ATTR_NAME_SESSION_GRAPH_ID, session_graph_id);
    }
    GE_CHK_STATUS_RET(engine_->AddGraph(subgraph, *options_),
                      "Failed to add subgraph, name = %s", subgraph->GetName().c_str());
    GELOGD("graph = %s, reassigned inner graph id = %u", subgraph->GetName().c_str(), subgraph->GetGraphID());
    added_graph_ids_.emplace_back(subgraph->GetGraphID());
  }
  return SUCCESS;
}

Status PneModelBuilder::OptimizeGraph(const std::vector<GeTensor> &inputs) {
  if (is_parallel_partitioned_) {
    GE_CHK_STATUS_RET_NOLOG(OptimizePartitionedGraphs());
  } else {
    GE_CHK_STATUS_RET(engine_->OptimizeGraph(inputs, pne_graph_),
                      "[Optimize][Graph] failed, graph = %s, engine = %s",
                      pne_graph_->GetName().c_str(),
                      engine_name_.c_str());
  }
  GELOGI("[Optimize][Graph] successfully, graph = %s, engine = %s",
         pne_graph_->GetName().c_str(),
         engine_name_.c_str());
  return SUCCESS;
}

Status PneModelBuilder::OptimizePartitionedGraphs() {
  std::vector<ComputeGraphPtr> updated_subgraphs;
  for (const auto &subgraph : subgraphs_) {
    GE_CHECK_NOTNULL(subgraph);
    NodePtr original_parent_node = subgraph->GetParentNode();
    GE_CHECK_NOTNULL(original_parent_node, ", subgraph name = %s", subgraph->GetName().c_str());
    GE_CHK_GRAPH_STATUS_RET(PreProcessSubgraphAttrs(subgraph), "PreProcessSubgraphAttrs failed.");
    std::vector<GeTensor> subgraph_inputs;
    GE_CHK_GRAPH_STATUS_RET(CreateNodeInputTensor(original_parent_node, subgraph_inputs),
                            "Failed to crate input tensors");

    auto optimized_subgraph = subgraph;
    GE_CHK_STATUS_RET(engine_->OptimizeGraph(subgraph_inputs, optimized_subgraph),
                      "Failed to optimize subgraph: %s",
                      subgraph->GetName().c_str());
    GELOGI("[Optimize][Subgraph] successfully, subgraph name = %s", optimized_subgraph->GetName().c_str());
    orig_parent_nodes_[optimized_subgraph] = original_parent_node;
    updated_subgraphs.emplace_back(std::move(optimized_subgraph));
  }
  subgraphs_ = std::move(updated_subgraphs);
  return SUCCESS;
}

Status PneModelBuilder::BuildGraph(PneModelPtr &pne_model) {
  if (is_parallel_partitioned_) {
    GE_CHK_STATUS_RET_NOLOG(BuildPartitionedGraphs(pne_model));
  } else {
    GE_CHK_STATUS_RET(engine_->BuildGraph(pne_graph_, pne_model),
                      "[Build][Graph] failed, graph = %s, engine = %s",
                      pne_graph_->GetName().c_str(),
                      engine_name_.c_str());
  }
  GELOGI("[Build][Graph] successfully, subgraph name = %s", pne_graph_->GetName().c_str());
  return SUCCESS;
}

Status PneModelBuilder::BuildPartitionedGraphs(PneModelPtr &pne_model) {
  auto sub_flow_model = MakeShared<FlowModel>();
  GE_CHECK_NOTNULL(sub_flow_model);
  for (auto &subgraph : subgraphs_) {
    auto orig_parent_node = orig_parent_nodes_[subgraph];
    GE_CHECK_NOTNULL(orig_parent_node);
    PneModelPtr submodel = nullptr;
    GE_CHK_STATUS_RET(engine_->BuildGraph(subgraph, submodel),
                      "Failed to build submodel: %s", subgraph->GetName().c_str());
    GELOGI("[Build][Subgraph] successfully, subgraph name = %s", subgraph->GetName().c_str());
    GE_CHK_STATUS_RET(sub_flow_model->AddSubModel(submodel, engine_name_),
                      "Failed to add submodel, name = %s",
                      submodel->GetModelName().c_str());
    GE_CHK_STATUS_RET(RefreshInputTensorDescs(orig_parent_node, subgraph),
                      "Failed to refresh input tensor descs, subgraph = %s",
                      subgraph->GetName().c_str());
    GE_CHK_STATUS_RET(RefreshOutputTensorDescs(orig_parent_node, subgraph),
                      "Failed to refresh output tensor descs, subgraph = %s",
                      subgraph->GetName().c_str());
  }
  std::unique_ptr<ModelRelation> model_relation;
  GE_DUMP(pne_graph_, "BeforeBuildFromRootGraph");
  GE_CHK_STATUS_RET(ModelRelationBuilder().BuildFromRootGraph(*pne_graph_, model_relation),
                    "Failed to build ModelRelation from root graph: %s.",
                    pne_graph_->GetName().c_str());
  sub_flow_model->SetRootGraph(pne_graph_);
  sub_flow_model->SetModelRelation(std::shared_ptr<ModelRelation>(model_relation.release()));
  sub_flow_model->SetModelType(engine_name_);
  sub_flow_model->SetModelName(pne_graph_->GetName());
  pne_model = std::move(sub_flow_model);
  return SUCCESS;
}

Status PneModelBuilder::PreProcessSubgraphAttrs(const ComputeGraphPtr &subgraph) {
  for (const auto &node : subgraph->GetDirectNode()) {
    if (node->GetType() == DATA) {
      int64_t parent_node_index = 0;
      if (AttrUtils::GetInt(node->GetOpDesc(), ATTR_NAME_PARENT_NODE_INDEX, parent_node_index)) {
        (void) node->GetOpDesc()->DelAttr(ATTR_NAME_PARENT_NODE_INDEX);
        (void) AttrUtils::SetInt(node->GetOpDesc(), ATTR_NAME_INDEX, parent_node_index);
      }
      continue;
    }
    if (node->GetType() == NETOUTPUT) {
      for (size_t index = 0UL; index < node->GetOpDesc()->GetAllInputsSize(); index++) {
        const auto &in_tensor = node->GetOpDesc()->MutableInputDesc(index);
        GE_CHECK_NOTNULL(in_tensor);
        size_t parent_node_index = 0;
        if (AttrUtils::GetInt(in_tensor, ATTR_NAME_PARENT_NODE_INDEX, parent_node_index)) {
          (void) in_tensor->DelAttr(ATTR_NAME_PARENT_NODE_INDEX);
        }
      }
      continue;
    }
  }

  subgraph->SetParentNode(nullptr);
  subgraph->SetParentGraph(nullptr);
  GELOGD("[Subgraph][PreProcess] graph name:%s", subgraph->GetName().c_str());
  return SUCCESS;
}

Status PneModelBuilder::CreateNodeInputTensor(const NodePtr &node, std::vector<GeTensor> &input_tensors) {
  for (const auto &parent_input : node->GetAllInDataAnchors()) {
    GE_CHECK_NOTNULL(parent_input);
    const auto &peer_out = parent_input->GetPeerOutAnchor();
    GE_CHECK_NOTNULL(peer_out);
    const auto &peer_out_idx = peer_out->GetIdx();
    const auto &src_tensor_desc = peer_out->GetOwnerNode()->GetOpDesc()->GetOutputDescPtr(peer_out_idx);
    GE_CHECK_NOTNULL(src_tensor_desc);
    input_tensors.emplace_back(GeTensor(*src_tensor_desc));
  }
  return SUCCESS;
}

Status PneModelBuilder::RefreshInputTensorDescs(const NodePtr &parent_node, const ComputeGraphPtr &compute_graph) {
  const auto &op_desc = parent_node->GetOpDesc();
  GE_CHECK_NOTNULL(op_desc);
  std::map<int32_t, OpDescPtr> input_ops;
  // partitioned call generated by partitioner does NOT have optional input/output
  for (auto &node_and_out_anchor : parent_node->GetInDataNodesAndAnchors()) {
    const auto &src_node = node_and_out_anchor.first;
    if (src_node->GetType() == DATA) {
      const auto &anchor = node_and_out_anchor.second;
      GE_CHECK_NOTNULL(anchor);
      const auto &peer_anchor = anchor->GetFirstPeerAnchor();
      GE_CHECK_NOTNULL(peer_anchor);
      auto subgraph_data_index = peer_anchor->GetIdx();
      input_ops[subgraph_data_index] = src_node->GetOpDesc();
    }
  }

  if (input_ops.empty()) {
    GELOGD("subgraph [%s] does NOT connected to parent inputs", compute_graph->GetName().c_str());
    return SUCCESS;
  }

  for (const auto &node : compute_graph->GetDirectNode()) {
    if (node->GetType() == DATA) {
      int32_t data_index = -1;
      GE_CHK_BOOL_RET_STATUS(AttrUtils::GetInt(node->GetOpDesc(), ATTR_NAME_INDEX, data_index),
                             FAILED, "Failed to get data index, node = %s", node->GetName().c_str());
      const auto &it = input_ops.find(data_index);
      if (it == input_ops.cend()) {
        continue;
      }
      auto &data_op = it->second;
      data_op->UpdateOutputDesc(kDataOutputTensorIndex, node->GetOpDesc()->GetOutputDesc(kDataOutputTensorIndex));
      GELOGD("Update data node [%s] by node [%s] in subgraph [%s]",
             data_op->GetName().c_str(),
             node->GetName().c_str(),
             compute_graph->GetName().c_str());
      input_ops.erase(it);
    }
  }

  if (!input_ops.empty()) {
    for (const auto &it : input_ops) {
      GELOGE(INTERNAL_ERROR, "%s is not updated, subgraph index = %d", it.second->GetName().c_str(), it.first);
    }
    return INTERNAL_ERROR;
  }

  return SUCCESS;
}

Status PneModelBuilder::RefreshOutputTensorDescs(const NodePtr &parent_node,
                                                 const ComputeGraphPtr &compute_graph) {
  std::map<int32_t, GeTensorDescPtr> output_tensor_descs;
  for (auto &node_and_in_anchor : parent_node->GetOutDataNodesAndAnchors()) {
    const auto &dst_node = node_and_in_anchor.first;
    if (dst_node->GetType() == NETOUTPUT) {
      const auto &anchor = node_and_in_anchor.second;
      GE_ASSERT_NOTNULL(anchor);
      const auto &peer_anchor = anchor->GetPeerOutAnchor();
      GE_ASSERT_NOTNULL(peer_anchor);
      auto subgraph_output_index = peer_anchor->GetIdx();
      const auto &subgraph_output_desc = dst_node->GetOpDesc()->MutableInputDesc(subgraph_output_index);
      GE_CHECK_NOTNULL(subgraph_output_desc);
      auto parent_output_index = node_and_in_anchor.second->GetIdx();
      auto parent_output_desc = dst_node->GetOpDesc()->MutableInputDesc(parent_output_index);
      GE_CHECK_NOTNULL(parent_output_desc);
      *parent_output_desc = *subgraph_output_desc;
      GELOGD("Update output [%s:%d] by subgraph [%s] output [%d]",
             dst_node->GetName().c_str(),
             parent_output_index,
             compute_graph->GetName().c_str(),
             subgraph_output_index);
    }
  }
  return SUCCESS;
}

const ComputeGraphPtr &PneModelBuilder::GetGraph() const {
  return pne_graph_;
}
}  // namespace ge
