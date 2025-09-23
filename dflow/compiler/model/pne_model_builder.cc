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

namespace ge {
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

void PneModelBuilder::SetIsEnginePartitioned(bool is_engine_partitioned) {
  is_engine_partitioned_ = is_engine_partitioned;
}

Status PneModelBuilder::BuildModel(const std::vector<GeTensor> &inputs, PneModelPtr &pne_model) {
  GE_CHECK_NOTNULL(pne_graph_);
  GE_CHK_STATUS_RET_NOLOG(PreBuildModel());
  GE_CHK_STATUS_RET_NOLOG(OptimizeGraph(inputs));
  GE_CHK_STATUS_RET_NOLOG(BuildGraph(pne_model));
  GELOGI("[Build][PneModel] successfully, graph = %s, engine = %s",
         pne_graph_->GetName().c_str(),
         engine_name_.c_str());
  return SUCCESS;
}

Status PneModelBuilder::PreBuildModel() {
  if (!is_engine_partitioned_) {
    GELOGD("Graph [%s] was NOT partitioned by any means", pne_graph_->GetName().c_str());
    return SUCCESS;
  }
  pne_graph_->SetGraphID(inner_graph_id_gen_++);
  std::string session_graph_id =
      std::to_string(pne_graph_->GetSessionID()) + "_" + std::to_string(pne_graph_->GetGraphID());
  (void)AttrUtils::SetStr(pne_graph_, ATTR_NAME_SESSION_GRAPH_ID, session_graph_id);
  // 将子图所包含所有子图的session_graph_id同步刷新，避免并行编译时子图session_graph_id重复导致的算子编译报错
  for (const auto &graph : pne_graph_->GetAllSubgraphs()) {
    (void)AttrUtils::SetStr(graph, ATTR_NAME_SESSION_GRAPH_ID, session_graph_id);
  }
  GE_CHK_STATUS_RET(engine_->AddGraph(pne_graph_, *options_),
                    "Failed to add subgraph, name = %s", pne_graph_->GetName().c_str());
  GELOGD("graph = %s, reassigned inner graph id = %u", pne_graph_->GetName().c_str(), pne_graph_->GetGraphID());
  added_graph_ids_.emplace_back(pne_graph_->GetGraphID());
  return SUCCESS;
}

Status PneModelBuilder::OptimizeGraph(const std::vector<GeTensor> &inputs) {
  GE_CHK_STATUS_RET(engine_->OptimizeGraph(inputs, pne_graph_),
                    "[Optimize][Graph] failed, graph = %s, engine = %s",
                    pne_graph_->GetName().c_str(),
                    engine_name_.c_str());
  GELOGI("[Optimize][Graph] successfully, graph = %s, engine = %s",
         pne_graph_->GetName().c_str(),
         engine_name_.c_str());
  return SUCCESS;
}

Status PneModelBuilder::BuildGraph(PneModelPtr &pne_model) {
  GE_CHK_STATUS_RET(engine_->BuildGraph(pne_graph_, pne_model),
                    "[Build][Graph] failed, graph = %s, engine = %s",
                    pne_graph_->GetName().c_str(),
                    engine_name_.c_str());
  GELOGI("[Build][Graph] successfully, subgraph name = %s", pne_graph_->GetName().c_str());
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

const ComputeGraphPtr &PneModelBuilder::GetGraph() const {
  return pne_graph_;
}
}  // namespace ge
