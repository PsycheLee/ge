/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "dflow/compiler/model/pne_model_builder.h"

namespace ge {
std::atomic<uint32_t> PneModelBuilder::inner_graph_id_gen_{2000000000};

PneModelBuilder::PneModelBuilder(ProcessNodeEngine &engine,
                                 ComputeGraphPtr pne_graph,
                                 const std::map<std::string, std::string> &options)
    : engine_(&engine), pne_graph_(std::move(pne_graph)), options_(&options) {
  engine_name_ = engine.GetEngineName();
}

PneModelBuilder::~PneModelBuilder() {
  for (auto graph_id : added_graph_ids_) {
    engine_->RemoveGraph(graph_id);
  }
}

void PneModelBuilder::SetIsNeedResetGraphId(bool is_need_reset_graph_id) {
  is_need_reset_graph_id_ = is_need_reset_graph_id;
}

Status PneModelBuilder::BuildModel(const std::vector<GeTensor> &inputs, PneModelPtr &pne_model) {
  GE_CHECK_NOTNULL(pne_graph_);
  GE_CHK_STATUS_RET_NOLOG(AddGraph());
  GE_CHK_STATUS_RET_NOLOG(OptimizeGraph(inputs));
  GE_CHK_STATUS_RET_NOLOG(BuildGraph(pne_model));
  GELOGI("[Build][PneModel] successfully, graph = %s, engine = %s",
         pne_graph_->GetName().c_str(),
         engine_name_.c_str());
  return SUCCESS;
}

Status PneModelBuilder::AddGraph() {
  if (is_need_reset_graph_id_) {
    pne_graph_->SetGraphID(inner_graph_id_gen_++);
    GELOGD("graph = %s, reassigned inner graph id = %u", pne_graph_->GetName().c_str(), pne_graph_->GetGraphID());
  }
  GE_CHK_STATUS_RET(engine_->AddGraph(pne_graph_, *options_),
                    "Failed to add subgraph, name = %s", pne_graph_->GetName().c_str());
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
}  // namespace ge
