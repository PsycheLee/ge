/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "dflow/inc/data_flow/model/flow_model_helper.h"
#include <fstream>
#include "graph/debug/ge_attr_define.h"
#include "common/helper/model_parser_base.h"
#include "common/helper/model_helper.h"
#include "dflow/base/model/flow_model_om_loader.h"
#include "dflow/base/model/flow_model_om_saver.h"
#include "graph/build/memory/var_mem_assign_util.h"
#include "graph/utils/graph_utils.h"
#include "graph/utils/op_type_utils.h"
#include "dflow/inc/data_flow/model/graph_model.h"

namespace ge {
Status FlowModelHelper::LoadToFlowModel(const std::string &model_path, FlowModelPtr &flow_model,
                                        const std::string &split_om_data_base_dir) {
  flow_model = nullptr;
  ModelData model;
  // Load model from file, default 0 priority.
  GE_CHK_STATUS_RET_NOLOG(ModelParserBase::LoadFromFile(model_path.c_str(), 0, model));
  GE_MAKE_GUARD(model_guard, [&model]() {
    if (model.model_data != nullptr) {
      delete[] static_cast<char *>(model.model_data);
      model.model_data = nullptr;
    }
  });

  const ModelFileHeader *mdl_file_header = nullptr;
  auto ret = ModelHelper::GetModelFileHead(model, mdl_file_header);
  GE_CHK_STATUS_RET(ret, "Failed to get model file head, model_path:%s", model_path.c_str());

  if (mdl_file_header->modeltype != MODEL_TYPE_FLOW_MODEL) {
    ret = LoadGeRootModelToFlowModel(model, flow_model);
    GE_CHK_STATUS_RET(ret, "Failed to load root model to flow model, model_path:%s", model_path.c_str());
  } else {
    ret = FlowModelOmLoader::LoadToFlowModel(model, flow_model, split_om_data_base_dir);
    GE_CHK_STATUS_RET(ret, "Failed to load flow model, model_path:%s", model_path.c_str());
  }
  return SUCCESS;
}

Status FlowModelHelper::LoadGeRootModelToFlowModel(const ModelData &model, FlowModelPtr &flow_model) {
  ModelHelper model_helper;
  GE_CHK_STATUS_RET(model_helper.LoadRootModel(model), "[Load][RootModel] failed.");
  auto ge_root_model = model_helper.GetGeRootModel();
  GE_CHECK_NOTNULL(ge_root_model);
  GE_CHECK_NOTNULL(ge_root_model->GetRootGraph());
  GELOGD("load ge root model success, model_name=%s, graph=%s.", ge_root_model->GetModelName().c_str(),
         ge_root_model->GetRootGraph()->GetName().c_str());
  // ge root model dynamic model name is empty, need set by graph name.
  if (ge_root_model->GetModelName().empty()) {
    ge_root_model->SetModelName(ge_root_model->GetRootGraph()->GetName());
  }
  flow_model = MakeShared<FlowModel>(ge_root_model->GetRootGraph());
  GE_CHECK_NOTNULL(flow_model);
  auto graph_model = MakeShared<ge::GraphModel>(ge_root_model);
  GE_CHECK_NOTNULL(graph_model);
  Status ret = flow_model->AddSubModel(graph_model, PNE_ID_NPU);
  GE_CHK_STATUS_RET(ret, "AddSubModel failed, model_name=%s.", ge_root_model->GetModelName().c_str());
  return ret;
}

Status FlowModelHelper::UpdateGeModelSessionId(const FlowModelPtr &flow_model, const uint64_t session_id) {
  for (const auto &submodel_pair : flow_model->GetSubmodels()) {
    const auto &submodel = submodel_pair.second;
    const auto graph_model = std::dynamic_pointer_cast<GraphModel>(submodel);
    if (graph_model == nullptr) {
      continue;
    }
    const auto &ge_root_model = graph_model->GetGeRootModel();
    if (ge_root_model == nullptr) {
      continue;
    }
    const auto &ge_models = ge_root_model->GetSubgraphInstanceNameToModel();
    for (const auto &pair : ge_models) {
      const auto &ge_model = pair.second;
      uint64_t old_session_id = std::numeric_limits<uint64_t>::max();
      (void)AttrUtils::GetInt(ge_model, MODEL_ATTR_SESSION_ID, old_session_id);
      if (old_session_id != session_id) {
        GE_ASSERT_TRUE(AttrUtils::SetInt(ge_model, MODEL_ATTR_SESSION_ID, session_id));
        GELOGI("update ge model[%s] session id from %llu to %llu",
               ge_model->GetName().c_str(), old_session_id, session_id);
      }
    }
  }
  return SUCCESS;
}

Status FlowModelHelper::UpdateSessionGraphId(const FlowModelPtr &flow_model, const std::string &session_graph_id) {
  std::set<PneModelPtr> refreshed_models;
  return UpdateSessionGraphId(flow_model, session_graph_id, refreshed_models);
}

Status FlowModelHelper::UpdateSessionGraphId(const FlowModelPtr &flow_model,
                                             const std::string &session_graph_id,
                                             std::set<PneModelPtr> &refreshed_models) {
  const auto &root_graph = flow_model->GetRootGraph();
  GE_CHECK_NOTNULL(root_graph, ", flow model root graph is null");
  std::string old_session_graph_id;
  if (AttrUtils::GetStr(*root_graph, ATTR_NAME_SESSION_GRAPH_ID, old_session_graph_id) &&
      (old_session_graph_id == session_graph_id)) {
    GELOGD("session graph id is same, no need update.");
    return SUCCESS;
  }
  // -1 is offline session, no need to update
  if (old_session_graph_id.find("-1") != std::string::npos) {
    GELOGI("old session graph id[%s] is offline, no need update.", old_session_graph_id.c_str());
    return SUCCESS;
  }
  GELOGI("need update graph[%s] session graph id from %s to %s.", root_graph->GetName().c_str(),
         old_session_graph_id.c_str(), session_graph_id.c_str());
  bool root_refreshed = false;
  GE_CHK_STATUS_RET(UpdateSessionGraphId(root_graph, session_graph_id, root_refreshed),
                    "update graph[%s] session graph id failed",
                    root_graph->GetName().c_str());
  for (const auto &submodel_pair : flow_model->GetSubmodels()) {
    const auto &submodel = submodel_pair.second;
    bool refreshed = false;
    GE_CHK_STATUS_RET(UpdateSessionGraphId(submodel->GetRootGraph(), session_graph_id, refreshed),
                      "update submodel[%s] session graph id failed", submodel->GetModelName().c_str());
    if ((submodel->GetModelType() == PNE_ID_NPU) || (submodel->GetModelType() == PNE_ID_CPU)) {
      const auto graph_model = std::dynamic_pointer_cast<GraphModel>(submodel);
      GE_CHECK_NOTNULL(graph_model, ", submodel is not GraphModel, model name=%s, model type=%s.",
                       submodel->GetModelName().c_str(), submodel->GetModelType().c_str());
      const auto &ge_root_model = graph_model->GetGeRootModel();
      GE_CHECK_NOTNULL(ge_root_model, ", submodel GetGeRootModel is null, model name=%s, model type=%s.",
                       submodel->GetModelName().c_str(), submodel->GetModelType().c_str());
      const auto &ge_models = ge_root_model->GetSubgraphInstanceNameToModel();
      for (const auto &pair : ge_models) {
        const auto &ge_model = pair.second;
        GE_CHK_STATUS_RET(UpdateSessionGraphId(ge_model->GetGraph(), session_graph_id, refreshed),
                          "update ge model[%s] session graph id failed", ge_model->GetName().c_str());
      }
    }
    if (refreshed) {
      refreshed_models.emplace(submodel);
    }
  }
  return SUCCESS;
}

Status FlowModelHelper::UpdateSessionGraphId(const ComputeGraphPtr &graph,
                                             const std::string &session_graph_id,
                                             bool &refreshed) {
  GE_CHECK_NOTNULL(graph, ", flow model root graph is null");
  std::string value;
  if (AttrUtils::GetStr(*graph, ATTR_NAME_SESSION_GRAPH_ID, value) && (value == session_graph_id)) {
    GELOGD("graph[%s] session graph id is same, no need update.", graph->GetName().c_str());
    return SUCCESS;
  }
  refreshed = true;
  GELOGI("need update graph[%s] session graph id from %s to %s.", graph->GetName().c_str(), value.c_str(),
         session_graph_id.c_str());
  GE_CHK_BOOL_RET_STATUS(AttrUtils::SetStr(*graph, ATTR_NAME_SESSION_GRAPH_ID, session_graph_id), FAILED,
                         "Set ATTR_NAME_SESSION_GRAPH_ID[%s] failed for graph:%s", session_graph_id.c_str(),
                         graph->GetName().c_str());
  for (const auto &node : graph->GetDirectNode()) {
    const auto &opdesc = node->GetOpDesc();
    GE_CHECK_NOTNULL(opdesc);
    std::string op_session_graph_id;
    bool get_success = AttrUtils::GetStr(opdesc, ATTR_NAME_SESSION_GRAPH_ID, op_session_graph_id);
    // some op save session graph id in opdesc
    if (get_success && (op_session_graph_id != session_graph_id)) {
      GE_CHK_BOOL_RET_STATUS(AttrUtils::SetStr(opdesc, ATTR_NAME_SESSION_GRAPH_ID, session_graph_id), FAILED,
                             "Set ATTR_NAME_SESSION_GRAPH_ID[%s] failed for op:%s", session_graph_id.c_str(),
                             opdesc->GetName().c_str());
    }
  }
  for (const auto &subgraph : graph->GetAllSubgraphs()) {
    GE_CHK_BOOL_RET_STATUS(AttrUtils::SetStr(*subgraph, ATTR_NAME_SESSION_GRAPH_ID, session_graph_id), FAILED,
                           "Set ATTR_NAME_SESSION_GRAPH_ID[%s] failed for graph:%s", session_graph_id.c_str(),
                           subgraph->GetName().c_str());
  }
  return SUCCESS;
}

Status FlowModelHelper::SaveToOmModel(const FlowModelPtr &flow_model, const std::string &output_file) {
  FlowModelOmSaver om_saver(flow_model);
  return om_saver.SaveToOm(output_file);
}

Status FlowModelHelper::LoadFlowModelFromBuffData(const ModelBufferData &model_buffer_data,
                                                  ge::FlowModelPtr &flow_model) {
  ge::ModelData model_data;
  model_data.model_data = model_buffer_data.data.get();
  model_data.model_len = model_buffer_data.length;

  return TransModelDataToFlowModel(model_data, flow_model);
}

Status FlowModelHelper::LoadFlowModelFromOmFile(const char_t *const model_path, ge::FlowModelPtr &flow_model) {
  flow_model = nullptr;
  ModelData model;
  // Load model from file, default 0 priority.
  GE_CHK_STATUS_RET_NOLOG(ModelParserBase::LoadFromFile(model_path, 0, model));
  GE_MAKE_GUARD(model_guard, [&model]() {
    if (model.model_data != nullptr) {
      delete[] static_cast<char *>(model.model_data);
      model.model_data = nullptr;
    }
  });
  return TransModelDataToFlowModel(model, flow_model);
}

Status FlowModelHelper::TransModelDataToFlowModel(const ge::ModelData &model_data, ge::FlowModelPtr &flow_model) {
  const ModelFileHeader *mdl_file_header = nullptr;
  auto ret = ModelHelper::GetModelFileHead(model_data, mdl_file_header);
  GE_CHK_STATUS_RET(ret, "Failed to get model file header, model_name:%s", model_data.om_name.c_str());
  GELOGI("model_name:%s, mdl_file_header name:%s, model_type:%d", model_data.om_name.c_str(), mdl_file_header->name,
         mdl_file_header->modeltype);

  if (mdl_file_header->modeltype != MODEL_TYPE_FLOW_MODEL) {
    GELOGI("mdl_file_header->modeltype = %d.", mdl_file_header->modeltype);
    ret = LoadGeRootModelToFlowModel(model_data, flow_model);
    GE_CHK_STATUS_RET(ret, "Failed to load root model to flow model, om_name:%s.", model_data.om_name.c_str());
    if (flow_model->GetModelRelation() == nullptr) {
      GELOGI("flow_model->GetModelRelation() == nullptr");
      auto sub_model_relation = std::make_shared<ge::ModelRelation>();
      GE_CHECK_NOTNULL(sub_model_relation);
      const auto &graph = flow_model->GetRootGraph();
      GE_DUMP(graph, "flow_model_" + graph->GetName());
      GE_CHK_STATUS_RET(ge::ModelRelationBuilder().BuildForSingleModel(*graph, *sub_model_relation),
                        "Failed to build model relation for graph[%s].", graph->GetName().c_str());
      flow_model->SetModelRelation(sub_model_relation);
    }
  } else {
    GELOGI("mdl_file_header->modeltype == MODEL_TYPE_FLOW_MODEL.");
    ret = FlowModelOmLoader::LoadToFlowModel(model_data, flow_model);
    GE_CHK_STATUS_RET(ret, "Failed to load flow model, om_name:%s", model_data.om_path.c_str());
  }
  return ge::SUCCESS;
}

Status FlowModelHelper::MergeFlowModels(const std::vector<ge::FlowModelPtr> &flow_models,
                                        FlowModelPtr &root_flow_model) {
  // 图结构不重要, Data/NetOutput一致就行, 暂先简单构图
  root_flow_model = ge::MakeShared<ge::FlowModel>(flow_models[0]->GetRootGraph());
  GE_ASSERT_NOTNULL(root_flow_model);
  // set this attribute to enable LoadModelWithData
  (void) ge::AttrUtils::SetBool(root_flow_model->GetRootGraph(), ge::ATTR_NAME_PARALLEL_SHARDED, true);
  auto model_relation = ge::MakeShared<ge::ModelRelation>();
  GE_ASSERT_NOTNULL(model_relation);
  for (const auto &node : root_flow_model->GetRootGraph()->GetDirectNode()) {
    const auto op_type = ge::NodeUtils::GetNodeType(node);
    if (ge::OpTypeUtils::IsDataNode(op_type)) {
      model_relation->endpoints.emplace_back(node->GetName(), ge::EndpointType::kQueue);
      model_relation->root_model_endpoint_info.input_endpoint_names.emplace_back(node->GetName());
    } else if (op_type == ge::NETOUTPUT) {
      for (size_t i = 0U; i < node->GetOpDesc()->GetInputsSize(); ++i) {
        const std::string endpoint_name = "Output_" + std::to_string(i);
        model_relation->endpoints.emplace_back(endpoint_name, ge::EndpointType::kQueue);
        model_relation->root_model_endpoint_info.output_endpoint_names.emplace_back(endpoint_name);
      }
    }
  }
  for (size_t i = 0U; i < flow_models.size(); ++i) {
    const auto &flow_model = flow_models[i];
    const auto &submodel = flow_model->GetSubmodels().begin()->second;
    const auto logical_device_id = submodel->GetLogicDeviceId();
    GE_CHK_BOOL_RET_STATUS(!logical_device_id.empty(),
                           ge::PARAM_INVALID,
                           "logical_device_id is empty, model_name = %s",
                           submodel->GetModelName().c_str());
    GE_CHK_STATUS_RET(submodel->SetLogicDeviceId(logical_device_id), "Failed to set logical dev id");
    GELOGI("[%s] set logical_device_id: %s", submodel->GetModelName().c_str(), logical_device_id.c_str());
    GE_CHK_STATUS_RET(root_flow_model->MergeHcomClusterInfo(*flow_model), "Failed to merge hcom cluster");
    GE_CHK_STATUS_RET(root_flow_model->AddSubModel(submodel, submodel->GetModelType()));
    auto submodel_endpoint_info = model_relation->root_model_endpoint_info;
    if (i != 0U) {
      submodel_endpoint_info.output_endpoint_names.clear();
    }
    model_relation->submodel_endpoint_infos[submodel->GetModelName()] = std::move(submodel_endpoint_info);
  }
  root_flow_model->SetModelRelation(model_relation);
  return ge::SUCCESS;
}

PneModelPtr FlowModelHelper::ToPneModel(const GeRootModelPtr &root_model, const std::string &model_type) {
  GE_ASSERT_NOTNULL(root_model);
  auto graph_model = MakeShared<ge::GraphModel>(root_model);
  GE_ASSERT_NOTNULL(graph_model);
  graph_model->SetModelType(model_type);
  return graph_model;
}
}  // namespace ge
