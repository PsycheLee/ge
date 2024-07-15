/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "common/llm_flow_model_saver.h"
#include <numeric>
#include "common/thread_pool.h"
#include "common/model/model_relation.h"
#include "common/llm_utils.h"
#include "framework/common/types.h"
#include "framework/pne/flow_model_helper.h"
#include "graph/debug/ge_attr_define.h"
#include "graph/utils/graph_utils.h"

namespace llm {
namespace {
constexpr const char kFlowModelNamePrefix[] = "flow_model_cluster_";
constexpr const char kPostProcessModelNamePrefix[] = "postprocess_flow_model_cluster_";
}  // namespace

llm::LlmFlowModelSaver::LlmFlowModelSaver(const DeployInfo &deploy_info, std::vector<std::string> om_paths) :
    om_paths_(std::move(om_paths)), deploy_info_(deploy_info) {}

ge::Status LlmFlowModelSaver::SaveToOm(uint64_t cluster_id, bool need_merge,
                                       std::vector<std::string> &flow_model_paths, size_t model_index) {
  const auto &device_indices = deploy_info_.GetDeviceIndices();
  ge::ThreadPool thread_pool(device_indices.size());
  std::vector<ge::FlowModelPtr> flow_models(device_indices.size());
  std::vector<std::future<ge::Status>> results;
  flow_model_paths.resize(device_indices.size());
  for (size_t i = 0U; i < device_indices.size(); ++i) {
    const auto device_index = device_indices[i];
    auto func = [i, model_index, device_index, cluster_id, need_merge, &flow_models, &flow_model_paths,
                 this]() -> ge::Status {
      ge::FlowModelPtr flow_model;
      std::string om_name;
      GE_CHK_STATUS_RET_NOLOG(GetFlowModel(cluster_id, model_index, device_index, flow_model, om_name));
      GE_ASSERT_TRUE(!flow_model->GetSubmodels().empty(), "%s submodules is empty.",
                     flow_model->GetModelName().c_str());
      SetHcomInfoToFlowModel(device_index, flow_model);
      if (need_merge) {
        std::lock_guard<std::mutex> lk(mu_);
        flow_models[i] = std::move(flow_model);
      } else {
        GE_CHK_STATUS_RET(SaveFlowModelToOm(cluster_id, model_index, i, om_name, flow_model, true),
                          "SaveToOmModel failed, flow_model:%s.",
                          flow_model->GetModelName().c_str());
        std::lock_guard<std::mutex> lk(mu_);
        flow_model_paths[i] = om_name;
      }
      return ge::SUCCESS;
    };
    std::future<ge::Status> f = thread_pool.commit(func);
    GE_CHK_BOOL_RET_STATUS(f.valid(), ge::FAILED, "save flow model to om failed.");
    results.emplace_back(std::move(f));
  }
  for (auto &result : results) {
    GE_CHK_BOOL_RET_STATUS(result.get() == ge::SUCCESS, ge::FAILED, "save om's flow model to om failed");
  }
  if (need_merge) {
    if (prefix_path_.empty()) {
      const auto &om_path = om_paths_[device_indices.front()];
      GE_CHK_STATUS_RET(LLMUtils::GetFolderPath(om_path, prefix_path_),
                        "GetFolderPath failed, om_path: [%s]",
                        om_path.c_str());
      GELOGI("om_path:%s prefix_path:%s", om_path.c_str(), prefix_path_.c_str());
    }
    GE_CHK_STATUS_RET(SaveFlowModelsToOm(cluster_id, model_index, flow_models, prefix_path_, flow_model_paths),
                      "Failed to merge flow models");
  }
  return ge::SUCCESS;
}

ge::Status LlmFlowModelSaver::SaveFlowModelsToOm(uint64_t cluster_id,
                                                 size_t model_index,
                                                 const std::vector<ge::FlowModelPtr> &flow_models,
                                                 const std::string &prefix_path,
                                                 std::vector<std::string> &flow_model_paths) {
  const auto &device_indices = deploy_info_.GetDeviceIndices();
  const auto &logical_device_ids = deploy_info_.GetLogicalDeviceIds();
  GE_CHK_BOOL_RET_STATUS(flow_models.size() == device_indices.size(),
                         ge::LLM_PARAM_INVALID,
                         "expect %zu models, but got %zu",
                         device_indices.size(), flow_models.size());
  for (size_t i = 0U; i < flow_models.size(); ++i) {
    const auto &flow_model = flow_models[i];
    auto &submodel = flow_model->GetSubmodels().cbegin()->second;
    const auto device_index = device_indices[i];
    submodel->SetLogicDeviceId(logical_device_ids[device_index]);
    (void) ge::AttrUtils::SetBool(flow_model->GetRootGraph(), ge::ATTR_NAME_PARALLEL_SHARDED, true);
    GELOGI("model [%s] set logical_device_id = %s",
           submodel->GetModelName().c_str(),
           logical_device_ids[device_index].c_str());
  }

  const auto device_indices_str = ge::StringUtils::Join(device_indices.cbegin(), device_indices.cend(), "_");
  const auto &rank_ids = deploy_info_.GetRankIds();
  const auto rank_ids_str = ge::StringUtils::Join(rank_ids.cbegin(), rank_ids.cend(), "_");
  const std::string &om_name = LLMUtils::FormatAbsolutePath(prefix_path) +
      kFlowModelNamePrefix + std::to_string(cluster_id) +
      "_model_" + std::to_string(model_index) +
      "_index_" + device_indices_str +
      "_rank_" + rank_ids_str + ".om";
  flow_model_paths = {om_name};
  if (flow_models.size() == 1U) {
    const auto device_index = device_indices.front();
    GE_CHK_STATUS_RET(SaveFlowModelToOm(cluster_id, model_index, device_index, om_name, flow_models.front(), true),
                      "SaveToOmModel failed, flow_model:%s.", flow_models.front()->GetModelName().c_str());
    return ge::SUCCESS;
  }
  ge::FlowModelPtr root_flow_model;
  GE_CHK_STATUS_RET(ge::FlowModelHelper::MergeFlowModels(flow_models, root_flow_model), "Failed to merge flow models");
  GE_CHK_STATUS_RET(SaveFlowModelToOm(cluster_id, model_index, 0U, om_name, root_flow_model, true),
                    "SaveToOmModel failed, flow_model:%s.", root_flow_model->GetModelName().c_str());
  return ge::SUCCESS;
}

ge::Status LlmFlowModelSaver::SaveFlowModelToOm(uint64_t cluster_id,
                                                size_t model_index,
                                                uint32_t idx,
                                                const std::string &om_name,
                                                const ge::FlowModelPtr &flow_model,
                                                bool need_hcom_info) {
  GE_ASSERT_TRUE(!flow_model->GetSubmodels().empty(), "%s submodules is empty.", flow_model->GetModelName().c_str());
  const std::string &flow_model_name = flow_model->GetSubmodels().begin()->first;
  GELOGD("flow_model_name: %s.", flow_model_name.c_str());
  GE_CHECK_NOTNULL(flow_model, "flow model is nullptr");
  GE_CHK_STATUS_RET(RenameFileConstant(flow_model, model_index, idx), "rename flow model:%s file constant name failed",
                    flow_model_name.c_str());
  const std::string prefix = need_hcom_info ? kFlowModelNamePrefix : kPostProcessModelNamePrefix;
  const std::string &dump_name = prefix + std::to_string(cluster_id) + std::to_string(idx);
  GE_DUMP(flow_model->GetRootGraph(), dump_name);
  GE_CHK_STATUS_RET(ge::FlowModelHelper::SaveToOmModel(flow_model, om_name), "SaveToOmModel failed, flow_model:%s.",
                    flow_model->GetModelName().c_str());
  GELOGI("flow_model_om_lists[%u]:%s.", idx, om_name.c_str());
  return ge::SUCCESS;
}

ge::Status LlmFlowModelSaver::RenameFileConstant(const ge::FlowModelPtr &flow_model, size_t model_index,
                                                 uint32_t suffix) {
  for (const auto &name_and_pne_submodule : flow_model->GetSubmodels()) {
    auto &sub_pne_model = name_and_pne_submodule.second;
    GE_CHECK_NOTNULL(sub_pne_model);
    auto &pne_root_graph = sub_pne_model->GetRootGraph();
    GE_CHECK_NOTNULL(pne_root_graph);
    for (const auto &node : pne_root_graph->GetAllNodes()) {
      if (node->GetType() == ge::FILECONSTANT) {
        auto op_desc = node->GetOpDesc();
        GE_CHECK_NOTNULL(op_desc);
        GELOGD("set file constant name from %s to %s.", op_desc->GetName().c_str(),
               (op_desc->GetName() + std::to_string(suffix)).c_str());
        op_desc->SetName(op_desc->GetName() + "_model_" + std::to_string(model_index) + "_" + std::to_string(suffix));
      }
    }
  }
  return ge::SUCCESS;
}

void LlmFlowModelSaver::SetHcomInfoToFlowModel(const size_t device_index, const ge::FlowModelPtr &flow_model) const {
  const std::string &flow_model_name = flow_model->GetSubmodels().begin()->first;
  GELOGD("flow_model_name: %s.", flow_model_name.c_str());
  const auto &hcom_cluster_descs = deploy_info_.GetHcomClusterDesc();
  const auto &device_to_rank_ids = deploy_info_.GetDeviceToRankIds();
  flow_model->SetDeviceToRankIds(device_to_rank_ids);
  flow_model->SetHcomClusterDescs(hcom_cluster_descs);
  std::map<std::string, std::pair<std::string, uint32_t>> model_name_to_cluster_and_rank_id;
  const auto rank_id = deploy_info_.GetRankIds()[device_index];
  model_name_to_cluster_and_rank_id[flow_model_name] =
      std::pair<std::string, uint32_t>{hcom_cluster_descs.begin()->first, rank_id};
  flow_model->SetModelNameToClusterAndRankId(model_name_to_cluster_and_rank_id);
  GELOGI("flow_model_name:%s, cluster_name:%s, rank_id:%u.", flow_model_name.c_str(),
         hcom_cluster_descs.begin()->first.c_str(), rank_id);
}

LlmFlowModelSaverFromOmList::LlmFlowModelSaverFromOmList(const DeployInfo &deploy_info,
                                                         const std::vector<std::string> &om_paths)
    : LlmFlowModelSaver(deploy_info, om_paths) {
}

ge::Status LlmFlowModelSaverFromOmList::GetFlowModel(uint64_t cluster_id,
                                                     size_t model_index,
                                                     size_t device_index,
                                                     ge::FlowModelPtr &flow_model,
                                                     std::string &om_name) {
  GE_CHK_BOOL_RET_STATUS(device_index < om_paths_.size(), ge::LLM_PARAM_INVALID,
                         "device_index (%zu) of of range [0, %zu)", device_index, om_paths_.size());
  const auto &om_path = om_paths_[device_index];
  GE_CHK_STATUS_RET(ge::FlowModelHelper::LoadFlowModelFromOmFile(om_path.c_str(), flow_model),
                    "load flow model from om failed.");
  std::string prefix_path;
  GE_CHK_STATUS_RET(LLMUtils::GetFolderPath(om_path, prefix_path), "GetFolderPath failed");
  const auto rank_id = deploy_info_.GetRankIds()[device_index];
  om_name = LLMUtils::FormatAbsolutePath(prefix_path) + kFlowModelNamePrefix + std::to_string(cluster_id) +
      "_model_" + std::to_string(model_index) +
      "_index_" + std::to_string(device_index) +
      "_rank_" + std::to_string(rank_id) + ".om";
  return ge::SUCCESS;
}

LlmFlowModelSaverFromFlowModel::LlmFlowModelSaverFromFlowModel(const DeployInfo &deploy_info,
                                                               const std::string &om_path)
    : LlmFlowModelSaver(deploy_info, {om_path}) {
}

ge::Status LlmFlowModelSaverFromFlowModel::Prepare() {
  const auto &om_path = om_paths_.front();
  GE_CHK_STATUS_RET(LLMUtils::GetFolderPath(om_path, prefix_path_),
                    "GetFolderPath failed, om_path: %s.",
                    om_path.c_str());
  GELOGI("om_path:%s prefix_path:%s", om_path.c_str(), prefix_path_.c_str());
  ge::FlowModelPtr flow_model;
  GE_CHK_STATUS_RET(ge::FlowModelHelper::LoadFlowModelFromOmFile(om_path.c_str(), flow_model),
                    "load flow model from om failed, om_path: %s.", om_path.c_str());
  for (const auto &sub_model_iter : flow_model->GetSubmodels()) {
    const auto submodel = sub_model_iter.second;
    GE_CHECK_NOTNULL(submodel);
    GE_ASSERT_TRUE(submodel->GetSubmodels().empty(), "flow model is not flatten, sub model[%s] has [%zu] submodels",
                   submodel->GetModelName().c_str(),
                   submodel->GetSubmodels().size());
    GE_CHECK_NOTNULL(submodel->GetRootGraph());
    GELOGI("get ge submodel model success, model_name=%s, graph=%s.", submodel->GetModelName().c_str(),
           submodel->GetRootGraph()->GetName().c_str());
    // ge root model dynamic model name is empty, need set by graph name.
    if (submodel->GetModelName().empty()) {
      submodel->SetModelName(submodel->GetRootGraph()->GetName());
    }
    pne_models_.emplace_back(submodel);
  }
  return ge::SUCCESS;
}

ge::Status LlmFlowModelSaverFromFlowModel::ConstructSubFlowModel(const ge::FlowModelPtr &sub_flow_model,
                                                                 const ge::PneModelPtr &submodel) {
  GE_CHECK_NOTNULL(sub_flow_model);
  ge::Status ret = sub_flow_model->AddSubModel(submodel, submodel->GetModelType());
  GE_CHK_STATUS_RET(ret, "AddSubModel failed, model_name=%s.", submodel->GetModelName().c_str());
  if (sub_flow_model->GetModelName().empty()) {
    sub_flow_model->SetModelName(submodel->GetRootGraph()->GetName());
  }
  if (sub_flow_model->GetModelRelation() == nullptr) {
    auto sub_model_relation = ge::MakeShared<ge::ModelRelation>();
    GE_CHECK_NOTNULL(sub_model_relation);
    const auto &graph = sub_flow_model->GetRootGraph();
    GE_CHECK_NOTNULL(graph);
    GE_DUMP(graph, "sub_flow_model_" + graph->GetName());
    GE_CHK_STATUS_RET(ge::ModelRelationBuilder().BuildForSingleModel(*graph, *sub_model_relation),
                      "Failed to build model relation for graph[%s].", graph->GetName().c_str());
    sub_flow_model->SetModelRelation(sub_model_relation);
  }
  return ge::SUCCESS;
}

ge::Status LlmFlowModelSaverFromFlowModel::GetFlowModel(uint64_t cluster_id,
                                                        size_t model_index,
                                                        size_t device_index,
                                                        ge::FlowModelPtr &flow_model,
                                                        std::string &om_name) {
  const auto rank_id = static_cast<size_t>(deploy_info_.GetRankIds()[device_index]);
  GE_CHK_BOOL_RET_STATUS(rank_id < pne_models_.size(), ge::LLM_PARAM_INVALID,
                         "rank_id (%zu) of of range [0, %zu), check flow model", rank_id, pne_models_.size());
  const auto &submodel = pne_models_[rank_id];
  om_name = LLMUtils::FormatAbsolutePath(prefix_path_) + kFlowModelNamePrefix + std::to_string(cluster_id) +
      "_model_" + std::to_string(model_index) +
      "_index_" + std::to_string(device_index) +
      "_rank_" + std::to_string(rank_id) + ".om";
  flow_model = ge::MakeShared<ge::FlowModel>(submodel->GetRootGraph());
  GE_CHECK_NOTNULL(flow_model);
  GE_CHK_STATUS_RET(ConstructSubFlowModel(flow_model, submodel),
                    "Failed to construct sub flow model, index = %zu",
                    device_index);
  return ge::SUCCESS;
}

LlmFlowModelSaverFromModelBuffer::LlmFlowModelSaverFromModelBuffer(
    const DeployInfo &deploy_info,
    const std::vector<ge::ModelBufferData> &model_buffer_datas,
    const std::vector<std::string> &om_paths)
    : LlmFlowModelSaver(deploy_info, om_paths), model_buffer_datas_(model_buffer_datas) {
}

ge::Status LlmFlowModelSaverFromModelBuffer::GetFlowModel(uint64_t cluster_id,
                                                          size_t model_index,
                                                          size_t device_index,
                                                          ge::FlowModelPtr &flow_model,
                                                          std::string &om_name) {
  GE_CHK_BOOL_RET_STATUS(device_index < om_paths_.size(), ge::LLM_PARAM_INVALID,
                         "device_index (%zu) of of range [0, %zu)", device_index, om_paths_.size());
  const auto &om_path = om_paths_[device_index];
  const auto rank_id = deploy_info_.GetRankIds()[device_index];
  om_name = LLMUtils::FormatAbsolutePath(om_path) + kFlowModelNamePrefix + std::to_string(cluster_id) +
      "_model_" + std::to_string(model_index) +
      "_index_" + std::to_string(device_index) +
      "_rank_" + std::to_string(rank_id) + ".om";
  // get flow_model from model buff data.
  GE_CHK_STATUS_RET(ge::FlowModelHelper::LoadFlowModelFromBuffData(model_buffer_datas_[device_index], flow_model),
                    "load flow model from model buff data failed.");
  return ge::SUCCESS;
}
}  // namespace llm
