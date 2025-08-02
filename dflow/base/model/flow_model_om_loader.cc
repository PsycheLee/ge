/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "flow_model_om_loader.h"
#include <regex>
#include "framework/common/helper/model_helper.h"
#include "common/util/mem_utils.h"
#include "common/file_constant_utils.h"
#include "common/thread_pool.h"
#include "common/math/math_util.h"
#include "common/model/model_deploy_resource.h"
#include "common/model/model_relation.h"
#include "common/helper/model_parser_base.h"
#include "common/model/endpoint.h"
#include "graph/detail/model_serialize_imp.h"
#include "graph/build/memory/var_mem_assign_util.h"
#include "graph/model.h"
#include "graph/utils/op_type_utils.h"
#include "serialized_model.h"
#include "proto/flow_model.pb.h"
#include "debug/ge_attr_define.h"
#include "graph/utils/file_utils.h"
#include "dflow/inc/data_flow/model/graph_model.h"

namespace ge {
namespace {
constexpr size_t kFlowModelPartitionsModeDefIdx = 0UL;
constexpr size_t kFlowModelPartitionsFlowModelIdx = 1UL;
constexpr size_t kFlowModelPartitionsFlowSubModelStartIdx = 2UL;
const std::string kMultiBatchNodePostfix = "_ascend_mbatch_batch_";

void ConvertModelQueueInfo(const flow_model::proto::ModelRelationDef_ModelEndpointInfo &proto_model_endpoint_info,
                           ModelRelation::ModelEndpointInfo &model_endpoint_info) {
  model_endpoint_info.model_name = proto_model_endpoint_info.model_name();
  model_endpoint_info.input_endpoint_names.assign(proto_model_endpoint_info.input_endpoint_name().cbegin(),
                                                  proto_model_endpoint_info.input_endpoint_name().cend());
  model_endpoint_info.output_endpoint_names.assign(proto_model_endpoint_info.output_endpoint_name().cbegin(),
                                                   proto_model_endpoint_info.output_endpoint_name().cend());

  model_endpoint_info.external_input_queue_names.assign(proto_model_endpoint_info.external_input_queue_name().cbegin(),
                                                        proto_model_endpoint_info.external_input_queue_name().cend());

  model_endpoint_info.external_output_queue_names.assign(
      proto_model_endpoint_info.external_output_queue_name().cbegin(),
      proto_model_endpoint_info.external_output_queue_name().cend());

  model_endpoint_info.invoke_model_keys.assign(proto_model_endpoint_info.invoke_model_key().cbegin(),
                                               proto_model_endpoint_info.invoke_model_key().cend());
}

void ConvertModelRealtion(const flow_model::proto::ModelRelationDef &model_relation_def,
                          ModelRelation &model_relation) {
  for (const auto &proto_endpoint : model_relation_def.endpoint()) {
    Endpoint endpoint(proto_endpoint.name(), static_cast<EndpointType>(proto_endpoint.endpoint_type()));
    (void)endpoint.Deserialize(proto_endpoint);
    model_relation.endpoints.emplace_back(endpoint);
  }

  for (const auto &proto_submodel_queue_info : model_relation_def.submodel_endpoint_info()) {
    ModelRelation::ModelEndpointInfo model_endpoint_info;
    ConvertModelQueueInfo(proto_submodel_queue_info.second, model_endpoint_info);
    model_relation.submodel_endpoint_infos[proto_submodel_queue_info.first] = model_endpoint_info;
  }

  for (const auto &proto_invoked_model_queue_iter : model_relation_def.invoked_model_queue_info()) {
    const auto &proto_invoked_model_queue = proto_invoked_model_queue_iter.second;
    ModelRelation::InvokedModelQueueInfo invoked_model_queue;
    invoked_model_queue.input_queue_names.assign(proto_invoked_model_queue.input_queue_name().cbegin(),
                                                 proto_invoked_model_queue.input_queue_name().cend());
    invoked_model_queue.output_queue_names.assign(proto_invoked_model_queue.output_queue_name().cbegin(),
                                                  proto_invoked_model_queue.output_queue_name().cend());

    model_relation.invoked_model_queue_infos[proto_invoked_model_queue_iter.first] = invoked_model_queue;
  }

  const auto &proto_root_model_queue_info = model_relation_def.root_model_endpoint_info();
  ConvertModelQueueInfo(proto_root_model_queue_info, model_relation.root_model_endpoint_info);
}

Status ParseGeRootModel(const flow_model::proto::SubmodelDef &flow_submodel_def, const ge::ModelData &model,
                        PneModelPtr &pne_model) {
  ModelHelper model_helper;
  const auto ret = model_helper.LoadRootModel(model);
  GE_CHK_STATUS_RET(ret, "load ge root model failed, model_name=%s, model_type=%s.",
                    flow_submodel_def.model_name().c_str(), flow_submodel_def.model_type().c_str());
  const auto ge_root_model = model_helper.GetGeRootModel();
  pne_model = MakeShared<ge::GraphModel>(ge_root_model);
  if (flow_submodel_def.has_deploy_info()) {
    const auto &deploy_info = flow_submodel_def.deploy_info();
    GE_CHK_STATUS_RET(pne_model->SetLogicDeviceId(deploy_info.logic_device_id()),
                      "set ge root model logic device id failed, model name=%s, logic_device_id=%s",
                      flow_submodel_def.model_name().c_str(), deploy_info.logic_device_id().c_str());
  }
  if (flow_submodel_def.has_redundant_deploy_info()) {
    const auto &redundant_deploy_info = flow_submodel_def.redundant_deploy_info();
    GE_CHK_STATUS_RET(pne_model->SetRedundantLogicDeviceId(redundant_deploy_info.redundant_logic_device_id()),
                      "set ge root model redundant logic device id failed, model name=%s, " \
                      "redundant_logic_device_id=%s", flow_submodel_def.model_name().c_str(),
                      redundant_deploy_info.redundant_logic_device_id().c_str());
  }

  GELOGD("load ge root model success, model name=%s.", flow_submodel_def.model_name().c_str());
  return SUCCESS;
}

Status LoadGeRootModel(const flow_model::proto::SubmodelDef &flow_submodel_def,
                       const std::string &split_om_data_base_dir, PneModelPtr &pne_model) {
  ge::ModelData model;
  const auto &om_data_file_name = flow_submodel_def.om_data_file_path();
  if (!om_data_file_name.empty()) {
    GE_ASSERT_TRUE(!split_om_data_base_dir.empty(), "Split om data base can not be empty while data file path exist.");
    const auto submodel_file_path = split_om_data_base_dir + om_data_file_name;
    GELOGI("Load submodel data by file %s.", submodel_file_path.c_str());
    GE_CHK_STATUS_RET(ModelParserBase::LoadFromFile(submodel_file_path.c_str(), 0, model),
        "Load model from file[%s] failed.", submodel_file_path.c_str());
    GE_MAKE_GUARD(model_guard, [&model]() {
      if (model.model_data != nullptr) {
        delete[] static_cast<char_t *>(model.model_data);
        model.model_data = nullptr;
      }
    });
    GE_CHK_STATUS_RET(ParseGeRootModel(flow_submodel_def, model, pne_model), "Failed to parse ge root model");
    pne_model->SetSavedModelPath(submodel_file_path);
    return SUCCESS;
  } else {
    const auto &om_data = flow_submodel_def.om_data();
    model.model_len = om_data.size();
    model.model_data = const_cast<char_t *>(om_data.c_str());
    return ParseGeRootModel(flow_submodel_def, model, pne_model);
  }
  return SUCCESS;
}

std::string GetUdfModelNameByFileName(const std::string &om_file) {
  if (om_file.empty()) {
    return "";
  }
  std::string dir_path;
  std::string file_name;
  SplitFilePath(om_file, dir_path, file_name);
  const auto pos = file_name.find_first_of(".");
  if (pos == std::string::npos) {
    return "";
  }
  return file_name.substr(0, pos);
}

Status LoadSerializedModel(flow_model::proto::SubmodelDef &flow_submodel_def, const std::string &split_om_data_base_dir,
                           PneModelPtr &pne_model) {
  ModelSerializeImp serialize_imp;
  ComputeGraphPtr graph;
  if (!serialize_imp.UnserializeGraph(graph, *(flow_submodel_def.mutable_graph()))) {
    GELOGE(FAILED, "UnserializeGraph failed, model_name=%s, model_type=%s.", flow_submodel_def.model_name().c_str(),
           flow_submodel_def.model_type().c_str());
    return FAILED;
  }
  const auto serialized_model = MakeShared<SerializedModel>(graph);
  GE_CHECK_NOTNULL(serialized_model, ", make SerializedModel failed");

  ge::ModelData model;
  ModelBufferData model_buff;
  if (flow_submodel_def.is_builtin_udf()) {
    // builtin udf
    const auto &om_data = flow_submodel_def.om_data();
    serialized_model->SetIsBuiltinModel(true);
    std::shared_ptr<uint8_t> data_buf(new (std::nothrow) uint8_t[om_data.size()], std::default_delete<uint8_t[]>());
    GE_CHECK_NOTNULL(data_buf, ", make data buf failed, size=%zu", om_data.size());
    if (memcpy_s(data_buf.get(), om_data.size(), om_data.c_str(), om_data.size()) != EOK) {
      GELOGE(FAILED, "copy data failed, size=%zu.", om_data.size());
      return FAILED;
    }
    model_buff.data = data_buf;
    model_buff.length = om_data.size();
    GE_CHK_STATUS_RET(serialized_model->UnSerializeModel(model_buff), "UnSerializeModel failed, size=%zu",
                      om_data.size());
    GELOGI("Load builtin model success.");
  }
  else {
    const auto &om_data_file_name = flow_submodel_def.om_data_file_path();
    GE_ASSERT_TRUE(!om_data_file_name.empty(), "Missing om_data_file_path or is_builtin_udf in cache. "
        "Please generate new cache base on current version.");
    auto submodel_file_path = split_om_data_base_dir + om_data_file_name;
    GE_ASSERT_TRUE(FlowModelOmLoader::CheckFilePathValid(split_om_data_base_dir, submodel_file_path),
        "Submodel file path[%s] is not in base dir[%s]", submodel_file_path.c_str(), split_om_data_base_dir.c_str());
    // user define function :deployder will find saved path and set to request directly
    serialized_model->SetSavedModelPath(submodel_file_path);
    std::string normalize_model_name = GetUdfModelNameByFileName(submodel_file_path);
    GE_ASSERT_TRUE(!normalize_model_name.empty(), "Get normalized name faield by path[%s]",
                   submodel_file_path.c_str());
    serialized_model->SetNormalizedModelName(normalize_model_name);
    GELOGI("set udf model cache file path: %s, normalize name: %s.",
           submodel_file_path.c_str(), normalize_model_name.c_str());
  }

  if (flow_submodel_def.has_deploy_resource()) {
    const auto &deploy_resource_proto = flow_submodel_def.deploy_resource();
    const auto deploy_resource = MakeShared<ModelDeployResource>();
    GE_CHECK_NOTNULL(deploy_resource);
    deploy_resource->resource_type = deploy_resource_proto.resource_type();
    deploy_resource->is_heavy_load = deploy_resource_proto.is_heavy_load();
    // deploy resource other field is not support now.
    serialized_model->SetDeployResource(deploy_resource);
  }
  if (flow_submodel_def.has_deploy_info()) {
    const auto &deploy_info = flow_submodel_def.deploy_info();
    (void)serialized_model->SetLogicDeviceId(deploy_info.logic_device_id());
  }
  if (flow_submodel_def.has_redundant_deploy_info()) {
    const auto &redundant_deploy_info = flow_submodel_def.redundant_deploy_info();
    (void)serialized_model->SetRedundantLogicDeviceId(redundant_deploy_info.redundant_logic_device_id());
  }
  pne_model = serialized_model;
  GELOGD("load serialized model success, model name=%s.", flow_submodel_def.model_name().c_str());
  return SUCCESS;
}

void LoadHcomClusterDescs(const flow_model::proto::FlowModelDef &flow_model_def, FlowModel &flow_model) {
  std::map<std::string, HcomClusterDesc> hcom_cluster_descs;
  for (const auto &hcom_cluster_def : flow_model_def.hcom_cluster_defs()) {
    HcomClusterDesc hcom_cluster_desc;
    hcom_cluster_desc.name = hcom_cluster_def.name();
    hcom_cluster_desc.rank_table = hcom_cluster_def.rank_table();
    for (const auto &grp_name_and_rids : hcom_cluster_def.group_name_to_rank_ids()) {
      const auto &group_name = grp_name_and_rids.first;
      const auto &rank_ids = grp_name_and_rids.second.rank_id();
      hcom_cluster_desc.group_name_to_rank_ids[group_name] = std::vector<uint32_t>(rank_ids.cbegin(), rank_ids.cend());
    }
    for (const auto &device_and_rank_ids : hcom_cluster_def.device_to_rank_ids()) {
      const auto &logical_device_id = device_and_rank_ids.first;
      const auto &rank_ids = device_and_rank_ids.second.rank_id();
      hcom_cluster_desc.device_to_rank_ids[logical_device_id] =
          std::vector<uint32_t>(rank_ids.cbegin(), rank_ids.cend());
    }
    (void) hcom_cluster_descs.emplace(hcom_cluster_def.name(), std::move(hcom_cluster_desc));
    GELOGD("Load HcomClusterDesc, name = %s", hcom_cluster_def.name().c_str());
  }
  flow_model.SetHcomClusterDescs(hcom_cluster_descs);
}

void LoadModelClusterRank(const flow_model::proto::FlowModelDef &flow_model_def, FlowModel &flow_model) {
  std::map<std::string, std::pair<std::string, uint32_t>> model_name_to_cluster_and_rank_id;
  for (const auto &model_cluster_rank_id : flow_model_def.model_cluster_rank_ids()) {
    const auto &submodel_name = model_cluster_rank_id.model_name();
    const auto &cluster_name = model_cluster_rank_id.cluster_name();
    const auto rank_id = model_cluster_rank_id.rank_id();
    model_name_to_cluster_and_rank_id[submodel_name] = std::make_pair(cluster_name, rank_id);
    GELOGD("Load model_cluster_rank, model_name = %s, hcom_cluster_name = %s,rank_id = %u",
           model_cluster_rank_id.model_name().c_str(),
           model_cluster_rank_id.cluster_name().c_str(),
           model_cluster_rank_id.rank_id());
  }
  flow_model.SetModelNameToClusterAndRankId(model_name_to_cluster_and_rank_id);
}

NodePtr TryGetVarNodeByOffset(const std::map<int64_t, NodePtr> &var_offsets, const int64_t offset) {
  const auto find_ret = var_offsets.find(offset);
  return (find_ret == var_offsets.cend() ? nullptr : find_ret->second);
}

void UpdateFftsPlusTaskAddr(domi::TaskDef &task_def, const std::map<int64_t, int64_t> &logical_addr_mapping) {
  auto *const mutable_ffts_plus_task = task_def.mutable_ffts_plus_task();
  for (int32_t i = 0; i < mutable_ffts_plus_task->ffts_plus_ctx_size(); ++i) {
    auto *const mutable_ctx_def = mutable_ffts_plus_task->mutable_ffts_plus_ctx(i);
    auto *const mutable_mix_aic_aiv_ctx = mutable_ctx_def->mutable_mix_aic_aiv_ctx();
    for (int32_t k = 0; k < mutable_mix_aic_aiv_ctx->task_addr_size(); ++k) {
      const auto orig_task_addr = mutable_mix_aic_aiv_ctx->task_addr(k);
      const auto &it = logical_addr_mapping.find(static_cast<int64_t>(orig_task_addr));
      if (it != logical_addr_mapping.cend()) {
        mutable_mix_aic_aiv_ctx->set_task_addr(k, static_cast<uint64_t>(it->second));
        GELOGD("update task_addr[%d], [%ld] to [%ld]", k, orig_task_addr, it->second);
      } else {
        GELOGW("update task_addr[%d] [%ld] NOT match", k, orig_task_addr);
      }
    }
  }
}
}  // namespace

Status FlowModelOmLoader::LoadToFlowModelDesc(const ge::ModelData &model_data, const FlowModelPtr &flow_model) {
  OmFileLoadHelper om_file_load_helper;
  GE_CHK_STATUS_RET(om_file_load_helper.Init(model_data), "Om file load helper init failed.");
  const auto &model_partitions = om_file_load_helper.GetModelPartitions(0);
  GE_CHK_STATUS_RET(CheckModelPartitions(model_partitions), "Check model partitions failed.");
  std::vector<string> submodel_names;
  GE_CHK_STATUS_RET(LoadFlowModelPartition(model_partitions[kFlowModelPartitionsFlowModelIdx],
                                           flow_model, submodel_names),
                    "Load flow model partition failed.");
  return SUCCESS;
}

bool FlowModelOmLoader::CheckFilePathValid(const std::string &base_dir, const std::string &check_dir) {
  const auto real_check_dir = RealPath(check_dir.c_str());
  return real_check_dir.find(base_dir) == 0UL;
}

Status FlowModelOmLoader::LoadToFlowModel(const ge::ModelData &model_data, FlowModelPtr &flow_model,
                                          const std::string &split_om_data_path) {
  OmFileLoadHelper om_file_load_helper;
  auto ret = om_file_load_helper.Init(model_data);
  GE_CHK_STATUS_RET(ret, "om file load helper init failed.");
  const auto &model_partitions = om_file_load_helper.GetModelPartitions(0);
  ret = CheckModelPartitions(model_partitions);
  GE_CHK_STATUS_RET(ret, "check model partitions failed.");
  // load Root Graph
  const auto root_graph = LoadRootGraph(model_partitions[kFlowModelPartitionsModeDefIdx]);
  GE_CHECK_NOTNULL(root_graph, ", load root graph is null");
  const auto tmp_flow_model = MakeShared<FlowModel>(root_graph);
  GE_CHECK_NOTNULL(tmp_flow_model, ", load root graph is null");
  std::vector<string> submodel_names;
  ret = LoadFlowModelPartition(model_partitions[kFlowModelPartitionsFlowModelIdx], tmp_flow_model, submodel_names);
  GE_CHK_STATUS_RET(ret, "load flow model partition failed.");
  std::map<std::string, PneModelPtr> flow_submodels;
  ret = LoadFlowSubmodelPartition(model_partitions, split_om_data_path, flow_submodels);
  GE_CHK_STATUS_RET(ret, "load flow submodel partition failed.");
  for (const auto &submodel_name : submodel_names) {
    const auto find_ret = flow_submodels.find(submodel_name);
    if (find_ret == flow_submodels.cend()) {
      GELOGE(FAILED, "flow model with submodel name=%s, but not found in submodel partition", submodel_name.c_str());
      return FAILED;
    }
    const auto &submodel = find_ret->second;
    ret = tmp_flow_model->AddSubModel(submodel, submodel->GetModelType());
    GE_CHK_STATUS_RET(ret, "add sub model failed, model_name=%s, model_type=%s.", submodel->GetModelName().c_str(),
                      submodel->GetModelType().c_str());
  }
  flow_model = tmp_flow_model;
  GELOGI("load to flow model success, model name=%s.", flow_model->GetModelName().c_str());
  return SUCCESS;
}

Status FlowModelOmLoader::CheckModelPartitions(const std::vector<ModelPartition> &model_partitions) {
  if (model_partitions.size() < kFlowModelPartitionsFlowSubModelStartIdx) {
    GELOGE(FAILED, "flow model partitions must has 2 partitions[MODEL_DEF, FLOW_MODEL], but size=%zu.",
           model_partitions.size());
    return FAILED;
  }
  // the 0th is model def
  const auto &model_def_partition = model_partitions[kFlowModelPartitionsModeDefIdx];
  if (model_def_partition.type != MODEL_DEF) {
    GELOGE(FAILED, "flow model [0]th partition type must be MODEL_DEF[%d], but %d.", MODEL_DEF,
           model_def_partition.type);
    return FAILED;
  }

  // the 1th partion is flow model.
  const auto &flow_model_partition = model_partitions[kFlowModelPartitionsFlowModelIdx];
  if (flow_model_partition.type != FLOW_MODEL) {
    GELOGE(FAILED, "flow model [1]th partition type must be FLOW_MODEL[%d], but %d.", FLOW_MODEL,
           flow_model_partition.type);
    return FAILED;
  }
  for (size_t idx = kFlowModelPartitionsFlowSubModelStartIdx; idx < model_partitions.size(); ++idx) {
    const auto &flow_submodel_partition = model_partitions[idx];
    if (flow_submodel_partition.type != FLOW_SUBMODEL) {
      GELOGE(FAILED, "flow model [%zu]th partition type must be FLOW_SUBMODEL[%d], but %d.", idx, FLOW_SUBMODEL,
             flow_submodel_partition.type);
      return FAILED;
    }
  }
  return SUCCESS;
}

ComputeGraphPtr FlowModelOmLoader::LoadRootGraph(const ModelPartition &model_def_partition) {
  Model model;
  const auto status = Model::Load(model_def_partition.data, model_def_partition.size, model);
  if (status != GRAPH_SUCCESS) {
    GELOGE(status, "load model def failed, size=%lu.", model_def_partition.size);
    return nullptr;
  }
  return model.GetGraph();
}

Status FlowModelOmLoader::LoadFlowModelPartition(const ModelPartition &flow_model_partition,
                                                 const FlowModelPtr &flow_model, std::vector<string> &submodel_names) {
  flow_model::proto::FlowModelDef flow_model_def;
  if (!flow_model_def.ParseFromArray(flow_model_partition.data, static_cast<int32_t>(flow_model_partition.size))) {
    GELOGE(FAILED, "parse flow model partition def failed.");
    return FAILED;
  }
  flow_model->SetModelName(flow_model_def.model_name());
  submodel_names.assign(flow_model_def.submodel_name().cbegin(), flow_model_def.submodel_name().cend());

  if (flow_model_def.has_relation()) {
    const auto model_relation = MakeShared<ModelRelation>();
    GE_CHECK_NOTNULL(model_relation, ", make shared for model relation failed, model_name %s",
                     flow_model_def.model_name().c_str());
    ConvertModelRealtion(flow_model_def.relation(), *model_relation);
    flow_model->SetModelRelation(model_relation);
  }

  const auto &proto_models_esched_priority = flow_model_def.models_esched_priority();
  if (!proto_models_esched_priority.empty()) {
    std::map<std::string, std::map<std::string, int32_t>> models_esched_priority;
    for (const auto &proto_models_esched_priority_pair : proto_models_esched_priority) {
      const auto &proto_esched_priority = proto_models_esched_priority_pair.second.esched_priority();
      std::map<std::string, int32_t> esched_priority(proto_esched_priority.cbegin(), proto_esched_priority.cend());
      models_esched_priority[proto_models_esched_priority_pair.first] = std::move(esched_priority);
    }
    flow_model->SetModelsEschedPriority(models_esched_priority);
  }
  LoadHcomClusterDescs(flow_model_def, *flow_model);
  LoadModelClusterRank(flow_model_def, *flow_model);
  const auto compile_resource = MakeShared<ModelCompileResource>();
  GE_CHECK_NOTNULL(compile_resource);
  const auto &proto_compile_resource = flow_model_def.compile_resource();
  compile_resource->host_resource_type = proto_compile_resource.host_resource_type();
  for (const auto &dev_to_type : proto_compile_resource.logic_device_id_to_resource_type()) {
    compile_resource->logic_dev_id_to_res_type[dev_to_type.first] = dev_to_type.second;
  }

  const auto &proto_dev_to_res_list = proto_compile_resource.dev_to_resource_list();
  if (!proto_dev_to_res_list.empty()) {
    for (const auto &dev_to_res_list : proto_dev_to_res_list) {
      const auto &running_res_list = dev_to_res_list.second.running_resource();
      if (running_res_list.empty()) {
        continue;
      }
      auto &compile_res_list = compile_resource->dev_to_resource_list[dev_to_res_list.first];
      for (const auto &running_res : running_res_list) {
        compile_res_list.emplace_back(std::make_pair(running_res.type(), running_res.value()));
      }
    }
  }

  if (compile_resource->IsEmpty()) {
    // old version
    GELOGI("All compile resource in om model are empty.");
  } else {
    flow_model->SetCompileResource(compile_resource);
    GELOGI("Set valid compile resource info success. Host resource type %s, device number :%zu",
           compile_resource->host_resource_type.c_str(), compile_resource->logic_dev_id_to_res_type.size());
  }
  return SUCCESS;
}

Status FlowModelOmLoader::LoadFlowSubmodelPartition(const std::vector<ModelPartition> &model_partitions,
                                                    const std::string &split_om_data_base_dir,
                                                    std::map<std::string, PneModelPtr> &flow_submodels) {
  std::vector<PneModelPtr> submodels(model_partitions.size());
  std::vector<std::future<Status>> task_futures;
  constexpr uint32_t default_thread_num = 16;
  uint32_t thread_num = model_partitions.size() > default_thread_num ? default_thread_num : model_partitions.size();
  ThreadPool thread_pool("ge_dpl_omld", thread_num, false);
  for (size_t idx = kFlowModelPartitionsFlowSubModelStartIdx; idx < model_partitions.size(); ++idx) {
    const auto &flow_submodel_partition = model_partitions[idx];
    auto &submodel = submodels[idx];
    auto task = [&split_om_data_base_dir, &flow_submodel_partition, &submodel]() -> Status {
      flow_model::proto::SubmodelDef flow_submodel_def;
      if (!flow_submodel_def.ParseFromArray(flow_submodel_partition.data,
                                            static_cast<int32_t>(flow_submodel_partition.size))) {
        GELOGE(FAILED, "parse flow submodel partition def failed, size=%lu, type=%d.", flow_submodel_partition.size,
               flow_submodel_partition.type);
        return FAILED;
      }
      if (flow_submodel_def.model_type() == PNE_ID_UDF) {
        GE_CHK_STATUS_RET(LoadSerializedModel(flow_submodel_def, split_om_data_base_dir, submodel),
                          "LoadSerializedModel failed, model_name=%s, model_type=%s",
                          flow_submodel_def.model_name().c_str(), flow_submodel_def.model_type().c_str());
      } else {
        GE_CHK_STATUS_RET(LoadGeRootModel(flow_submodel_def, split_om_data_base_dir, submodel),
                          "LoadGeRootModel failed, model_name=%s, model_type=%s",
                          flow_submodel_def.model_name().c_str(), flow_submodel_def.model_type().c_str());
      }
      GE_CHECK_NOTNULL(submodel, ", load flow submodel failed, model_name=%s, model_type=%s.",
                       flow_submodel_def.model_name().c_str(), flow_submodel_def.model_type().c_str());

      submodel->SetModelName(flow_submodel_def.model_name());
      submodel->SetModelType(flow_submodel_def.model_type());
      GELOGI("load flow submodel success, submodel name=%s.", flow_submodel_def.model_name().c_str());
      return SUCCESS;
    };
    auto f = thread_pool.commit(task);
    GE_CHK_BOOL_RET_STATUS(f.valid(), FAILED, "Failed to load flow submodel, idx=%zu.", idx);
    task_futures.emplace_back(std::move(f));
  }
  Status result = SUCCESS;
  for (size_t idx = 0; idx < task_futures.size(); ++idx) {
    const auto ret = task_futures[idx].get();
    if (ret != SUCCESS) {
      GELOGE(ret, "Failed to get submodel future result, idx=%zu", idx);
      result = ret;
      continue;
    }
    auto &submodel = submodels[idx + kFlowModelPartitionsFlowSubModelStartIdx];
    flow_submodels[submodel->GetModelName()] = submodel;
  }
  return result;
}

Status FlowModelOmLoader::RecordOffsetsRefreshInfo(const ComputeGraphPtr &graph,
                                                   const std::map<int64_t, NodePtr> &unrefreshed_offsets,
                                                   NodeRefreshInfo &inputs_need_refresh,
                                                   NodeRefreshInfo &outputs_need_refresh) {
  for (const auto &node : graph->GetAllNodes()) {
    const auto &op_desc = node->GetOpDesc();
    GE_CHECK_NOTNULL(op_desc);
    const auto &input_offsets = op_desc->GetInputOffset();
    const auto &input_descs = op_desc->GetAllInputsDescPtr();  // not null, optional input excluded
    GE_CHK_BOOL_RET_STATUS(input_offsets.size() <= input_descs.size(), PARAM_INVALID,
                           "number of input offsets(%zu) mismatches that of input tensor descs'(%zu)",
                           input_offsets.size(), input_descs.size());
    for (size_t i = 0U; i < input_offsets.size(); ++i) {
      auto offset = input_offsets[i];
      int64_t inner_offset = 0;
      (void) ge::AttrUtils::GetInt(input_descs.at(i), ATTR_NAME_INNER_OFFSET, inner_offset);
      GELOGD("Node[%s] input[%zu], offset = %ld, inner_offset = %ld, raw_offset = %ld",
             op_desc->GetName().c_str(), i, inner_offset, offset, offset - inner_offset);
      GE_ASSERT_SUCCESS(CheckInt64SubOverflow(offset, inner_offset));
      offset -= inner_offset;
      const auto &var_node = TryGetVarNodeByOffset(unrefreshed_offsets, offset);
      if ((var_node == nullptr) || (var_node == node)) {
        continue;
      }
      inputs_need_refresh[var_node][node].emplace_back(i, inner_offset);
      GELOGI("Find node:%s input offset:%zu use var:%s offset:%ld", node->GetName().c_str(), i,
             var_node->GetName().c_str(), offset);
    }
    const auto &output_offsets = op_desc->GetOutputOffset();
    GE_CHECK_LE(output_offsets.size(), std::numeric_limits<uint32_t>::max());
    for (size_t i = 0U; i < output_offsets.size(); ++i) {
      auto offset = output_offsets[i];
      int64_t inner_offset = 0;
      (void) ge::AttrUtils::GetInt(op_desc->GetOutputDesc(static_cast<uint32_t>(i)),
                                   ATTR_NAME_INNER_OFFSET, inner_offset);
      GELOGD("Node[%s] output[%zu], offset = %ld, inner_offset = %ld, raw_offset = %ld",
             op_desc->GetName().c_str(), i, offset, inner_offset, offset - inner_offset);
      GE_ASSERT_SUCCESS(CheckInt64SubOverflow(offset, inner_offset));
      offset -= inner_offset;
      const auto &var_node = TryGetVarNodeByOffset(unrefreshed_offsets, offset);
      if ((var_node == nullptr) || (var_node == node)) {
        continue;
      }
      outputs_need_refresh[var_node][node].emplace_back(i, inner_offset);
      GELOGI("Find node:%s output offset:%zu use var:%s offset:%ld", node->GetName().c_str(), i,
             var_node->GetName().c_str(), offset);
    }
  }
  GELOGI("Success to record offsets refresh info of graph:%s", graph->GetName().c_str());
  return SUCCESS;
}

Status FlowModelOmLoader::RefreshNodeOffset(const NodeRefreshInfo &inputs_need_refresh,
                                            const NodeRefreshInfo &outputs_need_refresh,
                                            std::map<int64_t, int64_t> &logical_addr_mapping) {
  for (const auto &item : inputs_need_refresh) {
    const auto &var_node = item.first;
    const auto &var_output_offsets = var_node->GetOpDesc()->GetOutputOffset();
    GE_CHK_BOOL_RET_STATUS(!var_output_offsets.empty(), FAILED, "Failed to get output offset of node:%s",
                           var_node->GetName().c_str());
    const int64_t var_offset = var_node->GetOpDesc()->GetOutputOffset()[0U];
    for (const auto &node_to_refresh_inputs : item.second) {
      const auto &refresh_node = node_to_refresh_inputs.first;
      std::vector<int64_t> input_offsets = refresh_node->GetOpDesc()->GetInputOffset();
      for (const auto &index_and_inner_offset : node_to_refresh_inputs.second) {
        const size_t index = index_and_inner_offset.first;
        const int64_t inner_offset = index_and_inner_offset.second;
        GE_CHK_BOOL_RET_STATUS((index < input_offsets.size()), FAILED,
                               "Node:%s input index:%zu is out of range, output size:%zu",
                               refresh_node->GetName().c_str(), index, input_offsets.size());
        const auto orig_input_offset = input_offsets[index];
        GE_ASSERT_SUCCESS(CheckInt64AddOverflow(var_offset, inner_offset));
        const int64_t new_input_offset = var_offset + inner_offset;
        if (new_input_offset != orig_input_offset) {
          input_offsets[index] = new_input_offset;
          GELOGI("Node:%s input:[%zu] offset use var offset:%ld",
                refresh_node->GetName().c_str(),
                index,
                new_input_offset);
          logical_addr_mapping[orig_input_offset] = new_input_offset;
          GELOGD("mapping [%ld] to [%ld]", orig_input_offset, new_input_offset);
        }
      }
      refresh_node->GetOpDesc()->SetInputOffset(input_offsets);
    }
  }
  for (const auto &item : outputs_need_refresh) {
    const auto &var_node = item.first;
    const auto &var_output_offsets = var_node->GetOpDesc()->GetOutputOffset();
    GE_CHK_BOOL_RET_STATUS(!var_output_offsets.empty(), FAILED, "Failed to get output offset of node:%s",
                           var_node->GetName().c_str());
    const int64_t var_offset = var_node->GetOpDesc()->GetOutputOffset()[0U];
    for (const auto &node_to_refresh_outputs : item.second) {
      const auto &refresh_node = node_to_refresh_outputs.first;
      std::vector<int64_t> output_offsets = refresh_node->GetOpDesc()->GetOutputOffset();
      for (const auto &index_and_inner_offset : node_to_refresh_outputs.second) {
        const size_t index = index_and_inner_offset.first;
        const int64_t inner_offset = index_and_inner_offset.second;
        GE_CHK_BOOL_RET_STATUS((index < output_offsets.size()), FAILED,
                               "Node:%s output index:%zu is out of range, output size:%zu",
                               refresh_node->GetName().c_str(), index, output_offsets.size());
        const auto orig_output_offset = output_offsets[index];
        GE_ASSERT_SUCCESS(CheckInt64AddOverflow(var_offset, inner_offset));
        const int64_t new_output_offset = var_offset + inner_offset;
        if (new_output_offset != orig_output_offset) {
          output_offsets[index] = new_output_offset;
          GELOGI("Node:%s output:[%zu] offset use var offset:%ld",
                refresh_node->GetName().c_str(),
                index,
                new_output_offset);
          logical_addr_mapping[orig_output_offset] = new_output_offset;
          GELOGD("mapping [%ld] to [%ld]", output_offsets[index], new_output_offset);
        }
      }
      refresh_node->GetOpDesc()->SetOutputOffset(output_offsets);
    }
  }
  return SUCCESS;
}

Status FlowModelOmLoader::AssignConstantVarMem(const FlowModelPtr &flow_model, const std::string &model_path,
                                               const uint64_t session_id, const uint32_t graph_id,
                                               const bool is_cache) {
  std::set<PneModelPtr> refreshed_models;
  return AssignConstantVarMem(flow_model, model_path, session_id, graph_id, refreshed_models, is_cache);
}

Status FlowModelOmLoader::AssignConstantVarMem(const FlowModelPtr &flow_model, const std::string &model_path,
                                               const uint64_t session_id, const uint32_t graph_id,
                                               std::set<PneModelPtr> &refreshed_models,
                                               const bool is_cache) {
  std::set<ComputeGraph *> refreshed_graphs;
  for (const auto &submodel_iter : flow_model->GetSubmodels()) {
    const auto &model_name = submodel_iter.first;
    const auto &submodel = submodel_iter.second;
    GE_CHECK_NOTNULL(submodel, ", submodel is null, submodel_name=%s", model_name.c_str());
    // udf model has no file constant now
    if (submodel->GetModelType() == PNE_ID_UDF) {
      continue;
    }
    const auto &submodel_graph = submodel->GetRootGraph();
    GE_CHECK_NOTNULL(submodel_graph, ", submodel root graph is null, submodel_name=%s", model_name.c_str());

    GE_CHK_STATUS_RET(FileConstantUtils::SetExternalPath(submodel_graph, model_path), "Failed to set external path:%s.",
                      model_path.c_str());
    submodel_graph->SetSessionID(session_id);
    submodel_graph->SetGraphID(graph_id);
    std::map<int64_t, int64_t> logical_addr_mapping;
    GE_CHK_STATUS_RET(
        RefreshAndGetAddrMapping(submodel_graph, session_id, is_cache, logical_addr_mapping, refreshed_graphs),
        "Refresh and get addr mapping in submodel graph failed. graph name %s", submodel_graph->GetName().c_str());
    GE_CHK_STATUS_RET(UpdateModelTaskAddr(submodel, session_id, logical_addr_mapping, refreshed_graphs));
    if (!logical_addr_mapping.empty()) {
      refreshed_models.emplace(submodel);
    }
  }
  return SUCCESS;
}

Status FlowModelOmLoader::UpdateModelTaskAddr(const PneModelPtr &pne_model, const uint64_t session_id,
                                              const std::map<int64_t, int64_t> &logical_addr_mapping,
                                              std::set<ComputeGraph *> &refreshed_graphs) {
  auto *graph_model = dynamic_cast<GraphModel *>(pne_model.get());
  GE_ASSERT_NOTNULL(graph_model, "submodel [%s] is not a GraphModel, graph name = %s",
                    pne_model->GetModelName().c_str(), pne_model->GetRootGraph()->GetName().c_str());
  auto ge_root_model = graph_model->GetGeRootModel();
  GE_ASSERT_NOTNULL(ge_root_model, "submodel [%s] ge root model is null, graph name = %s",
                    pne_model->GetModelName().c_str(), pne_model->GetRootGraph()->GetName().c_str());
  for (auto &name_and_model : ge_root_model->GetSubgraphInstanceNameToModel()) {
    const auto &ge_model = name_and_model.second;
    GE_ASSERT_NOTNULL(ge_model);
    auto model_task_def = ge_model->GetModelTaskDefPtr();
    if (model_task_def != nullptr) {
      for (int32_t task_idx = 0; task_idx < model_task_def->task_size(); ++task_idx) {
        auto *task_def = model_task_def->mutable_task(task_idx);
        if (task_def->type() == RT_MODEL_TASK_FFTS_PLUS_TASK) {
          UpdateFftsPlusTaskAddr(*task_def, logical_addr_mapping);
        }
      }
    }
    // for dynamic shape, graphs in ge model are used to generate lowering kernel in rt2 procedure
    const auto model_graph = ge_model->GetGraph();
    GE_ASSERT_NOTNULL(model_graph);
    std::map<int64_t, int64_t> useless_mapping;
    GE_CHK_STATUS_RET(RefreshAndGetAddrMapping(model_graph, session_id, true, useless_mapping, refreshed_graphs),
        "Refresh and get addr mapping in ge model graph failed. graph name %s", model_graph->GetName().c_str());
  }
  return SUCCESS;
}

Status FlowModelOmLoader::RefreshAndGetAddrMapping(const ComputeGraphPtr &graph, const uint64_t session_id,
                                                   const bool is_cache,
                                                   std::map<int64_t, int64_t> &logical_addr_mapping,
                                                   std::set<ComputeGraph *> &refreshed_graphs) {
  if (refreshed_graphs.find(graph.get()) != refreshed_graphs.cend()) {
    GELOGI("graph[%s] has been refreshed, no need refresh again", graph->GetName().c_str());
    return SUCCESS;
  }
  std::map<int64_t, NodePtr> unrefreshed_offsets;
  for (const auto &node : graph->GetAllNodes()) {
    const auto &node_type = node->GetType();
    // not support variable in om in current version
    GE_CHK_BOOL_RET_STATUS((is_cache || !OpTypeUtils::IsVariableNode(node_type)), FAILED,
                           "Variable in om is not supported in current version. Node %s is variable.",
                           node->GetName().c_str());
    if ((node_type == VARIABLE) || (node_type == CONSTANTOP) || (node_type == FILECONSTANT)) {
      const auto &op_desc = node->GetOpDesc();
      GE_CHECK_NOTNULL(op_desc);
      const auto &output_offsets = op_desc->GetOutputOffset();
      GE_CHK_BOOL_RET_STATUS(!output_offsets.empty(), FAILED, "Node:%s output offsets is empty",
                             node->GetName().c_str());
      (void) unrefreshed_offsets.emplace(output_offsets[0U], node);
      if (node_type == VARIABLE) {
        const auto &name = node->GetName();
        const auto pos = name.find(kMultiBatchNodePostfix);
        if (pos != std::string::npos) {
          VarManager::Instance(session_id)->SetBatchVariablesKeyName(name, name.substr(0, pos));
        }
      }
    }
  }
  NodeRefreshInfo inputs_need_refresh;
  NodeRefreshInfo outputs_need_refresh;
  GE_CHK_STATUS_RET(RecordOffsetsRefreshInfo(graph, unrefreshed_offsets, inputs_need_refresh, outputs_need_refresh),
                    "Failed to record nodes need refresh offsets in graph:%s", graph->GetName().c_str());
  GE_CHK_STATUS_RET(VarMemAssignUtil::AssignConstantOpMemory(graph),
                    "assign constant op memory failed, graph_name=%s.", graph->GetName().c_str());
  GE_CHK_STATUS_RET(RefreshNodeOffset(inputs_need_refresh, outputs_need_refresh, logical_addr_mapping),
                    "Failed to refresh node offset in graph:%s", graph->GetName().c_str());
  (void)refreshed_graphs.emplace(graph.get());
  return SUCCESS;
}
}  // namespace ge