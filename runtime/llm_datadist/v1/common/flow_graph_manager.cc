/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "flow_graph_manager.h"
#include <numeric>
#include <regex>
#include "mmpa/mmpa_api.h"
#include "common/thread_pool.h"
#include "framework/common/util.h"
#include "framework/common/types.h"
#include "dflow/inc/data_flow/model/flow_model_helper.h"
#include "graph/debug/ge_attr_define.h"
#include "graph/utils/graph_utils.h"
#include "graph/utils/graph_utils_ex.h"
#include "graph/utils/node_utils.h"
#include "graph/utils/tensor_utils.h"
#include "common/llm_utils.h"
#include "llm_datadist/llm_engine_types.h"
#include "external/utils/extern_math_util.h"
#include "common/llm_ge_api.h"
#include "common/llm_flow_model_saver.h"
#include "common/ge_common/string_util.h"
namespace llm {
namespace {
constexpr const char kLlmFlowGraphDumpName[] = "LlmGraphBuild_";
constexpr const char kHcomClusterNamePrefix[] = "hcom_cluster";
constexpr const char kFlowModelNamePrefix[] = "flow_model_cluster_";
constexpr const char kPostProcessModelNamePrefix[] = "postprocess_flow_model_cluster_";
constexpr const char kFlowGraphNamePrefix[] = "LlmGraph_";
constexpr const char kDataFlowDeployFileSuffix[] = "_dataflow_deploy_info.json";
constexpr const char kPrefixPath[] = "/tmp/";
constexpr const char kLogicDeviceId[] = "logic_device_id";
constexpr const char kLogicDevList[] = "logic_device_list";
constexpr const char kBatchDeployInfo[] = "batch_deploy_info";
constexpr const char kFlowNodeList[] = "flow_node_list";
constexpr const char kListenIpInfo[] = "listen_ip_info";
constexpr const char kIp[] = "ip";
constexpr const char kPort[] = "port";
constexpr const char kCompileConfigFuncList[] = "func_list";
constexpr const char kCompileConfigInputNum[] = "input_num";
constexpr const char kCompileConfigOutputNum[] = "output_num";
constexpr const char kCompileConfigBuiltInFlowFunc[] = "built_in_flow_func";
constexpr const char kCompileConfigFuncName[] = "func_name";
constexpr const char kCompileConfigInputsIndex[] = "inputs_index";
constexpr const char kCompileConfigOutputsIndex[] = "outputs_index";
constexpr const char kFlowNodeNameSuffix[] = "_pp";
constexpr const char kInvokeModelFusionInputs[] = "invoke_model_fusion_inputs";
constexpr ge::float32_t kDefaultFloatValue = 0.0f;
constexpr const char kEnableFlag[] = "1";
constexpr uint32_t kDefaultGraphId = 0U;
constexpr uint32_t kDefaultMaxPromptLen = 4 * 1024;
constexpr uint32_t kRuntimeTensorDescSize = 1024U;
// cfg0=2M  cfg1=32M
const std::vector<BufCfg> kDefaultNormalBufCfgs = {{2 * 1024 * 1024, 256, 8 * 1024, "normal"},
                                                   {32 * 1024 * 1024, 8 * 1024, 8 * 1024 * 1024, "normal"}};
// cfg0=2M  cfg1=66M
const std::vector<BufCfg> kDefaultHugeBufCfgs = {{2 * 1024 * 1024, 256, 8 * 1024, "huge"},
                                                 {66 * 1024 * 1024, 8 * 1024, 64 * 1024 * 1024, "huge"}};
constexpr uint32_t kNormalPageAtomicValue = 4 * 1024; // 4K
constexpr uint32_t kHugePageAtomicValue = 2 * 1024 * 1024;  // 2M
constexpr uint32_t kNormalDefaultBlkSize = 4 * 1024;
constexpr uint32_t kHugeDefaultBlkSize = 8 * 1024;
constexpr uint32_t kMaxBlkSize = 2 * 1024 * 1024;
constexpr const char kNormalPageType[] = "normal";
constexpr const char kHugePageType[] = "huge";
constexpr const char kFuncPpBufCfg[] = "buf_cfg";
constexpr const char kFuncPpBufCfgTotalSize[] = "total_size";
constexpr const char kFuncPpBufCfgBlkSize[] = "blk_size";
constexpr const char kFuncPpBufCfgMaxBufSize[] = "max_buf_size";
constexpr const char kFuncPpBufCfgPageType[] = "page_type";

struct CfgCommGroup {
  std::string group_name;
  std::string rank_list;
};

ge::Status ParseGroupNameToRankId(const std::vector<CfgCommGroup> &cfg_comm_groups,
                              std::map<std::string, std::vector<uint32_t>> &group_name_to_rank_ids) {
  std::map<std::uint32_t, std::set<string>> rank_id_to_group_names;
  for (const auto &group_name_and_rank_ids : cfg_comm_groups) {
    const std::string &group_name = group_name_and_rank_ids.group_name;
    const std::string &rank_ids_str = group_name_and_rank_ids.rank_list;
    const auto normalized = ge::StringUtils::ReplaceAll(rank_ids_str, " ", "");
    if (normalized.empty()) {
      GELOGE(ge::PARAM_INVALID, "Rank string[%s] is invalid.", rank_ids_str.c_str());
      return ge::PARAM_INVALID;
    }
    const std::regex remove_brackets(R"(\[?([0-9,]+)\]?)");
    std::smatch match_result;
    if (!std::regex_match(normalized, match_result, remove_brackets)) {
      GELOGE(ge::FAILED, "Invalid rank ids:%s for group name %s", rank_ids_str.c_str(), group_name.c_str());
      return ge::FAILED;
    }
    const auto rank_id_list = ge::StringUtils::Split(match_result.str(1), ',');
    for (const std::string &rank_id : rank_id_list) {
      try {
        group_name_to_rank_ids[group_name].emplace_back(static_cast<uint32_t>(std::stoi(rank_id)));
      } catch (const std::out_of_range &) {
        GELOGE(ge::FAILED, "Invalid rank id:%s for group name %s (out_of_range)", rank_id.c_str(), group_name.c_str());
        return ge::FAILED;
      }
    }
  }
  return ge::SUCCESS;
}

ge::Status GetDataFlowDeployInfoPath(const std::map<std::string, std::vector<std::string>> &logic_dev_id_to_flow_nodes,
                                     const std::string &file_name, std::string &output_path) {
  nlohmann::ordered_json batch_deploy_info;
  batch_deploy_info[kBatchDeployInfo] = {};
  //  Now that the cluster ID has been identified, iterate through all the logical device ids.
  for (const auto &iter : logic_dev_id_to_flow_nodes) {
    const auto &logic_dev_id = iter.first;
    const auto &flow_node_names = iter.second;
    nlohmann::json json_flow_graph;
    json_flow_graph[kFlowNodeList] = flow_node_names;
    json_flow_graph[kLogicDevList] = logic_dev_id;
    // Add the object to the batch_deploy_info array.
    batch_deploy_info[kBatchDeployInfo].emplace_back(json_flow_graph);
  }
  // Serialize the JSON data to a file.
  output_path = kPrefixPath + file_name;
  std::ofstream output_file(output_path);
  if (!output_file.is_open()) {
    GELOGE(ge::FAILED, "can not open %s to write json data.", output_path.c_str());
    return ge::FAILED;
  }
  try {
    output_file << batch_deploy_info;
  } catch (const std::exception &e) {
    GELOGE(ge::FAILED, "write json data to %s failed.", output_path.c_str());
    return ge::FAILED;
  }
  GELOGI("[GetDataFlowDeployInfoPath] write json data to file:%s", output_path.c_str());
  return ge::SUCCESS;
}

ge::Status SetHcomClusterDescByOption(const std::string &cluster_config, ge::HcomClusterDesc &hcom_cluster_desc) {
  GELOGI("Option %s was set, value = %s", LLM_OPTION_HCOM_CLUSTER_CONFIG, cluster_config.c_str());
  try {
    const auto json_obj = nlohmann::json::parse(cluster_config);
    if (json_obj.contains("comm_group")) {
      const auto comm_groups = json_obj.at("comm_group");
      std::vector<CfgCommGroup> cfg_comm_groups;
      for (const auto &comm_group : comm_groups) {
        CfgCommGroup cfg_comm_group{};
        cfg_comm_group.group_name = comm_group.at("group_name").get<std::string>();
        cfg_comm_group.rank_list = comm_group.at("group_rank_list").get<std::string>();
        GELOGI("group name = [%s], rank_id_list = %s",
               cfg_comm_group.group_name.c_str(),
               cfg_comm_group.rank_list.c_str());
        cfg_comm_groups.emplace_back(std::move(cfg_comm_group));
      }
      GE_CHK_BOOL_RET_STATUS(
          ParseGroupNameToRankId(cfg_comm_groups, hcom_cluster_desc.group_name_to_rank_ids) == ge::SUCCESS,
          ge::LLM_PARAM_INVALID, "Invalid HcomClusterConfig: %s", cluster_config.c_str());
    }
    if (json_obj.contains("rank_table")) {
      hcom_cluster_desc.rank_table = json_obj.at("rank_table").get<std::string>();
      GELOGI("set rank table = %s", hcom_cluster_desc.rank_table.c_str());
    }
  } catch (const nlohmann::json::exception &e) {
    GELOGE(ge::LLM_PARAM_INVALID, "Invalid json string: %s, exception:%s", cluster_config.c_str(), e.what());
    return ge::LLM_PARAM_INVALID;
  }
  GELOGI("SetHcomClusterDescByOption success");
  return ge::SUCCESS;
}
}  // namespace

ge::Status DeployInfo::ParserDeployInfo(const std::map<ge::AscendString, ge::AscendString> &options,
                                        const uint64_t cluster_id) {
  auto iter = options.find(LLM_OPTION_CLUSTER_INFO);
  GE_CHK_BOOL_RET_STATUS(iter != options.cend(), ge::LLM_PARAM_INVALID,
                         "get LLM_OPTION_CLUSTER_INFO failed, options must contain key:%s.", LLM_OPTION_CLUSTER_INFO);
  const nlohmann::ordered_json json = nlohmann::ordered_json::parse(iter->second.GetString());
  GE_CHK_BOOL_RET_STATUS(json.find(kLogicDeviceId) != json.cend() && json[kLogicDeviceId].is_array(),
                         ge::LLM_PARAM_INVALID, "%s must be array.", kLogicDeviceId);
  for (const auto &logical_device_id : json[kLogicDeviceId]) {
    GE_CHK_BOOL_RET_STATUS(logical_device_id.is_string(), ge::LLM_PARAM_INVALID, "logical_device_id must be string");
    logical_device_ids_.emplace_back(logical_device_id);
  }

  iter = options.find(LLM_OPTION_ROLE);
  GE_ASSERT_TRUE(iter != options.end(), "[DeployInfo] not find %s.", LLM_OPTION_ROLE);
  const std::string &role = iter->second.GetString();
  if (json.find(kListenIpInfo) != json.cend()) {
    GE_CHK_BOOL_RET_STATUS(json[kListenIpInfo].is_array(), ge::LLM_PARAM_INVALID, "%s must be array.", kListenIpInfo);
    for (const auto &ip_info : json[kListenIpInfo]) {
      GE_CHK_BOOL_RET_STATUS(ip_info.is_object() && (ip_info.find(kIp) != ip_info.cend()) &&
                                 (ip_info.find(kPort) != ip_info.cend()) && ip_info[kIp].is_number_integer() &&
                                 (ip_info[kPort].is_number_integer()),
                             ge::LLM_PARAM_INVALID, "%s is invalid.", kListenIpInfo);
      listen_ips_info_.emplace_back(std::make_pair(ip_info[kIp], ip_info[kPort]));
    }
    GE_CHK_BOOL_RET_STATUS(logical_device_ids_.size() == listen_ips_info_.size(), ge::LLM_PARAM_INVALID,
                           "logical_device_ids num:%zu not match listen_ips_info num:%zu", logical_device_ids_.size(),
                           listen_ips_info_.size());
  } else {
    GE_CHK_BOOL_RET_STATUS(role != kPrompt, ge::LLM_PARAM_INVALID, "prompt engine must set listen ip info.");
  }

  GE_CHK_STATUS_RET(ParseDeviceToRankId(options), "Failed to parse rank id");
  GE_CHK_STATUS_RET(CreateHcomClusterDesc(options, cluster_id), "Failed to create hcom cluster desc");
  GE_CHK_STATUS_RET(ParseDeviceIndices(options), "Failed to parse device indices");
  return ge::SUCCESS;
}

ge::Status DeployInfo::CreateHcomClusterDesc(const std::map<ge::AscendString, ge::AscendString> &options,
                                             const uint64_t cluster_id) {
  ge::HcomClusterDesc hcom_cluster_desc;
  hcom_cluster_desc.name = kHcomClusterNamePrefix + std::to_string(cluster_id);
  hcom_cluster_desc.device_to_rank_ids = device_to_rank_ids_;
  const auto it = options.find(LLM_OPTION_HCOM_CLUSTER_CONFIG);
  if (it != options.cend()) {
    const std::string cluster_config = it->second.GetString();
    GE_CHK_STATUS_RET_NOLOG(SetHcomClusterDescByOption(cluster_config, hcom_cluster_desc));
  }
  hcom_clusters_desc_[hcom_cluster_desc.name] = hcom_cluster_desc;
  return ge::SUCCESS;
}

const std::map<std::string, ge::HcomClusterDesc> &DeployInfo::GetHcomClusterDesc() const {
  return hcom_clusters_desc_;
}

const std::map<std::string, std::vector<uint32_t>> &DeployInfo::GetDeviceToRankIds() const {
  return device_to_rank_ids_;
}

const std::vector<uint32_t> &DeployInfo::GetRankIds() const {
  return rank_ids_;
}

ge::Status DeployInfo::ParseDeviceToRankId(const std::map<ge::AscendString, ge::AscendString> &options) {
  rank_ids_.resize(logical_device_ids_.size(), UINT32_MAX);
  bool is_multiple_devices = !cache_engine_mode_;
  if (!is_multiple_devices) {
    const auto it = options.find(ge::OPTION_EXEC_DEVICE_ID);
    is_multiple_devices = (it == options.cend());
    if (!is_multiple_devices) {
      std::vector<int32_t> device_ids;
      GE_CHK_STATUS_RET(LLMUtils::ParseDeviceId(options, device_ids, ge::OPTION_EXEC_DEVICE_ID),
                        "Failed to parse device id: %s", it->second.GetString());
      is_multiple_devices = (device_ids.size() > 1U);
    }
  }
  if (is_multiple_devices) {
    // generate rank id from 0
    std::iota(rank_ids_.begin(), rank_ids_.end(), 0U);
  } else {
    // cache engine mode AND set ge.exec.deviceId
    GE_CHK_BOOL_RET_STATUS(logical_device_ids_.size() == 1U, ge::LLM_PARAM_INVALID,
                           "Multiple device id in %s while setting %s",
                           LLM_OPTION_CLUSTER_INFO, ge::OPTION_EXEC_DEVICE_ID);
    const auto it = options.find(ge::OPTION_EXEC_RANK_ID);
    if (it != options.cend()) {
      GE_CHK_STATUS_RET(LLMUtils::ToNumber(it->second.GetString(), rank_ids_.front()),
                        "Failed to parse rank id: %s", it->second.GetString());
      GELOGI("Got rank id from options %s = %u", it->second.GetString(), rank_ids_.front());
    }
  }

  for (size_t i = 0U; i < logical_device_ids_.size(); ++i) {
    const auto &logical_device_id = logical_device_ids_[i];
    const auto rank_id = rank_ids_[i];
    device_to_rank_ids_[logical_device_ids_[i]].emplace_back(rank_ids_[i]);
    logical_device_id_to_flow_nodes_[logical_device_ids_[i]] = {};
    GELOGI("logical device id = %s, rank id = %u.", logical_device_id.c_str(), rank_id);
  }

  return ge::SUCCESS;
}

ge::Status DeployInfo::ParseDeviceIndices(const std::map<ge::AscendString, ge::AscendString> &options) {
  const auto it = options.find(ge::OPTION_EXEC_RANK_ID);
  std::string rank_id_str;
  if (cache_engine_mode_ && (it != options.cend()) && (options.find(ge::OPTION_EXEC_DEVICE_ID) == options.cend())) {
    size_t rank_id = 0U;
    rank_id_str = it->second.GetString();
    GE_CHK_STATUS_RET(LLMUtils::ToNumber(rank_id_str, rank_id),
                      "Failed to parse rank id: %s", rank_id_str.c_str());
    GE_CHK_BOOL_RET_STATUS(rank_id < GetDeployedDeviceNum(), ge::LLM_PARAM_INVALID,
                           "rank_id (%zu) out of range [0, %zu)", rank_id, GetDeployedDeviceNum());
    GELOGI("rank_id = %zu, will run in SPMD mode, logical_device_id = %s",
           rank_id, GetLogicalDeviceIds()[rank_id].c_str());
    device_indices_.emplace_back(rank_id);
  } else {
    for (size_t device_index = 0U; device_index < GetDeployedDeviceNum(); ++device_index) {
      device_indices_.emplace_back(device_index);
    }
  }
  GELOGI("cache_engine_mode = %d, %s = [%s], device_indices = %s",
         static_cast<int32_t>(cache_engine_mode_),
         ge::OPTION_EXEC_RANK_ID,
         rank_id_str.c_str(),
         ge::ToString(device_indices_).c_str());
  return ge::SUCCESS;
}

void DeployInfo::SetCacheEngineMode(bool cache_engine_mode) {
  cache_engine_mode_ = cache_engine_mode;
}

ge::Status NnModelIoInfo::ParserPostProcessModelIoInfo(const std::map<ge::AscendString, ge::AscendString> &options) {
  GE_CHK_BOOL_RET_STATUS(ParsePostProcessModelInputs(options) == ge::SUCCESS, ge::LLM_PARAM_INVALID,
                         "parser post process model inputs info failed");

  GE_CHK_BOOL_RET_STATUS(ParsePostProcessModelOutputs(options) == ge::SUCCESS, ge::LLM_PARAM_INVALID,
                         "parser post process model outputs info failed");
  return ge::SUCCESS;
}

int64_t NnModelIoInfo::GetKvCacheShapeSize() const {
  const ge::Shape ge_shape(inputs_refdata_shape_[0U]);
  const int64_t shape_size = ge_shape.GetShapeSize();
  GELOGI("Kv cache shape size:%ld", shape_size);
  return shape_size;
}

ge::Status NnModelIoInfo::ParsePostProcessModelInputs(const std::map<ge::AscendString, ge::AscendString> &options) {
  GE_CHK_BOOL_RET_STATUS(
      LLMUtils::ParserInputsShapeAndDtype(options, LLM_OPTION_POSTPROCESS_MODEL_INPUTS_SHAPES,
                                          LLM_OPTION_POSTPROCESS_MODEL_INPUTS_DTYPES, postprocess_inputs_shape_,
                                          postprocess_inputs_dtypes_) == ge::SUCCESS,
      ge::LLM_PARAM_INVALID, "do not get the %s or %s option", LLM_OPTION_POSTPROCESS_MODEL_INPUTS_SHAPES,
      LLM_OPTION_POSTPROCESS_MODEL_INPUTS_DTYPES);

  const auto postprocess_model_in_num = static_cast<uint32_t>(postprocess_inputs_shape_.size());
  GE_CHK_BOOL_RET_STATUS(postprocess_model_in_num >= inference_output_num_, ge::LLM_PARAM_INVALID,
                         "postprocess input number (%u) < inference output num (%u)", postprocess_model_in_num,
                         inference_output_num_);
  std::set<uint32_t> external_input_indices;
  for (uint32_t i = inference_output_num_; i < postprocess_model_in_num; ++i) {
    external_input_indices.emplace(i);
    inputs_data_shape_.emplace_back(postprocess_inputs_shape_[i]);
    inputs_data_dtypes_.emplace_back(postprocess_inputs_dtypes_[i]);
    if (!inputs_batch_dim_index_.empty()) {
      inputs_batch_dim_index_.emplace_back(0U);
    }
  }
  postprocess_external_input_num_ = static_cast<uint32_t>(external_input_indices.size());
  return ge::SUCCESS;
}
ge::Status NnModelIoInfo::ParsePostProcessModelOutputs(const std::map<ge::AscendString, ge::AscendString> &options) {
  const auto &iter_output_num = options.find(LLM_OPTION_POSTPROCESS_OUTPUT_NUM);
  GE_CHK_BOOL_RET_STATUS(iter_output_num != options.cend(), ge::LLM_PARAM_INVALID,
                         "option of Llm Engine initialize must contain %s.", LLM_OPTION_POSTPROCESS_OUTPUT_NUM);
  int64_t out_num = 0L;
  GE_CHK_BOOL_RET_STATUS(LLMUtils::ToNumber(iter_output_num->second.GetString(), out_num) == ge::SUCCESS,
                         ge::LLM_PARAM_INVALID,
                         "Invalid option value, option = %s, value = [%s], which is not a int64 value.",
                         LLM_OPTION_POSTPROCESS_OUTPUT_NUM, iter_output_num->second.GetString());
  const auto postprocess_model_out_num = static_cast<uint32_t>(out_num);
  GELOGI("option %s = %u", LLM_OPTION_POSTPROCESS_OUTPUT_NUM, postprocess_model_out_num);

  const auto &it_output_mapping = options.find(LLM_OPTION_OUTPUT_MAPPING);
  if (it_output_mapping != options.cend()) {
    std::set<int64_t> unique_check;
    // "postprocess:1;postprocess:2"
    std::string output_mapping(it_output_mapping->second.GetString());
    GELOGI("Option %s = [%s]", LLM_OPTION_OUTPUT_MAPPING, output_mapping.c_str());
    const auto &mappings = ge::StringUtils::Split(output_mapping, ';');
    for (const auto &mapping : mappings) {
      const auto &type_and_index = ge::StringUtils::Split(mapping, ':');
      GE_CHK_BOOL_RET_STATUS(type_and_index.size() == 2U, ge::LLM_PARAM_INVALID,
                             "invalid type_and_index: [%s], should be ${model_type}:${index}, output mapping: [%s]",
                             mapping.c_str(), output_mapping.c_str());
      GE_CHK_BOOL_RET_STATUS(type_and_index.front() == LLM_MODEL_TYPE_POSTPROCESS, ge::LLM_PARAM_INVALID,
                             "invalid output mapping: %s, only support postprocess model", output_mapping.c_str());
      int64_t pp_out_idx = -1;
      GE_CHK_BOOL_RET_STATUS(ge::ConvertToInt64(type_and_index.back(), pp_out_idx) == ge::SUCCESS,
                             ge::LLM_PARAM_INVALID, "invalid output indices: %s", output_mapping.c_str());
      GE_CHK_BOOL_RET_STATUS(static_cast<uint32_t>(pp_out_idx) < postprocess_model_out_num, ge::LLM_PARAM_INVALID,
                             "pp out index (%ld) out of range [0, %u), output mapping: %s", pp_out_idx,
                             postprocess_model_out_num, output_mapping.c_str());
      GE_CHK_BOOL_RET_STATUS(unique_check.emplace(pp_out_idx).second, ge::LLM_PARAM_INVALID,
                             "Option %s contains duplicated indices %ld, output mapping: %s", LLM_OPTION_OUTPUT_MAPPING,
                             pp_out_idx, output_mapping.c_str());
      postprocess_model_output_indices_.emplace_back(pp_out_idx);
    }
  } else {
    for (uint32_t i = 0U; i < postprocess_model_out_num; ++i) {
      postprocess_model_output_indices_.emplace_back(static_cast<int64_t>(i));
    }
    GELOGI("Option %s not set, will fetch all outputs", LLM_OPTION_OUTPUT_MAPPING);
  }
  GELOGI("out_num:%ld, postprocess_model_output_indices = %s", out_num,
         ge::ToString(postprocess_model_output_indices_).c_str());
  return ge::SUCCESS;
}
ge::Status NnModelIoInfo::ParserInferenceModelIoInfo(const std::map<ge::AscendString, ge::AscendString> &options) {
  // Parsing input_shapes and dtypes of the neural network.
  GE_CHK_BOOL_RET_STATUS(
      LLMUtils::ParserInputsShapeAndDtype(options, LLM_OPTION_MODEL_INPUTS_SHAPES, LLM_OPTION_MODEL_INPUTS_DTYPES,
                                          inputs_data_shape_, inputs_data_dtypes_) == ge::SUCCESS,
      ge::LLM_PARAM_INVALID, "do not get the %s or %s option", LLM_OPTION_MODEL_INPUTS_SHAPES,
      LLM_OPTION_MODEL_INPUTS_DTYPES);

  // Parsing input_shapes and dtypes of the kv cache.
  GE_CHK_BOOL_RET_STATUS(
      LLMUtils::ParserInputsShapeAndDtype(options, LLM_OPTION_MODEL_KV_CACHE_SHAPES, LLM_OPTION_MODEL_KV_CACHE_DTYPES,
                                          inputs_refdata_shape_, inputs_refdata_dtypes_) == ge::SUCCESS,
      ge::LLM_PARAM_INVALID, "do not get the %s or %s option", LLM_OPTION_MODEL_KV_CACHE_SHAPES,
      LLM_OPTION_MODEL_KV_CACHE_DTYPES);

  auto iter = options.find(LLM_OPTION_OUTPUT_NUM);
  GE_CHK_BOOL_RET_STATUS(iter != options.cend(), ge::LLM_PARAM_INVALID, "do not get the %s option",
                         LLM_OPTION_OUTPUT_NUM);
  int64_t out_num = 0L;
  GE_CHK_BOOL_RET_STATUS(LLMUtils::ToNumber(iter->second.GetString(), out_num) == ge::SUCCESS, ge::LLM_PARAM_INVALID,
                         "%s is not a int64 value.", iter->second.GetString());
  inference_output_num_ = static_cast<uint32_t>(out_num);
  iter = options.find(LLM_OPTION_ENABLE_NN_INPUT_FUSION);
  if (iter != options.cend() && iter->second == kEnableFlag) {
    inference_input_num_ = 1U; // nn input fusion, num input is 1
    enable_input_fusion_ = true;
  } else {
    inference_input_num_ = static_cast<uint32_t>(inputs_data_dtypes_.size());
  }
  max_prompt_len_ = kDefaultMaxPromptLen;
  iter = options.find(LLM_OPTION_MAX_PROMPT_LEN);
  if (iter != options.cend()) {
    int32_t max_len = -1;
    GE_CHK_BOOL_RET_STATUS(LLMUtils::ToNumber(iter->second.GetString(), max_len) == ge::SUCCESS,
        ge::LLM_PARAM_INVALID, "%s is not a illegal value of option[%s].", iter->second.GetString(),
        LLM_OPTION_MAX_PROMPT_LEN);
    GE_ASSERT_TRUE(max_len > 0, "Value of option[%s] must be greater than 0.", LLM_OPTION_MAX_PROMPT_LEN);
    max_prompt_len_ = static_cast<uint32_t>(max_len);
  }
  GELOGI("Model input_num:%u, output_num:%u, kv cache num:%zu, max prompt length:%u", inference_input_num_,
         inference_output_num_, inputs_refdata_dtypes_.size(), max_prompt_len_);

  GE_CHK_BOOL_RET_STATUS(
      LLMUtils::InitBatchDimIndex(options, inputs_data_shape_, inputs_batch_dim_index_) == ge::SUCCESS,
      ge::LLM_PARAM_INVALID, "[DecoderManager] InitBatchDimIndex failed.");
  int64_t tmp_batch = 0L;
  GE_CHK_BOOL_RET_STATUS(
      LLMUtils::InitBatchSize(inputs_data_shape_, inputs_batch_dim_index_, tmp_batch) == ge::SUCCESS,
      ge::LLM_PARAM_INVALID, "init batch size failed");
  batch_size_ = tmp_batch;
  return ge::SUCCESS;
}

ge::Status NnModelIoInfo::ParsePipelineStageConfig(const map<ge::AscendString, ge::AscendString> &options) {
  // parse pipeline stages
  const auto it = options.find(LLM_OPTION_KV_CACHE_COUNTS);
  if (it == options.cend() || it->second.GetLength() == 0U) {
    num_ref_data_by_stage_id_.emplace_back(static_cast<int64_t>(inputs_refdata_dtypes_.size()));
    GELOGI("%s not set or empty, single stage model", LLM_OPTION_KV_CACHE_COUNTS);
    return ge::SUCCESS;
  }

  const std::string option_val = it->second.GetString();
  GELOGI("option %s was set, value = %s", LLM_OPTION_KV_CACHE_COUNTS, option_val.c_str());
  const auto counts_str = ge::StringUtils::Split(option_val, ';');
  int64_t total_count = 0;
  for (const auto &count_str : counts_str) {
    int64_t count = -1;
    GE_CHK_BOOL_RET_STATUS(LLMUtils::ToNumber(count_str, count) == ge::SUCCESS,
                           ge::LLM_PARAM_INVALID,
                           "option %s is invalid, item_value (%s) should be number, option value = %s",
                           LLM_OPTION_KV_CACHE_COUNTS, count_str.c_str(), option_val.c_str());
    num_ref_data_by_stage_id_.emplace_back(count);
    GE_ASSERT_TRUE(count > 0,
                   "option %s is invalid, item_value(%s) should > 0, option value = %s",
                   LLM_OPTION_KV_CACHE_COUNTS, count_str.c_str(), option_val.c_str());
    GE_ASSERT_TRUE((!ge::AddOverflow(total_count, count, total_count)),
                   "option %s is invalid, add overflow, value = %s",
                   LLM_OPTION_KV_CACHE_COUNTS,
                   option_val.c_str());
  }
  pipeline_stage_num_ = num_ref_data_by_stage_id_.size();
  GE_ASSERT_TRUE(pipeline_stage_num_ > 1,
                 "option %s is invalid, should be at least 2 items, value = %s",
                 LLM_OPTION_KV_CACHE_COUNTS,
                 option_val.c_str());
  GE_ASSERT_TRUE(static_cast<size_t>(total_count) == inputs_refdata_dtypes_.size(),
                 "option %s is invalid, sum of items (%ld) should be equal to %zu, value = %s",
                 LLM_OPTION_KV_CACHE_COUNTS,
                 total_count,
                 inputs_refdata_dtypes_.size(),
                 option_val.c_str());
  GELOGI("pipeline stage num = %zu, kv num each stage = %s",
         pipeline_stage_num_, ge::ToString(num_ref_data_by_stage_id_).c_str());
  return ge::SUCCESS;
}

ge::Status NnModelIoInfo::ParserIoInfo(const std::map<ge::AscendString, ge::AscendString> &options) {
  GE_CHK_BOOL_RET_STATUS(ParserInferenceModelIoInfo(options) == ge::SUCCESS, ge::LLM_PARAM_INVALID,
                         "parser inference model io info failed");
  GE_CHK_STATUS_RET(ParsePipelineStageConfig(options), "parse pipeline stage option failed");
  if (GetHasPostProcessModel()) {
    GE_CHK_BOOL_RET_STATUS(ParserPostProcessModelIoInfo(options) == ge::SUCCESS, ge::LLM_PARAM_INVALID,
                           "parser post process model io info failed");
  }
  return ge::SUCCESS;
}

ge::Status ProcessPointCompileConfig::CreateModelPpCompileConfig(const std::string &compile_config_file,
                                                                 const uint32_t nn_input_num, const uint32_t kv_num) {
  GELOGI("nn input num:%u, kv num:%u", nn_input_num, kv_num);
  // start index 从0开始，end index需要输入num - 1
  const std::string &nn_indices = "0~" + std::to_string(nn_input_num - 1);
  const uint32_t total_num = nn_input_num + kv_num;
  const std::string &kv_indices = std::to_string(nn_input_num) + "~" + std::to_string(total_num - 1);
  nlohmann::ordered_json invoke_document;
  invoke_document[kInvokeModelFusionInputs] = nn_indices + ";" + kv_indices;
  std::ofstream file(compile_config_file);
  if (file.is_open()) {
    file << invoke_document;
    file.close();
    GELOGI("modelpp compile config already write to %s success.", compile_config_file.c_str());
  } else {
    GELOGE(ge::LLM_PARAM_INVALID, "can not open:%s to write data.", compile_config_file.c_str());
    return ge::LLM_PARAM_INVALID;
  }
  return ge::SUCCESS;
}

ge::Status ProcessPointCompileConfig::CreateFuncPpCompileConfig(const std::string &compile_config_file) {
  nlohmann::ordered_json invoke_document;
  invoke_document[kCompileConfigFuncList] = nlohmann::ordered_json::array();
  invoke_document[kCompileConfigInputNum] = input_num_;
  invoke_document[kCompileConfigOutputNum] = output_num_;
  invoke_document[kCompileConfigBuiltInFlowFunc] = true;

  uint32_t func_in_num = 0U;
  uint32_t func_out_num = 0U;
  for (const auto &func : udf_func_info_) {
    func_in_num += func.input_indices.size();
    func_out_num += func.output_indices.size();
  }
  if ((func_in_num != input_num_) || (func_out_num != output_num_)) {
    GELOGE(ge::LLM_PARAM_INVALID,
           "in/out num between functions and invoke_json setting is different! fun_in_num:%u, fun_out_num:%u, "
           "input_num:%u, output_num:%u", func_in_num, func_out_num, input_num_, output_num_);
    return ge::LLM_PARAM_INVALID;
  }
  // Iterate through each function object, convert it to a JSON object, and add it to the func_list.
  for (const auto &function : udf_func_info_) {
    nlohmann::ordered_json func_json;
    func_json[kCompileConfigFuncName] = function.func_name;

    // Add output_index only when it is not empty.
    if (!function.input_indices.empty()) {
      func_json[kCompileConfigInputsIndex] = function.input_indices;
    }
    if (!function.output_indices.empty()) {
      func_json[kCompileConfigOutputsIndex] = function.output_indices;
    }
    invoke_document[kCompileConfigFuncList].push_back(func_json);
  }
  if (!buf_pool_cfg_.empty()) {
    invoke_document[kFuncPpBufCfg] = nlohmann::ordered_json::array();
    for (const auto &cfg : buf_pool_cfg_) {
      nlohmann::ordered_json cfg_json;
      cfg_json[kFuncPpBufCfgTotalSize] = cfg.total_size;
      cfg_json[kFuncPpBufCfgBlkSize] = cfg.blk_size;
      cfg_json[kFuncPpBufCfgMaxBufSize] = cfg.max_buf_size;
      cfg_json[kFuncPpBufCfgPageType] = cfg.page_type;
      invoke_document[kFuncPpBufCfg].push_back(cfg_json);
    }
  }
  std::ofstream file(compile_config_file);
  if (file.is_open()) {
    file << invoke_document;
    file.close();
    GELOGI("json data already write to %s success.", compile_config_file.c_str());
  } else {
    GELOGE(ge::LLM_PARAM_INVALID, "can not open file:%s to write json data.", compile_config_file.c_str());
    return ge::LLM_PARAM_INVALID;
  }
  return ge::SUCCESS;
}

void ProcessPointCompileConfig::ConstructBufCfg(const std::set<uint32_t> &kv_tensor_sizes) {
  std::map<uint32_t, BufCfg> buf_size_to_normal_buf_cfg;
  std::map<uint32_t, BufCfg> buf_size_to_huge_buf_cfg;
  std::set<uint32_t> normal_algin_set;
  std::set<uint32_t> huge_algin_set;
  for (const auto &tensor_size : kv_tensor_sizes) {
    // skip to generate config while tensor size is less than 2M or tensor_size+1024+2M>uint32_max
    if ((tensor_size <= kHugePageAtomicValue) ||
        (tensor_size > (UINT32_MAX - kRuntimeTensorDescSize - kHugePageAtomicValue))) {
      continue;
    }
    uint32_t size_with_desc = kRuntimeTensorDescSize + tensor_size;
    // algin as 4K
    const uint32_t normal_align_size = (size_with_desc + kNormalPageAtomicValue - 1U) & ~(kNormalPageAtomicValue - 1U);
    (void)normal_algin_set.insert(normal_align_size);
    // algin as 2M
    const uint32_t huge_align_size = (size_with_desc + kHugePageAtomicValue - 1U) & ~(kHugePageAtomicValue - 1U);
    (void)huge_algin_set.insert(huge_align_size);
    // ordered as max buf size
    buf_size_to_normal_buf_cfg[normal_align_size] = {
        .total_size = normal_align_size + kNormalPageAtomicValue, .blk_size = kNormalDefaultBlkSize,
        .max_buf_size = normal_align_size, .page_type = kNormalPageType};
    buf_size_to_huge_buf_cfg[huge_align_size] = {
        .total_size = huge_align_size + kHugePageAtomicValue, .blk_size = kHugeDefaultBlkSize,
        .max_buf_size = huge_align_size, .page_type = kHugePageType};
  }
  if ((buf_size_to_normal_buf_cfg.empty()) && (buf_size_to_huge_buf_cfg.empty())) {
    GELOGI("There is no valid tensor size to construct buf config. Using default buffer config.");
    return;
  }
  // add default config
  for (auto &default_normal_cfg : kDefaultNormalBufCfgs) {
    if (normal_algin_set.count(default_normal_cfg.max_buf_size) == 0UL) {
        buf_size_to_normal_buf_cfg[default_normal_cfg.max_buf_size] = default_normal_cfg;
    }
  }
  for (auto &default_huge_cfg : kDefaultHugeBufCfgs) {
    if (huge_algin_set.count(default_huge_cfg.max_buf_size) == 0UL) {
        buf_size_to_huge_buf_cfg[default_huge_cfg.max_buf_size] = default_huge_cfg;
    }
  }
  // push all config as order
  for (const auto &buf_cfg : buf_size_to_normal_buf_cfg) {
    buf_pool_cfg_.emplace_back(buf_cfg.second);
  }
  for (const auto &buf_cfg : buf_size_to_huge_buf_cfg) {
    buf_pool_cfg_.emplace_back(buf_cfg.second);
  }
  return;
}

ge::Status ProcessPointCompileConfig::CheckBufCfgValue(const BufCfg &buf_cfg) const {
  GE_ASSERT_TRUE(buf_cfg.total_size != 0U, "Total size can not be zero or larger than UINT32_MAX");
  GE_ASSERT_TRUE(buf_cfg.max_buf_size != 0U, "max buf size can not be zero or larger than UINT32_MAX");
  GE_ASSERT_TRUE(buf_cfg.blk_size != 0U, "blk size not be zero or larger than UINT32_MAX");
  GE_ASSERT_TRUE((buf_cfg.total_size > buf_cfg.max_buf_size) && (buf_cfg.max_buf_size >= buf_cfg.blk_size),
      "The following three params not meet the requirement: total_size[%u] > max_buf_size[%u] >= blk_size[%u]",
      buf_cfg.total_size, buf_cfg.max_buf_size, buf_cfg.blk_size);
    GE_ASSERT_TRUE(buf_cfg.blk_size != 0, "The blk_size[%u] should not be 0.", buf_cfg.blk_size);
    GE_ASSERT_TRUE((buf_cfg.blk_size & (buf_cfg.blk_size - 1U)) == 0U, "The blk_size[%u] should be 2^n.",
                   buf_cfg.blk_size);
    GE_ASSERT_TRUE(buf_cfg.blk_size <= kMaxBlkSize, "The blk_size[%u] should not greater than 2M.", buf_cfg.blk_size);
    GE_ASSERT_TRUE(buf_cfg.total_size % buf_cfg.blk_size == 0UL,
        "The buffer size[%u] should be multiple of blk_size[%u].", buf_cfg.total_size, buf_cfg.blk_size);
    return ge::SUCCESS;
}

ge::Status ProcessPointCompileConfig::CheckBufPoolCfgJson(nlohmann::json buf_cfg_json) const {
  GE_ASSERT_TRUE(buf_cfg_json.contains(kFuncPpBufCfgTotalSize), "Config option must contain %s.",
                 kFuncPpBufCfgTotalSize);
  GE_ASSERT_TRUE(buf_cfg_json[kFuncPpBufCfgTotalSize].is_number_unsigned(),
                 "From config option string %s should be unsigned int type.", kFuncPpBufCfgTotalSize);
  GE_ASSERT_TRUE(buf_cfg_json.contains(kFuncPpBufCfgBlkSize), "Cfg option must contain %s.", kFuncPpBufCfgBlkSize);
  GE_ASSERT_TRUE(buf_cfg_json[kFuncPpBufCfgBlkSize].is_number_unsigned(),
                 "From config option string %s should be unsigned int type.", kFuncPpBufCfgBlkSize);
  GE_ASSERT_TRUE(buf_cfg_json.contains(kFuncPpBufCfgMaxBufSize), "Cfg option must contain %s.",
                 kFuncPpBufCfgMaxBufSize);
  GE_ASSERT_TRUE(buf_cfg_json[kFuncPpBufCfgMaxBufSize].is_number_unsigned(),
                 "From config option string %s should be unsigned int type.", kFuncPpBufCfgMaxBufSize);
  return ge::SUCCESS;
}

ge::Status ProcessPointCompileConfig::CheckAndConstructBufCfg(
      const std::map<ge::AscendString, ge::AscendString> &options) {
  const auto iter = options.find(LLM_OPTION_BUF_POOL_CFG);
  if (iter == options.end()) {
    GELOGI("Buffer pool config is not set.");
    return ge::SUCCESS;
  }
  std::string buf_cfg_str = iter->second.GetString();
  GE_ASSERT_TRUE(!buf_cfg_str.empty(), "Buffer pool config can not be empty while this option is set.");
  try {
    nlohmann::json cfg_json = nlohmann::json::parse(buf_cfg_str);
    GE_ASSERT_TRUE(cfg_json.contains(kFuncPpBufCfg),
                   "Buffer pool config must contains buf_cfg list node.");
    const auto &json_buf_cfg = cfg_json[kFuncPpBufCfg];
    GE_ASSERT_TRUE(json_buf_cfg.is_array(), "buf_cfg should be array.");
    GE_ASSERT_TRUE(json_buf_cfg.size() > 0, "buf_cfg should contain at least one element.");
    uint32_t last_max_buf_size = 0U;
    for (const auto &cfg_item : json_buf_cfg) {
      GE_CHK_STATUS_RET(CheckBufPoolCfgJson(cfg_item), "Check buf cfg option json is invalid.");
      BufCfg buf_cfg = {cfg_item[kFuncPpBufCfgTotalSize], cfg_item[kFuncPpBufCfgBlkSize],
                        cfg_item[kFuncPpBufCfgMaxBufSize], kNormalPageType};
      GE_CHK_STATUS_RET(CheckBufCfgValue(buf_cfg), "Check buffer config value failed.");
      GE_ASSERT_TRUE(buf_cfg.max_buf_size > last_max_buf_size, "Normal page type should be sorted. "
          "But current size[%zu] is less or equal to last gear[%zu].", buf_cfg.max_buf_size, last_max_buf_size);
      last_max_buf_size = buf_cfg.max_buf_size;
      buf_pool_cfg_.emplace_back(buf_cfg);
      buf_cfg.page_type = kHugePageType;
      buf_pool_cfg_.emplace_back(buf_cfg);
      GELOGI("Parse buf pool config success. total size[%u] block size[%u] max buf size[%u]",
             buf_cfg.total_size, buf_cfg.blk_size, buf_cfg.max_buf_size);
    }
  } catch (const nlohmann::json::exception &e) {
    GELOGE(ge::LLM_PARAM_INVALID, "Parse buf pool config, exception = %s", e.what());
    return ge::LLM_PARAM_INVALID;
  }
  return ge::SUCCESS;
}

void ProcessPointCompileConfig::AddUdfFuncInfo(const std::string &func_name, const std::vector<uint32_t> &input_indices,
                                               const std::vector<uint32_t> &output_indices) {
  const auto &iter =
      std::find_if(udf_func_info_.cbegin(), udf_func_info_.cend(),
                   [&func_name](const UdfFuncInfo &udf_func_info) { return udf_func_info.func_name == func_name; });
  if (iter == udf_func_info_.cend()) {
    udf_func_info_.emplace_back(UdfFuncInfo{func_name, input_indices, output_indices});
    return;
  }
  GELOGI("Udf func:%s already added", func_name.c_str());
}

ge::Status FlowGraphManager::ParserOmToFlowModel(const std::vector<std::string> &om_paths,
                                                 std::vector<std::string> &flow_model_paths,
                                                 size_t model_index) {
  const auto &device_indices = deploy_info_.GetDeviceIndices();
  auto normalized_om_paths = om_paths;
  if (cache_engine_mode_ && (device_indices.size()) == 1U && (om_paths.size() == 1U)) {
    normalized_om_paths.clear();
    normalized_om_paths.resize(deploy_info_.GetDeployedDeviceNum());
    normalized_om_paths[device_indices.front()] = om_paths.front();
  } else {
    GE_ASSERT_TRUE(om_paths.size() == deploy_info_.GetDeployedDeviceNum(),
                   "model num:%zu not equal deployed device num:%zu",
                   om_paths.size(), deploy_info_.GetDeployedDeviceNum());
  }
  LlmFlowModelSaverFromOmList saver(deploy_info_, normalized_om_paths);
  return saver.SaveToOm(cluster_id_, cache_engine_mode_, flow_model_paths, model_index);
}

ge::Status FlowGraphManager::ParserOmToFlowModel(const std::string &om_path,
                                                 std::vector<std::string> &flow_model_paths,
                                                 size_t model_index) {
  GEEVENT("load flow_model om from %s", om_path.c_str());
  LlmFlowModelSaverFromFlowModel om_saver(deploy_info_, om_path);
  GE_CHK_STATUS_RET(om_saver.Prepare());
  return om_saver.SaveToOm(cluster_id_, cache_engine_mode_, flow_model_paths, model_index);
}

ge::Status FlowGraphManager::ParserModelBufferDataToFlowModel(
    const std::vector<ge::ModelBufferData> &model_buffer_datas, const std::vector<std::string> &om_paths,
    std::vector<std::string> &flow_model_paths, size_t model_index) {
  GE_ASSERT_TRUE(model_buffer_datas.size() == om_paths.size(), "model num:%zu not om path size:%zu",
                 model_buffer_datas.size(), om_paths.size());

  const auto &device_indices = deploy_info_.GetDeviceIndices();
  auto normalized_om_paths = om_paths;
  auto normalized_model_buffer_datas = model_buffer_datas;
  if (cache_engine_mode_ && (device_indices.size()) == 1U && (om_paths.size() == 1U)) {
    normalized_om_paths.clear();
    normalized_om_paths.resize(deploy_info_.GetDeployedDeviceNum());
    normalized_om_paths[device_indices.front()] = om_paths.front();
    normalized_model_buffer_datas.clear();
    normalized_model_buffer_datas.resize(deploy_info_.GetDeployedDeviceNum());
    normalized_model_buffer_datas[device_indices.front()] = model_buffer_datas.front();
  } else {
    GE_ASSERT_TRUE(model_buffer_datas.size() == device_indices.size(),
                   "model num:%zu not equal deployed device num:%zu", model_buffer_datas.size(),
                   device_indices.size());
  }
  LlmFlowModelSaverFromModelBuffer om_saver(deploy_info_, normalized_model_buffer_datas, normalized_om_paths);
  return om_saver.SaveToOm(cluster_id_, cache_engine_mode_, flow_model_paths, model_index);
}

ge::Status FlowGraphManager::PreparePostProcessFlowModel(const std::vector<ge::ModelBufferData> &model_buffer_datas,
                                                         const std::map<ge::AscendString, ge::AscendString> &options,
                                                         std::vector<std::string> &flow_model_paths,
                                                         size_t model_index) const {
  const auto &it = options.find(LLM_OPTION_POSTPROCESS_MODEL_OM_CACHE_PATH);
  GE_CHK_BOOL_RET_STATUS(it != options.cend(), ge::LLM_PARAM_INVALID,
                         "options of llm engine initialize must contain %s.",
                         LLM_OPTION_POSTPROCESS_MODEL_OM_CACHE_PATH);
  std::vector<std::string> pp_om_list = ge::StringUtils::Split(it->second.GetString(), ';');
  for (auto &om_path : pp_om_list) {
    GELOGI("postprocess om path is %s.", om_path.c_str());
    ge::StringUtils::Trim(om_path);
    GE_CHK_BOOL_RET_STATUS(!om_path.empty(), ge::LLM_PARAM_INVALID, "Option %s contains empty element: %s",
                           LLM_OPTION_POSTPROCESS_MODEL_OM_CACHE_PATH, it->second.GetString());
  }
  uint32_t idx = 0U;  // 只有device 0需要
  ge::FlowModelPtr flow_model;
  std::string om_directory;
  if (!model_buffer_datas.empty()) {
    // get flow_model from model buff data.
    GE_CHK_STATUS_RET(ge::FlowModelHelper::LoadFlowModelFromBuffData(model_buffer_datas.front(), flow_model),
                      "load flow model from model buff data failed.");
    om_directory = pp_om_list[idx];
    std::string dump_name = "flow_model_" + std::to_string(cluster_id_) + "_index_" + std::to_string(idx);
    GE_DUMP(flow_model->GetRootGraph(), dump_name);
  } else {
    GE_CHK_STATUS_RET(LLMUtils::GetFolderPath(pp_om_list[idx], om_directory));
    GE_CHK_STATUS_RET(ge::FlowModelHelper::LoadFlowModelFromOmFile(pp_om_list.front().c_str(), flow_model),
                      "load flow model from om failed.");
  }
  const std::string &om_name = LLMUtils::FormatAbsolutePath(om_directory) + kPostProcessModelNamePrefix +
                               std::to_string(cluster_id_) + "_model_" + std::to_string(model_index) + "_index_" +
                               std::to_string(idx) + ".om";
  flow_model_paths.emplace_back(om_name);
  GELOGI("%u flow_model_om_path:%s, om_name:%s.", idx, om_directory.c_str(), om_name.c_str());
  GE_CHK_STATUS_RET(
      LlmFlowModelSaverFromOmList::SaveFlowModelToOm(cluster_id_, model_index, idx, om_name, flow_model, false),
      "SaveToOmModel failed, flow_model:%s.", flow_model->GetModelName().c_str());
  return ge::SUCCESS;
}

// 默认 model_type_to_buffer_datas 的 size 为 1
// 1、如果包含 LLM_OPTION_LOAD_TYPE_FLOWMODEL选项，并且选项为1 && 并且包含了inference标志 则表示走的是加载单个flow_model的模式
// 2、如果没有inference选项，或者model_buffer_data为空，则走的是加载ge_root_model的逻辑
// 3、其他情况走的是ModelBufferData的逻辑
ge::Status FlowGraphManager::ConvertInputModelsToOm(
    const std::map<ge::AscendString, std::vector<ge::ModelBufferData>> &model_type_to_buffer_datas,
    const std::map<ge::AscendString, ge::AscendString> &options, size_t model_index) {
  const auto &iter = options.find(LLM_OPTION_OM_CACHE_PATH);
  GE_CHK_BOOL_RET_STATUS(iter != options.cend(), ge::LLM_PARAM_INVALID,
                         "options of llm engine initialize must contain %s.", LLM_OPTION_OM_CACHE_PATH);
  std::vector<std::string> om_list = ge::StringUtils::Split(iter->second.GetString(), ';');
  GE_CHK_BOOL_RET_STATUS(!LLMUtils::ContainsEmptyStrings(om_list), ge::LLM_PARAM_INVALID,
                         "%s contain empty element, please check.", iter->second.GetString());
  for (const auto &om_path : om_list) {
    GELOGI("om path is:%s", om_path.c_str());
  }
  // 初始化推理模型相关
  const auto &it_inference_model = model_type_to_buffer_datas.find(LLM_MODEL_TYPE_INFERENCE);
  const auto &iter_flow_model = options.find(LLM_OPTION_LOAD_TYPE_FLOWMODEL);
  const auto it_postprocess = model_type_to_buffer_datas.find(LLM_MODEL_TYPE_POSTPROCESS);
  if ((it_inference_model == model_type_to_buffer_datas.cend()) || (it_inference_model->second.empty())) {
    if ((iter_flow_model != options.cend()) && (iter_flow_model->second == "1")) {
      GE_ASSERT_TRUE(om_list.size() == 1U, "flow_model size should be %zu", om_list.size());
      GE_CHK_STATUS_RET(ParserOmToFlowModel(om_list[0], inference_model_paths_[model_index], model_index),
                        "parser om to flow model failed");
    } else {
      GE_CHK_STATUS_RET(ParserOmToFlowModel(om_list, inference_model_paths_[model_index], model_index),
                        "parser om to flow model failed");
    }
  } else if (!it_inference_model->second.empty()) {
    GE_CHK_STATUS_RET(
        ParserModelBufferDataToFlowModel(it_inference_model->second, om_list, inference_model_paths_[model_index],
                                         model_index), "parser model buffer data to om failed.");
  }
  // 初始化后处理模型相关
  if ((it_postprocess != model_type_to_buffer_datas.cend()) && (!it_postprocess->second.empty())) {
    GE_CHK_STATUS_RET(
        PreparePostProcessFlowModel(it_postprocess->second, options, pp_model_paths_[model_index], model_index),
        "Failed to parse post process model options");
    nn_model_io_infos_[model_index].SetHasPostProcessModel(true);
  } else if (options.find(LLM_OPTION_POSTPROCESS_MODEL_OM_CACHE_PATH) != options.cend()) {
    GE_CHK_STATUS_RET(PreparePostProcessFlowModel({}, options, pp_model_paths_[model_index], model_index),
                      "Failed to parse post process model options");
    nn_model_io_infos_[model_index].SetHasPostProcessModel(true);
  } else {
    GELOGI("Postprocess model is not enabled");
  }
  return ge::SUCCESS;
}

void FlowGraphManager::CreateFlowDataInfo(const std::string &prefix, const std::vector<uint32_t> &indices,
                                          std::vector<std::vector<int64_t>> inputs_data_shape,
                                          std::vector<ge::DataType> inputs_data_dtypes,
                                          std::vector<FlowDataInfo> &flow_data_infos) const {
  for (size_t i = 0U; i < indices.size(); ++i) {
    const uint32_t input_index = indices[i];
    GELOGD("Begin to create model execute input flow data, prefix = %s, index:%zu", prefix.c_str(), input_index);
    std::string flow_data_name = prefix + std::to_string(input_index);
    ge::TensorDesc input_tensor_desc;
    if (!inputs_data_shape.empty() && !inputs_data_dtypes.empty()) {
      input_tensor_desc.SetShape(ge::Shape(inputs_data_shape[i]));
      input_tensor_desc.SetDataType(inputs_data_dtypes[i]);
      input_tensor_desc.SetFormat(ge::FORMAT_ND);
    }
    flow_data_infos.emplace_back(FlowDataInfo{flow_data_name, input_index, input_tensor_desc});
  }
}

ge::dflow::FlowData FlowGraphManager::CreateFlowData(std::string data_name, const int64_t index,
                                                     const ge::TensorDesc &tensor_desc) const {
  auto flow_data = ge::dflow::FlowData(data_name.c_str(), index);
  flow_data.UpdateInputDesc("x", tensor_desc);
  flow_data.UpdateOutputDesc("y", tensor_desc);
  return flow_data;
}

ge::dflow::FlowNode FlowGraphManager::CreateFlowNode(const std::string &node_name, uint32_t input_num,
                                                     uint32_t output_num, const std::string &compile_config,
                                                     const FunctionPpSetter &pp_setter) const {
  std::string pp_name = node_name + kFlowNodeNameSuffix;
  auto pp = ge::dflow::FunctionPp(pp_name.c_str()).SetCompileConfig(compile_config.c_str());
  pp = pp_setter(pp);
  auto node = ge::dflow::FlowNode(node_name.c_str(), input_num, output_num);
  node.AddPp(pp);
  return node;
}

// flow node infos 需要按照执行序关系排列
ge::Status FlowGraphManager::ConstructFlowGraph(const std::vector<FlowDataInfo> &flow_data_infos,
                                                const std::vector<FlowNodeInfo> &flow_node_infos) {
  std::map<std::string, ge::dflow::FlowOperator> flow_nodes;
  std::vector<ge::dflow::FlowOperator> inputs_operator;
  std::vector<ge::dflow::FlowOperator> outputs_operator;
  // 创建flow data节点, data节点是共用的
  for (const auto &flow_data_info : flow_data_infos) {
    auto flow_data = CreateFlowData(flow_data_info.name, flow_data_info.index, flow_data_info.tensor_desc);
    flow_nodes.emplace(flow_data_info.name, flow_data);
    inputs_operator.emplace_back(flow_data);
  }
  // 创建flow node节点
  for (const auto &flow_node_info : flow_node_infos) {
    auto flow_node = CreateFlowNode(flow_node_info.name, flow_node_info.input_num, flow_node_info.output_num,
                                    flow_node_info.compile_config, flow_node_info.pp_setter);
    auto &logical_device_to_flow_nodes = deploy_info_.GetLogicalDeviceIdToFlowNodes();
    const std::string deployed_logical_device =
        deploy_info_.GetLogicalDeviceIds()[flow_node_info.deployed_logical_device];
    logical_device_to_flow_nodes[deployed_logical_device].emplace_back(flow_node_info.name);
    GELOGI("Add node:%s to device:%s", flow_node_info.name.c_str(), deployed_logical_device.c_str());
    flow_nodes.emplace(flow_node_info.name, flow_node);
    if (flow_node_info.as_output) {
      outputs_operator.emplace_back(flow_node);
    }
    // 添加输入
    for (size_t i = 0U; i < flow_node_info.src_names.size(); ++i) {
      const auto &src_name = flow_node_info.src_names[i];
      const uint32_t src_index = flow_node_info.src_indices[i];
      const uint32_t dst_index = flow_node_info.dst_indices[i];
      GELOGI("link node:[%s:%u] to node:[%s:%u]", src_name.c_str(), src_index, flow_node_info.name.c_str(), dst_index);
      flow_node.SetInput(dst_index, flow_nodes.at(src_name), flow_node_info.src_indices[i]);
    }
  }
  flow_graph_ = ge::MakeShared<ge::dflow::FlowGraph>((kFlowGraphNamePrefix + std::to_string(cluster_id_)).c_str());
  GE_CHECK_NOTNULL(flow_graph_);
  flow_graph_->SetInputs(inputs_operator).SetOutputs(outputs_operator);
  flow_graph_->SetContainsNMappingNode(true);
  return ge::SUCCESS;
}

ge::Status FlowGraphManager::BuildFlowGraph(const std::map<ge::AscendString, ge::AscendString> &options,
                                            GeApi *ge_api) {
  std::string dataflow_deploy_info_path;
  std::string
      deploy_node_file_name = std::string(flow_graph_->GetName()) + unique_path_str_ + kDataFlowDeployFileSuffix;
  GE_CHK_STATUS_RET(GetDataFlowDeployInfoPath(deploy_info_.GetLogicalDeviceIdToFlowNodes(), deploy_node_file_name,
                                              dataflow_deploy_info_path),
                    "[GetDataFlowDeployInfoPath] failed, flow_graph: %s.", flow_graph_->GetName());

  std::map<ge::AscendString, ge::AscendString> graph_options = {
      {OPTION_DATA_FLOW_DEPLOY_INFO_PATH, dataflow_deploy_info_path.c_str()}};
  const auto option_iter = options.find(LLM_OPTION_OUTPUT_MAX_SIZE);
  if (option_iter != options.end()) {
    graph_options[ge::OUTPUT_MAX_SIZE.c_str()] = option_iter->second;
  }
  GE_DUMP(ge::GraphUtilsEx::GetComputeGraph(flow_graph_->ToGeGraph()),
          std::string(kLlmFlowGraphDumpName) +flow_graph_->GetName());

  auto &ge_api_instance = ge_api != nullptr ? *ge_api : GeApi::GetInstance();
  GE_CHK_STATUS_RET(ge_api_instance.AddGraph(kDefaultGraphId, flow_graph_->ToGeGraph(), graph_options),
                    "[AddForFlowGraph][AddGraph] failed, flow_graph: %s.", flow_graph_->GetName());

  std::vector<ge::Tensor> inputs;
  GE_CHK_STATUS_RET(ge_api_instance.BuildGraph(kDefaultGraphId, inputs),
                    "[PromptManager] BuildForFlowGraph failed.");
  return ge::SUCCESS;
}

ge::Status FlowGraphManager::PrepareFlowGraphInfo(
    const std::vector<std::map<ge::AscendString, std::vector<ge::ModelBufferData>>> &model_defines,
    const std::vector<std::map<ge::AscendString, ge::AscendString>> &model_options,
    const std::map<ge::AscendString, ge::AscendString> &options) {
  inference_model_paths_.resize(model_defines.size());
  nn_model_io_infos_.resize(model_defines.size(), NnModelIoInfo());
  pp_model_paths_.resize(model_defines.size());
  GE_CHK_STATUS_RET(LLMUtils::ParseEnableBufCfg(options, enable_buf_cfg_), "Enable buf cfg option is invalid.");
  deploy_info_.SetCacheEngineMode(cache_engine_mode_);
  ge::Status ret = deploy_info_.ParserDeployInfo(options, cluster_id_);
  for (size_t i = 0; i < model_defines.size(); ++i) {
    const auto &model_type_to_buffer_datas = model_defines[i];
    const auto &single_model_options = model_options[i];
    // 解析cluster部署的logical_device信息
    GE_CHK_BOOL_RET_STATUS(ret == ge::SUCCESS, ret, "parser cluster deployed info failed");
    // 解析模型的路径，转换成modelPp用的om
    ret = ConvertInputModelsToOm(model_type_to_buffer_datas, single_model_options, i);
    GE_CHK_BOOL_RET_STATUS(ret == ge::SUCCESS, ret, "parser nn io info failed");
    // 解析模型IO的信息
    if (parse_model_io_) {
      ret = nn_model_io_infos_[i].ParserIoInfo(single_model_options);
      GE_CHK_BOOL_RET_STATUS(ret == ge::SUCCESS, ret, "parser nn io info failed");
      GE_CHK_BOOL_RET_STATUS((GetDeployedDeviceNum() % GetPipelineStageNum(i)) == 0U,
                             ge::LLM_PARAM_INVALID,
                             "deploy_device_num(%zu) cannot be evenly divided by pipeline_stage_num(%zu)",
                             GetDeployedDeviceNum(), GetPipelineStageNum(i));
    }
  }
  return ge::SUCCESS;
}

ge::Status FlowGraphManager::ConstructFlowGraph(const FlowNodeDef &flow_node_def,
                                                const std::map<ge::AscendString, ge::AscendString> &options,
                                                const std::vector<int32_t> &device_ids) {
  deploy_info_.SetCacheEngineMode(cache_engine_mode_);
  GE_CHK_STATUS_RET(deploy_info_.ParserDeployInfo(options, cluster_id_));
  std::map<std::string, ge::dflow::FlowOperator> flow_nodes;
  std::vector<ge::dflow::FlowOperator> outputs_operator;
  GE_CHK_STATUS_RET(GenerateUniquePathStr(flow_node_def, device_ids));
  const std::string &compile_config_file = std::string("/tmp/invoke_func") + unique_path_str_ + ".json";
  ProcessPointCompileConfig process_point_compile_config = ProcessPointCompileConfig(
      flow_node_def.NumInputs(), flow_node_def.NumOutputs());
  for (const auto &flow_func_def : flow_node_def.flow_func_defs) {
    process_point_compile_config.AddUdfFuncInfo(flow_func_def.func_name,
                                                flow_func_def.input_indices,
                                                flow_func_def.output_indices);
  }
  GE_CHK_STATUS_RET(process_point_compile_config.CheckAndConstructBufCfg(options),
      "Construct buffer pool config by option failed.");
  const auto ret = process_point_compile_config.CreateFuncPpCompileConfig(compile_config_file);
  GE_CHK_BOOL_RET_STATUS(ret == ge::SUCCESS, ret, "create func pp compile config failed");

  std::vector<FlowDataInfo> flow_data_infos;
  for (const auto &flow_func_def : flow_node_def.flow_func_defs) {
    CreateFlowDataInfo(flow_func_def.input_name_prefix, flow_func_def.input_indices, {}, {},
                       flow_data_infos);
  }
  std::vector<ge::dflow::FlowOperator> inputs_operator;
  for (const auto &flow_data_info : flow_data_infos) {
    auto flow_data = CreateFlowData(flow_data_info.name, flow_data_info.index, flow_data_info.tensor_desc);
    flow_nodes.emplace(flow_data_info.name, flow_data);
    inputs_operator.emplace_back(flow_data);
  }

  // 创建flow node节点
  auto flow_node = CreateFlowNode(flow_node_def.name, flow_node_def.NumInputs(), flow_node_def.NumOutputs(),
                                  compile_config_file, flow_node_def.pp_setter);
  GE_ASSERT_TRUE(flow_nodes.emplace(flow_node_def.name, flow_node).second);
  outputs_operator.emplace_back(flow_node);
  const std::string deployed_logical_device =
      deploy_info_.GetLogicalDeviceIds()[flow_node_def.logical_device_index];
  GELOGI("Add node:%s to device_index=%zu, logical_device_id=%s",
         flow_node_def.name.c_str(), flow_node_def.logical_device_index, deployed_logical_device.c_str());
  deploy_info_.GetLogicalDeviceIdToFlowNodes()[deployed_logical_device].emplace_back(flow_node_def.name);
  // 添加输入
  for (size_t i = 0U; i < flow_node_def.NumInputs(); ++i) {
    flow_node.SetInput(i, inputs_operator[i], 0U);
  }
  auto graph_name = kFlowGraphNamePrefix + std::to_string(cluster_id_);
  if (deploy_info_.GetDeviceIndices().size() < deploy_info_.GetDeployedDeviceNum()) {
    graph_name += ("_" + std::to_string(deploy_info_.GetDeviceIndices().front()));
  }
  flow_graph_ = ge::MakeShared<ge::dflow::FlowGraph>(graph_name.c_str());
  GE_CHECK_NOTNULL(flow_graph_);
  flow_graph_->SetInputs(inputs_operator).SetOutputs(outputs_operator);
  return ge::SUCCESS;
}

void FlowGraphManager::SetCacheEngineMode(bool cache_engine_mode) {
  cache_engine_mode_ = cache_engine_mode;
}

void FlowGraphManager::SetParseModelIo(bool parse_model_io) {
  parse_model_io_ = parse_model_io;
}

ge::Status FlowGraphManager::GetKvTensorSizes(std::set<uint32_t> &kv_tensor_sizes) const {
  for (size_t i = 0; i < nn_model_io_infos_.size(); ++i) {
    const auto &shapes = nn_model_io_infos_[i].GetInputsRefDataShape();
    GE_ASSERT_TRUE(!shapes.empty(), "kv tensor can not be empty.");
    auto shape = shapes[0];
    uint32_t counter = 0U;
    for (size_t j = 0; j < shape.size(); ++j) {
      if (shape[j] == -1) {
        shape[j] = nn_model_io_infos_[i].GetMaxPromptLength();
        counter++;
      }
    }
    GE_ASSERT_TRUE(counter <= 1U, "More than one dim value is -1 in kv ref data shapes.");
    const auto &data_types = nn_model_io_infos_[i].GetInputsRefDataDtypes();
    GE_ASSERT_TRUE(!data_types.empty(), "Kv cache refdata data types can not be empty while shapes is not empty.");
    const auto &data_type = data_types[0];
    int64_t tensor_size = -1;
    const auto ret = ge::TensorUtils::CalcTensorMemSize(ge::GeShape(shape), ge::FORMAT_ND, data_type, tensor_size);
    GE_CHK_STATUS_RET(ret, "get tensor size failed");
    if (tensor_size > 0) {
      (void)kv_tensor_sizes.insert(static_cast<uint32_t>(tensor_size));
    } else {
      GELOGW("There are negative dim value in shapes. Max prompt length option may not be set.");
    }
  }
  return ge::SUCCESS;
}

ge::Status FlowGraphManager::GenerateUniquePathStr(const FlowNodeDef &flow_node_def,
                                                   const std::vector<int32_t> &device_ids) {
  std::stringstream ss;
  ss << (flow_node_def.is_prompt ? "_prompt_" : "_decoder_") << std::to_string(cluster_id_) << "_";
  if (device_ids.empty()) {
    ss << flow_node_def.logical_device_index;
  } else {
    for (size_t i = 0U; i < device_ids.size(); ++i) {
      ss << device_ids[i];
      if (i != device_ids.size() - 1U) {
        ss << "_";
      }
    }
  }
  unique_path_str_ = ss.str();
  return ge::SUCCESS;
}
}  // namespace llm
