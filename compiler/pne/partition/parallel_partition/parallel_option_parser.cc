/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "parallel_option_parser.h"
#include <fstream>
#include "framework/common/debug/log.h"
#include "framework/common/types.h"
#include "framework/common/ge_types.h"
#include "graph/ge_context.h"
#include "common/checker.h"

namespace ge {
namespace {
constexpr int32_t kFileAuthority = 0440;
// defined for parallel option
constexpr char_t kGraphParallelOption[] = "graph_parallel_option";
constexpr char_t kPipelineParallelOption[] = "pipeline_parallel_option";
constexpr char_t kGraphParallelStrategy[] = "graph_parallel_strategy";  // option by auto
constexpr char_t kPipeStageNum[] = "pipe_stage_num";
constexpr char_t kTensorParallelSize[] = "tensor_parallel_size";
constexpr char_t kInterBatchFlowNum[] = "inter_batch_flow_num";
constexpr char_t kOptLevelO1[] = "O1";  // choose DP algorithm, default in semi-auto mode
constexpr char_t kOptLevelO2[] = "O2";  // choose ILP algorithm, default in auto mode
constexpr char_t kIsInShardGraphContext[] = "1";
constexpr bool kOptional = true;
constexpr bool kRequired = false;

struct GraphParallelOptionKeys {
  static constexpr const char_t *kOffloadOption = "optimizer_offload_option";
  static constexpr const char_t *KDataParallelOption = "data_parallel_option";
  static constexpr const char_t *kTensorParallelOption = "tensor_parallel_option";
  static constexpr const char_t *kTensorShardingOption = "tensor_sharding_option";
  static constexpr const char_t *kGlobalBatchSize = "global_batch_size";
  static constexpr const char_t *kInteractiveMode = "mode";
  static constexpr const char_t *kUserWorkDir = "work_dir";
  static constexpr const char_t *kAutoDeploy = "auto";     // option
  static constexpr const char_t *kOptLevel = "opt_level";  // option
};

constexpr const char_t *GraphParallelOptionKeys::kOffloadOption;
constexpr const char_t *GraphParallelOptionKeys::KDataParallelOption;
constexpr const char_t *GraphParallelOptionKeys::kTensorParallelOption;
constexpr const char_t *GraphParallelOptionKeys::kGlobalBatchSize;
constexpr const char_t *GraphParallelOptionKeys::kAutoDeploy;
constexpr const char_t *GraphParallelOptionKeys::kTensorShardingOption;

struct DataParallelOptionKeys {
  static constexpr const char_t *KOptionDataParallelSize = "data_parallel_size";
};

struct TensorParallelOptionKeys {
  static constexpr const char_t *KOptionOptimizerStateSharding = "optimizer_state_sharding";
  static constexpr const char_t *KOptionGradientSharding = "gradient_sharding";
  static constexpr const char_t *KOptionModelWeightSharding = "model_weight_sharding";
  static constexpr const char_t *KOptionModelWeightPrefetch = "model_weight_prefetch";
  static constexpr const char_t *KOptionModelWeightPrefetchBufferSize = "model_weight_prefetch_buffer_size";
};

struct OffloadOptionKeys {
  static constexpr const char_t *kOffloadPart = "offload";
  static constexpr const char_t *kOffloadPath = "offload_path";
};

struct InteractiveModeKeys {
  static constexpr const char_t kSearchStrategy[] = "search_strategy";
  static constexpr const char_t kSearchAndShardGraph[] = "search_and_shard_graph";
  static constexpr const char_t kLoadStrategy[] = "load_strategy";
  static constexpr const char_t kLoadShardedGraphAndRun[] = "load_sharded_graph_and_run";
  static constexpr const char_t kLoadAndEvalStrategy[] = "load_and_eval_strategy";
};

constexpr const char_t *DataParallelOptionKeys::KOptionDataParallelSize;
constexpr const char_t *TensorParallelOptionKeys::KOptionOptimizerStateSharding;
constexpr const char_t *TensorParallelOptionKeys::KOptionGradientSharding;
constexpr const char_t *TensorParallelOptionKeys::KOptionModelWeightSharding;
constexpr const char_t *TensorParallelOptionKeys::KOptionModelWeightPrefetch;
constexpr const char_t *TensorParallelOptionKeys::KOptionModelWeightPrefetchBufferSize;
constexpr const char_t *OffloadOptionKeys::kOffloadPart;
constexpr const char_t *OffloadOptionKeys::kOffloadPath;
constexpr const char_t InteractiveModeKeys::kSearchStrategy[];
constexpr const char_t InteractiveModeKeys::kSearchAndShardGraph[];
constexpr const char_t InteractiveModeKeys::kLoadStrategy[];
constexpr const char_t InteractiveModeKeys::kLoadShardedGraphAndRun[];
constexpr const char_t InteractiveModeKeys::kLoadAndEvalStrategy[];

void ReportJsonErrMsg(const std::string &file_name, const std::string &err_msg, const std::string &optional_info) {
  ErrorManager::GetInstance().ReportErrMessage(
      "E10032", {{"file_name", file_name}, {"reason", err_msg}, {"optional_info", optional_info}});
}

class JsonReader {
 public:
  JsonReader(const nlohmann::json &json, std::string file_name) : json_(json), file_name_(std::move(file_name)) {}
  template <typename T>
  void TryGet(const std::string &key, T &value) const {
    if (json_.contains(key)) {
      value = json_.at(key).template get<T>();
    }
  }
  template <typename T>
  void Get(const std::string &key, T &value) const {
    value = json_.at(key).template get<T>();
  }

  template <typename T>
  Status GetValue(const std::string &key, T &value, const bool is_optional, const std::string &optional_info) const {
    try {
      if (is_optional) {
        TryGet(key, value);
      } else {
        Get(key, value);
      }
    } catch (const nlohmann::json::exception &e) {
      GELOGE(FAILED, "Failed to get json, key = %s, exception:%s", key.c_str(), e.what());
      ReportJsonErrMsg(file_name_, e.what(), optional_info);
      return FAILED;
    }
    return SUCCESS;
  }

 private:
  const nlohmann::json &json_;
  const std::string file_name_;
};
}  // namespace

Status ParallelOptionParser::ReadOptionConfigFile() {
  std::string option_file;
  (void)GetContext().GetOption(GRAPH_PARALLEL_OPTION_PATH, option_file);
  std::string real_path = RealPath(option_file.c_str());
  GE_CHK_BOOL_RET_STATUS(!real_path.empty(), FAILED, "[Check][Path] for graph parallel path %s failed.",
                         option_file.c_str());

  std::ifstream ifs(real_path);
  GE_CHK_BOOL_RET_STATUS(ifs.is_open(), FAILED, "[Check][Path] for graph parallel path %s failed.",
                         option_file.c_str());
  ScopeGuard ifs_close([&ifs]() { ifs.close(); });
  try {
    ifs >> graph_parallel_option_json_;
  } catch (const std::exception &e) {
    GELOGE(PARAM_INVALID, "[Check][data]Invalid json file, file:%s,exception:%s", option_file.c_str(), e.what());
    ReportJsonErrMsg(real_path, e.what(), "");
    return PARAM_INVALID;
  }
  json_file_path_ = real_path;
  GELOGD("success to read graph parallel option file[%s]", option_file.c_str());
  return SUCCESS;
}

/**********************
{
  "GraphParallelOption":[
    {
        "pipeline_parallel_option":[
          "pipe_stage_num":10
          "schedule_opt_virtual_stage_num":20 // reserved
          "auto":true
          "GraphParallelStrategy":[ // user defined parallel strategy
              ......
          ]
        ]
    }
  ]
}
************************/
Status ParallelOptionParser::ParseFromOption() {
  ResetStatus();
  GE_CHK_STATUS_RET(ParseEngineParallelOption(graph_parallel_option_.engine_parallel_option),
                    "[Call][ParseEngineParallelOption] failed.");
  std::string enable_graph_parallel;
  std::string graph_parallel_option_path;
  constexpr char_t kGraphParallelEnable[] = "1";
  (void)GetContext().GetOption(ENABLE_GRAPH_PARALLEL, enable_graph_parallel);
  (void)GetContext().GetOption(GRAPH_PARALLEL_OPTION_PATH, graph_parallel_option_path);
  GELOGI("Parse graph parallel option to json, enable_flag[%s], path[%s].", enable_graph_parallel.c_str(),
         graph_parallel_option_path.c_str());
  if (enable_graph_parallel != kGraphParallelEnable) {
    GELOGD("Option string is empty, do not need parse.");
    return SUCCESS;
  }
  GE_ASSERT_TRUE(!graph_parallel_option_path.empty(), "[Check][GRAPH_PARALLEL_OPTION_PATH] invalid, path is empty");
  // read json file
  GE_ASSERT_SUCCESS(ReadOptionConfigFile(), "[Call][ReadOptionConfigFile] failed.");
  GE_ASSERT_SUCCESS(ParseFromJson(graph_parallel_option_path), "[Call][ParseFromJson] failed.");
  return SUCCESS;
}

Status ParallelOptionParser::IsOptionValid() const {
  if (graph_parallel_option_.auto_deploy) {
    GELOGD("Full auto deploy mode do not care other strategy option");
    return SUCCESS;
  }
  if (IsExpertPipeline() && NeedGraphParallelOptimize()) {
    GELOGE(FAILED, "[Check][Config]Invalid config, pipeline manual mode can not be used with other parallel strategy");
    REPORT_CALL_ERROR(
        "E19999", "[Check][Config]Invalid config, pipeline manual mode can not be used with other parallel strategy");
    return FAILED;
  }
  return SUCCESS;
}

Status ParallelOptionParser::ParseFromJson(const std::string &graph_parallel_option_path) {
  GE_ASSERT_TRUE(!graph_parallel_option_json_.is_null(), "[Check][Config]The message of config is not found in %s",
                 graph_parallel_option_path.c_str());
  // get graph parallel option json
  nlohmann::json graph_parallel_option_json;
  if (graph_parallel_option_json_.find(kGraphParallelOption) == graph_parallel_option_json_.end()) {
    GELOGD("Do not need graph parallel, can not find %s option.", kGraphParallelOption);
    return SUCCESS;
  }
  GE_ASSERT_SUCCESS(JsonReader(graph_parallel_option_json_, graph_parallel_option_path)
                        .GetValue(kGraphParallelOption, graph_parallel_option_json, kRequired,
                                  "Read key word [graph_parallel_option] failed"));
  GE_ASSERT_SUCCESS(ParseGraphParallelAdditionInfo(graph_parallel_option_path, graph_parallel_option_json),
                    "[Call][ParseGraphParallelAdditionInfo] failed, path[%s].", graph_parallel_option_path.c_str());
  nlohmann::json pipeline_parallel_option;
  // parser pipeline_parallel_option
  GE_ASSERT_SUCCESS(GetPipelineParallelOption(graph_parallel_option_json, pipeline_parallel_option),
                    "[Call][IsEnablePipelineParallel] failed, path[%s]", graph_parallel_option_path.c_str());
  if (GetPipelineParallelGraphOption().is_enabled) {
    GE_ASSERT_SUCCESS(ParsePipelineParallelOption(pipeline_parallel_option),
                      "[Call][ParsePipelineParallelOption] failed, path[%s].", graph_parallel_option_path.c_str());
  }

  // parser tensor_parallel_option
  nlohmann::json tensor_parallel_option;
  GE_ASSERT_SUCCESS(GetTensorParallelOption(graph_parallel_option_json, tensor_parallel_option),
                    "[Call][IsEnableTensorParallel] failed, path[%s]", graph_parallel_option_path.c_str());
  if (GetTensorParallelGraphOption().is_enabled) {
    GE_ASSERT_SUCCESS(ParseTensorParallelOption(tensor_parallel_option),
                      "[Call][ParseTensorParallelOption] failed, path[%s].", graph_parallel_option_path.c_str());
  }

  nlohmann::json data_parallel_option;
  GE_CHK_STATUS_RET(GetDataParallelOption(graph_parallel_option_json, data_parallel_option),
                    "[Call][GetDataParallelOption] failed, path[%s]", graph_parallel_option_path.c_str());
  if (graph_parallel_option_.data_parallel_option.is_enabled) {
    GE_CHK_STATUS_RET(ParseDataParallelOption(data_parallel_option, graph_parallel_option_.data_parallel_option),
                      "[Call][ParseDataParallelOption] failed, path[%s].", graph_parallel_option_path.c_str());
  }
  nlohmann::json tensor_sharding_option;
  GE_CHK_STATUS_RET(GetTensorShardingOption(graph_parallel_option_json, tensor_sharding_option),
                    "[Call][GetTensorShardingOption] failed, path[%s]", graph_parallel_option_path.c_str());
  if (graph_parallel_option_.tensor_sharding_option.is_enabled) {
    GE_CHK_STATUS_RET(ParseTensorShardingOption(tensor_sharding_option, graph_parallel_option_.tensor_sharding_option),
                      "[Call][ParseTensorShardingOption] failed, path[%s].", graph_parallel_option_path.c_str());
  }
  // parser offload option
  nlohmann::json offload_option;
  GE_CHK_STATUS_RET(GetOffloadOption(graph_parallel_option_json, offload_option),
                    "[Call][ParseOffloadOption] failed, path[%s]", graph_parallel_option_path.c_str());
  if (graph_parallel_option_.optimizer_offload_option.is_enabled) {
    GE_CHK_STATUS_RET(ParseOffloadOption(offload_option, graph_parallel_option_.optimizer_offload_option),
                      "[Call][ParseOffloadOption] failed, path[%s].", graph_parallel_option_path.c_str());
  }
  GE_CHK_STATUS_RET(IsOptionValid(), "[Check][Option] failed, option is invalid, path = %s",
                    graph_parallel_option_path.c_str());
  return SUCCESS;
}

Status ParallelOptionParser::GetPipelineParallelOption(const nlohmann::json &graph_parallel_option,
                                                       nlohmann::json &pipeline_parallel_option) {
  return GetParallelOption(graph_parallel_option, kPipelineParallelOption, pipeline_parallel_option,
                           graph_parallel_option_.pipeline_parallel_option.is_enabled);
}

/**************************************
  "graph_parallel_option":{
    ......
  }
**************************************/
Status ParallelOptionParser::ParseGraphParallelAdditionInfo(const std::string &option_path,
                                                            const nlohmann::json &graph_parallel_option) {
  graph_parallel_option_.opt_level = kOptLevelO2;
  JsonReader reader(graph_parallel_option, option_path);
  graph_parallel_option_.opt_level = kOptLevelO2;
  GE_ASSERT_SUCCESS(reader.GetValue(GraphParallelOptionKeys::kAutoDeploy, graph_parallel_option_.auto_deploy, kOptional,
                                    "Read key word: [auto] failed"));
  GE_ASSERT_SUCCESS(reader.GetValue(GraphParallelOptionKeys::kGlobalBatchSize, graph_parallel_option_.global_batch_size,
                                    kOptional, "Read key word: [global_batch_size] failed"));
  GE_ASSERT_SUCCESS(reader.GetValue(GraphParallelOptionKeys::kOptLevel, graph_parallel_option_.opt_level, kOptional,
                                    "Read key word: [opt_level] failed"));
  GE_ASSERT_SUCCESS(reader.GetValue(GraphParallelOptionKeys::kInteractiveMode, graph_parallel_option_.mode, kOptional,
                                    "Read key word: [mode] failed"));
  GE_ASSERT_SUCCESS(reader.GetValue(GraphParallelOptionKeys::kUserWorkDir, graph_parallel_option_.work_dir, kOptional,
                                    "Read key word: [work_dir] failed"));
  return SUCCESS;
}

/**************************************
  "pipeline_parallel_option":{
    "pipe_stage_num":10
    "schedule_opt_virtual_stage_num":20 // reserved
    "auto":true
    "GraphParallelStrategy":{ // user defined parallel strategy
        ......
    }
  }
**************************************/
Status ParallelOptionParser::ParsePipelineParallelOption(const nlohmann::json &pipeline_parallel_option) {
  JsonReader reader(pipeline_parallel_option, json_file_path_);
  GE_ASSERT_SUCCESS(reader.GetValue(kPipeStageNum, graph_parallel_option_.pipeline_parallel_option.pipe_stage_num,
                                    kRequired, "Read key word [pipe_stage_num] from pipeline_parallel_option failed"));
  GE_ASSERT_SUCCESS(reader.GetValue(GraphParallelOptionKeys::kAutoDeploy,
                                    graph_parallel_option_.pipeline_parallel_option.is_auto, kRequired,
                                    "Read key word [auto] from pipeline_parallel_option failed"));
  // if config not auto pipeline, it must has graph parallel strategy
  if (!graph_parallel_option_.pipeline_parallel_option.is_auto) {
    try {
      const auto &pipeline_parallel_strategy = pipeline_parallel_option[kGraphParallelStrategy];
      graph_parallel_option_.pipeline_parallel_option.pipeline_strategy = pipeline_parallel_strategy.dump();
    } catch (const nlohmann::json::exception &e) {
      GELOGE(FAILED, "[Check][data]Invalid json file, exception:%s", e.what());
      ReportJsonErrMsg(json_file_path_, e.what(),
                       "Read key word [graph_parallel_strategy] from pipeline_parallel_option failed");
      return FAILED;
    }
  }
  GELOGI("PipelineParallelOption: pipe_stage_num = %d, is_auto = %d",
         graph_parallel_option_.pipeline_parallel_option.pipe_stage_num,
         graph_parallel_option_.pipeline_parallel_option.is_auto);
  return SUCCESS;
}

void ParallelOptionParser::GetOptions(std::map<std::string, std::string> &options) const {
  std::string resource_config_path;
  (void)GetContext().GetOption(RESOURCE_CONFIG_PATH, resource_config_path);
  GELOGD("Get option %s(%s)", RESOURCE_CONFIG_PATH, resource_config_path.c_str());
  options.emplace(RESOURCE_CONFIG_PATH, resource_config_path);
  options.emplace(std::string(kPipeStageNum), std::to_string(GetPipelineParallelGraphOption().pipe_stage_num));
  options.emplace(std::string(kTensorParallelSize),
                  std::to_string(GetTensorParallelGraphOption().tensor_parallel_size));
  options.emplace(std::string(kInterBatchFlowNum), std::to_string(GetTensorParallelGraphOption().inter_batch_flow_num));
}

/**************************************
  "tensor_parallel_option":{
    "tensor_parallel_size":4
    "inter_batch_flow_num":2
    "auto":true
  }
**************************************/
Status ParallelOptionParser::ParseTensorParallelOption(const nlohmann::json &tensor_parallel_option) {
  JsonReader reader(tensor_parallel_option, json_file_path_);
  GE_ASSERT_SUCCESS(reader.GetValue(kTensorParallelSize,
                                    graph_parallel_option_.tensor_parallel_option.tensor_parallel_size, kOptional,
                                    "Read key word [tensor_parallel_size] from tensor_parallel_option failed"));
  GE_ASSERT_SUCCESS(reader.GetValue(kInterBatchFlowNum,
                                    graph_parallel_option_.tensor_parallel_option.inter_batch_flow_num, kOptional,
                                    "Read key word [inter_batch_flow_num] from tensor_parallel_option failed"));
  GE_ASSERT_SUCCESS(reader.GetValue(GraphParallelOptionKeys::kAutoDeploy,
                                    graph_parallel_option_.tensor_parallel_option.is_auto, kOptional,
                                    "Read key word [auto] from tensor_parallel_option failed"));
  GELOGI("Got TensorParallelOption: tensor_parallel_size = %d, inter_batch_flow_num = %d, is_auto = %d",
         graph_parallel_option_.tensor_parallel_option.tensor_parallel_size,
         graph_parallel_option_.tensor_parallel_option.inter_batch_flow_num,
         graph_parallel_option_.tensor_parallel_option.is_auto);
  return SUCCESS;
}

Status ParallelOptionParser::ParseTensorShardingOption(const nlohmann::json &option_json,
                                                       TensorShardingOption &tensor_sharding_option) const {
  JsonReader reader(option_json, json_file_path_);
  GE_ASSERT_SUCCESS(reader.GetValue(TensorParallelOptionKeys::KOptionGradientSharding,
                                    tensor_sharding_option.gradient_sharding, kOptional,
                                    "Read key word [gradient_sharding] from tensor_sharding_option failed"));
  GE_ASSERT_SUCCESS(reader.GetValue(TensorParallelOptionKeys::KOptionModelWeightSharding,
                                    tensor_sharding_option.model_weight_sharding, kOptional,
                                    "Read key word [model_weight_sharding] from tensor_sharding_option failed"));
  GE_ASSERT_SUCCESS(reader.GetValue(TensorParallelOptionKeys::KOptionModelWeightPrefetch,
                                    tensor_sharding_option.model_weight_prefetch, kOptional,
                                    "Read key word [model_weight_prefetch] from tensor_sharding_option failed"));
  GE_ASSERT_SUCCESS(reader.GetValue(TensorParallelOptionKeys::KOptionOptimizerStateSharding,
                                    tensor_sharding_option.optimizer_state_sharding, kOptional,
                                    "Read key word [optimizer_state_sharding] from tensor_sharding_option failed"));
  GE_ASSERT_SUCCESS(
      reader.GetValue(TensorParallelOptionKeys::KOptionModelWeightPrefetchBufferSize,
                      tensor_sharding_option.model_weight_prefetch_buffer_size, kOptional,
                      "Read key word [model_weight_prefetch_buffer_size] from tensor_sharding_option failed"));
  GELOGI(
      "Got TensorShardingOption: optimizer_state_sharding = %d, gradient_sharding = %d, "
      "model_weight_sharding = %d, model_weight_prefetch = %d, model_weight_prefetch_buffer_size = %u",
      tensor_sharding_option.optimizer_state_sharding, tensor_sharding_option.gradient_sharding,
      tensor_sharding_option.model_weight_sharding, tensor_sharding_option.model_weight_prefetch,
      tensor_sharding_option.model_weight_prefetch_buffer_size);
  return SUCCESS;
}

/**************************************
  "data_parallel_option":{
    "data_parallel_size":4,
    "optimizer_state_sharding": true,
    "gradient_sharding":true,
    "model_weight_sharding": true,
    "model_weight_prefetch": true,
    "model_weight_prefetch_buffer_size": 50
  }
**************************************/
Status ParallelOptionParser::ParseDataParallelOption(const nlohmann::json &option_json,
                                                     DataParallelOption &data_parallel_option) const {
  JsonReader reader(option_json, json_file_path_);
  GE_ASSERT_SUCCESS(reader.GetValue(GraphParallelOptionKeys::kAutoDeploy, data_parallel_option.is_auto, kOptional,
                                    "Read key word [auto] from data_parallel_option failed"));
  GE_ASSERT_SUCCESS(reader.GetValue(DataParallelOptionKeys::KOptionDataParallelSize,
                                    data_parallel_option.data_parallel_size, kOptional,
                                    "Read key word [data_parallel_size] from data_parallel_option failed"));
  GE_ASSERT_SUCCESS(reader.GetValue(TensorParallelOptionKeys::KOptionGradientSharding,
                                    data_parallel_option.gradient_sharding, kOptional,
                                    "Read key word [gradient_sharding] from data_parallel_option failed"));
  GE_ASSERT_SUCCESS(reader.GetValue(TensorParallelOptionKeys::KOptionModelWeightSharding,
                                    data_parallel_option.model_weight_sharding, kOptional,
                                    "Read key word [model_weight_sharding] from data_parallel_option failed"));
  GE_ASSERT_SUCCESS(reader.GetValue(TensorParallelOptionKeys::KOptionModelWeightPrefetch,
                                    data_parallel_option.model_weight_prefetch, kOptional,
                                    "Read key word [model_weight_prefetch] from data_parallel_option failed"));
  GE_ASSERT_SUCCESS(reader.GetValue(TensorParallelOptionKeys::KOptionOptimizerStateSharding,
                                    data_parallel_option.optimizer_state_sharding, kOptional,
                                    "Read key word [optimizer_state_sharding] from data_parallel_option failed"));
  GE_ASSERT_SUCCESS(
      reader.GetValue(TensorParallelOptionKeys::KOptionModelWeightPrefetchBufferSize,
                      data_parallel_option.model_weight_prefetch_buffer_size, kOptional,
                      "Read key word [model_weight_prefetch_buffer_size] from data_parallel_option failed"));
  GELOGI(
      "Got DataParallelOption: data_parallel_size = %d, optimizer_state_sharding = %d, gradient_sharding = %d, "
      "model_weight_sharding = %d, model_weight_prefetch = %d, model_weight_prefetch_buffer_size = %u",
      data_parallel_option.data_parallel_size, data_parallel_option.optimizer_state_sharding,
      data_parallel_option.gradient_sharding, data_parallel_option.model_weight_sharding,
      data_parallel_option.model_weight_prefetch, data_parallel_option.model_weight_prefetch_buffer_size);
  return SUCCESS;
}

/**************************************
  "offload_option":{
    "offload":cpu,      // cpu or NVME, NVME is reserved
    "offload_path": "", // NVME path, reserved
  }
**************************************/
Status ParallelOptionParser::ParseOffloadOption(const nlohmann::json &option_json,
                                                OptimizerOffloadGraphOption &offload_parallel_option) {
  JsonReader reader(option_json, json_file_path_);
  GE_ASSERT_SUCCESS(reader.GetValue(OffloadOptionKeys::kOffloadPart, offload_parallel_option.offload, kRequired,
                                    "Read key word [offload] from offload_parallel_option failed"));
  GE_ASSERT_SUCCESS(reader.GetValue(OffloadOptionKeys::kOffloadPath, offload_parallel_option.offload_path, kOptional,
                                    "Read key word [offload_path] from offload_parallel_option failed"));
  auto &offload = offload_parallel_option.offload;
  std::transform(offload.begin(), offload.end(), offload.begin(), [](uint8_t c) { return std::toupper(c); });
  static const std::set<std::string> valid_offload_part{"CPU", "NVME"};
  const auto found_valid = valid_offload_part.find(offload);
  GE_ASSERT_TRUE(found_valid != valid_offload_part.cend(),
                 "[Check][OffloadOption] failed, offload = [%s], offload_path = [%s]", offload.c_str(),
                 offload_parallel_option.offload_path.c_str());
  // NVME is reserved
  offload_parallel_option.is_enabled = offload_parallel_option.offload == "CPU";
  GELOGI("Got OptimizerOffloadGraphOption: offload = %s, offload_path = %s, is_enabled = %d.",
         offload_parallel_option.offload.c_str(), offload_parallel_option.offload_path.c_str(),
         offload_parallel_option.is_enabled);
  return SUCCESS;
}

Status ParallelOptionParser::GetParallelOption(const ascend_nlohmann::json &graph_parallel_option,
                                               const std::string &option_name, ascend_nlohmann::json &option_json,
                                               bool &is_enabled) const {
  const auto &it = graph_parallel_option.find(option_name);
  if (it != graph_parallel_option.cend()) {
    std::stringstream ss;
    ss << "Read key word:[" << option_name << "] from json";
    GE_ASSERT_SUCCESS(
        JsonReader(graph_parallel_option, json_file_path_).GetValue(option_name, option_json, kOptional, ss.str()));
    is_enabled = true;
  }
  return SUCCESS;
}

Status ParallelOptionParser::GetTensorParallelOption(const nlohmann::json &graph_parallel_option,
                                                     nlohmann::json &tensor_parallel_option) {
  return GetParallelOption(graph_parallel_option, GraphParallelOptionKeys::kTensorParallelOption,
                           tensor_parallel_option, graph_parallel_option_.tensor_parallel_option.is_enabled);
}

Status ParallelOptionParser::GetDataParallelOption(const ascend_nlohmann::json &graph_parallel_option,
                                                   ascend_nlohmann::json &data_parallel_option) {
  return GetParallelOption(graph_parallel_option, GraphParallelOptionKeys::KDataParallelOption, data_parallel_option,
                           graph_parallel_option_.data_parallel_option.is_enabled);
}

Status ParallelOptionParser::GetTensorShardingOption(const ascend_nlohmann::json &graph_parallel_option,
                                                     ascend_nlohmann::json &tensor_sharding_option) {
  return GetParallelOption(graph_parallel_option, GraphParallelOptionKeys::kTensorShardingOption,
                           tensor_sharding_option, graph_parallel_option_.tensor_sharding_option.is_enabled);
}

Status ParallelOptionParser::GetOffloadOption(const nlohmann::json &graph_parallel_option,
                                              nlohmann::json &offload_parallel_option) {
  return GetParallelOption(graph_parallel_option, GraphParallelOptionKeys::kOffloadOption, offload_parallel_option,
                           graph_parallel_option_.optimizer_offload_option.is_enabled);
}

void ParallelOptionParser::ResetStatus() {
  graph_parallel_option_ = GraphParallelOption{};
}

bool ParallelOptionParser::IsAutoDeploy() const {
  return graph_parallel_option_.auto_deploy;
}

bool ParallelOptionParser::IsSemiAutoDeploy() const {
  return (!graph_parallel_option_.auto_deploy) &&
         (graph_parallel_option_.tensor_parallel_option.is_enabled ||
          graph_parallel_option_.data_parallel_option.is_enabled ||
          graph_parallel_option_.optimizer_offload_option.is_enabled || IsAutoPipeline());
}

bool ParallelOptionParser::IsGraphParallelEnabled() const {
  return IsAutoDeploy() || IsSemiAutoDeploy();
}

Status ParallelOptionParser::ParseEngineParallelOption(EngineParallelOption &engine_parallel_option) {
  std::string is_enable;
  std::string config_path;
  (void)GetContext().GetOption(OPTION_EXEC_ENABLE_ENGINE_PARALLEL, is_enable);
  (void)GetContext().GetOption(OPTION_EXEC_ENGINE_PARALLEL_CONFIG_PATH, engine_parallel_option.config_path);
  if (is_enable.empty() || (is_enable != "1")) {
    GELOGI("engine parallel is not enabled");
    return SUCCESS;
  }
  engine_parallel_option.is_enabled = true;
  if (engine_parallel_option.config_path.empty()) {
    engine_parallel_option.is_auto = true;
  }
  GELOGI("EngineParallelOption: auto:[%d], config path:[%s].", engine_parallel_option.is_auto,
         engine_parallel_option.config_path.c_str());
  return SUCCESS;
}

bool ParallelOptionParser::NeedGraphParallelOptimize() const {
  return graph_parallel_option_.optimizer_offload_option.is_enabled ||
         graph_parallel_option_.tensor_parallel_option.is_enabled ||
         graph_parallel_option_.data_parallel_option.is_enabled;
}

bool ParallelOptionParser::IsAutoPipeline() const {
  return graph_parallel_option_.pipeline_parallel_option.is_enabled &&
         graph_parallel_option_.pipeline_parallel_option.is_auto;
}

bool ParallelOptionParser::IsExpertPipeline() const {
  return graph_parallel_option_.pipeline_parallel_option.is_enabled &&
         (!graph_parallel_option_.pipeline_parallel_option.is_auto);
}

bool ParallelOptionParser::IsTargetGraphStrategy() const {
  std::string is_in_shard_graph;
  (void)GetContext().GetOption(OPTION_EXEC_IS_IN_SHARD_GRAPH, is_in_shard_graph);
  return (is_in_shard_graph == kIsInShardGraphContext) &&
         ((graph_parallel_option_.mode == InteractiveModeKeys::kSearchStrategy) ||
          (graph_parallel_option_.mode == InteractiveModeKeys::kLoadAndEvalStrategy));
}

bool ParallelOptionParser::IsTargetShardedGraph() const {
  std::string is_in_shard_graph;
  (void)GetContext().GetOption(OPTION_EXEC_IS_IN_SHARD_GRAPH, is_in_shard_graph);
  return (is_in_shard_graph == kIsInShardGraphContext) &&
         ((graph_parallel_option_.mode == InteractiveModeKeys::kLoadStrategy) ||
          (graph_parallel_option_.mode == InteractiveModeKeys::kSearchAndShardGraph) ||
          (graph_parallel_option_.mode.empty()));
}

bool ParallelOptionParser::IsLoadShardedGraphMode() const {
  return (graph_parallel_option_.mode == InteractiveModeKeys::kLoadShardedGraphAndRun);
}
}  // namespace ge
