/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "parallel_strategy_parser.h"
#include <regex>
#include "framework/common/debug/log.h"

namespace ge {
namespace {
// defined for pipe stages
const char_t *const kPipeStages = "pipe_stages";
const char_t *const kStageName = "stage_name";
const char_t *const kStageOrder = "stage_order";
const char_t *const kMappingLogicDevice = "mapping_device";
const char_t *const kPipeStageNum = "pipe_stage_num";
constexpr int32_t kInvalidDevId = -1;
}  // namespace
Status ParallelPipelineStrategyParser::ParsePipeStages(const std::string &strategy_str,
                                                       const nlohmann::json &pipe_stages) {
  if (!pipe_stages.is_array()) {
    GELOGE(FAILED, "[Check][Config]The message of config is not array in %s", strategy_str.c_str());
    REPORT_CALL_ERROR("E19999", "[Check][Config]The message of config is not array in %s", strategy_str.c_str());
    return FAILED;
  }
  for (const auto &pipe_stage : pipe_stages) {
    std::string stage_name;
    int32_t stage_order;
    std::string mapping_dev;
    try {
      stage_name = pipe_stage[kStageName];
      stage_order = pipe_stage[kStageOrder];
      mapping_dev = pipe_stage[kMappingLogicDevice];
    } catch (const nlohmann::json::exception &e) {
      GELOGE(FAILED, "[Config][Json]Invalid json config, data:%s,exception:%s", strategy_str.c_str(), e.what());
      REPORT_CALL_ERROR("E19999", "[Config][Json]Invalid json config, data:%s,exception:%s", strategy_str.c_str(),
                        e.what());
      return FAILED;
    }
    const auto normalized = StringUtils::ReplaceAll(mapping_dev, " ", "");
    std::regex remove_brackets(R"(\[?([0-9:,]+)\]?)");
    std::smatch match_result;
    GE_CHK_BOOL_RET_STATUS((!normalized.empty()) && std::regex_match(normalized, match_result, remove_brackets),
                           PARAM_INVALID, "Invalid logical_device_id: %s", mapping_dev.c_str());
    stage_names_2_logic_devs_.emplace(stage_name, std::pair<std::string, int32_t>{mapping_dev, stage_order});
  }
  return SUCCESS;
}

/*************************
 * etc.
"GraphParallelStrategy": {
  "micro_num":1,
  "pipe_stage_num":10,
  "pipe_stages":{
    "stage_name":"1",
    "stage_order":1,
    "mapping_device":"0:0:0",
  },{
    "stage_name":"2",
    "stage_order":1,
    "mapping_device":"0:0:1",
  }
}
*************************/
Status ParallelPipelineStrategyParser::ParseGraphParallelStrategy() {
  GELOGI("Parse graph parallel strategy.");
  nlohmann::json parallel_pipeline_strategy;
  try {
    parallel_pipeline_strategy = nlohmann::json::parse(strategy_str_);
  } catch (const nlohmann::json::exception &e) {
    GELOGE(FAILED, "[Check][data]Invalid json file, data:%s,exception:%s", strategy_str_.c_str(), e.what());
    REPORT_CALL_ERROR("E19999", "Invalid json data, data:%s,exception:%s", strategy_str_.c_str(), e.what());
    return FAILED;
  }
  // get json
  if (parallel_pipeline_strategy.is_null()) {
    GELOGE(FAILED, "[Check][Config]The message of config is not found in strategy json");
    return FAILED;
  }
  const auto pipe_stage_num_iter = parallel_pipeline_strategy.find(kPipeStageNum);
  if (pipe_stage_num_iter != parallel_pipeline_strategy.end()) {
    try {
      pipe_stage_num_ = parallel_pipeline_strategy[kPipeStageNum];
    } catch (const nlohmann::json::exception &e) {
      GELOGE(FAILED, "[Check][data]Invalid json file, data:%s,exception:%s", strategy_str_.c_str(), e.what());
      REPORT_CALL_ERROR("E19999", "Invalid json data, data:%s,exception:%s", strategy_str_.c_str(), e.what());
      return FAILED;
    }
  }
  nlohmann::json pipe_stage_list;
  try {
    pipe_stage_list = parallel_pipeline_strategy[kPipeStages];
  } catch (const nlohmann::json::exception &e) {
    GELOGE(FAILED, "[Config][Json]Invalid json config, data:%s,exception:%s", strategy_str_.c_str(), e.what());
    REPORT_CALL_ERROR("E19999", "[Config][Json]Invalid json config, data:%s,exception:%s", strategy_str_.c_str(),
                      e.what());
    return FAILED;
  }
  return ParsePipeStages(strategy_str_, pipe_stage_list);
}

int32_t ParallelPipelineStrategyParser::GetPipeStagesNum() const {
  return pipe_stage_num_;
}

std::string ParallelPipelineStrategyParser::GetLogicDevIdByStageName(const std::string &stage_name) const {
  const auto &dev_iter = stage_names_2_logic_devs_.find(stage_name);
  if (dev_iter == stage_names_2_logic_devs_.end()) {
    return "";
  }
  return dev_iter->second.first;
}

int32_t ParallelPipelineStrategyParser::GetStageOrderByStageName(const std::string &stage_name) const {
  const auto &dev_iter = stage_names_2_logic_devs_.find(stage_name);
  if (dev_iter == stage_names_2_logic_devs_.end()) {
    return kInvalidDevId;
  }
  return dev_iter->second.second;
}
}  // namespace ge
