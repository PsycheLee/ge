/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <fstream>
#include "graph/utils/graph_utils_ex.h"
#include "graph/utils/op_type_utils.h"
#include "register/graph_optimizer/fusion_common/graph_pass_util.h"
#include "graph/ge_context.h"
#include "common/util.h"
#include "common/types.h"
#include "nlohmann/json.hpp"
#include "fusion_utils.h"

namespace ge {
namespace fusion {
namespace {
constexpr char_t const *kGraphFusionKey = "GraphFusion";
constexpr char_t const *kSwitchKey = "Switch";
constexpr char_t const *kSwitchOn = "on";
constexpr char_t const *kSwitchOff = "off";

std::string SwitchToString(const std::map<string, bool> &pass_name_2_switches) {
  std::stringstream ss;
  for (const auto &pass_name_2_switch : pass_name_2_switches) {
    ss << "[" << pass_name_2_switch.first << ",";
    std::string switch_str = pass_name_2_switch.second ? kSwitchOn : kSwitchOff;
    ss << switch_str << "]";
  }
  return ss.str();
}

Status ReadJsonFile(const std::string &file_real_path, nlohmann::json &json_obj) {
  std::ifstream file_stream(file_real_path);
  GE_MAKE_GUARD(file_guard, [&file_stream]() { file_stream.close(); });
  try {
    GE_WARN_ASSERT(file_stream.is_open(), "Failed to open json file[%s], File is already opened",
                   file_real_path.c_str());
    file_stream >> json_obj;
  } catch (const std::exception &e) {
    GELOGW("Failed to read json file[%s], err msg: %s", file_real_path.c_str(), e.what());
    return FAILED;
  }
  // check whether write file error.
  GE_CHK_BOOL_RET_STATUS(file_stream.good(), FAILED, "Failed to read json file[%s], error msg = %s",
                         file_real_path.c_str(), strerror(errno));
  GELOGD("Read json file[%s] success", file_real_path.c_str());
  return SUCCESS;
}

Status GetKeyAndValueFromJson(const std::string &line, const string &custom_fusion_config_json_file,
                                                    std::string &key, std::string &value){
  size_t pos_of_equal = line.find(":");
  if (pos_of_equal == std::string::npos) {
    GELOGE(GRAPH_FAILED, "[GraphOpt][Init][CheckCfgFileFormat] File [%s], The content of [%s] delimiter must be colon.",
                    custom_fusion_config_json_file.c_str(), line.c_str());
    return FAILED;
  }
  key = line.substr(0, pos_of_equal);
  value = line.substr(pos_of_equal + 1);
  key = StringUtils::Trim(key);
  value = StringUtils::Trim(value);
  if (value != kSwitchOn && value != kSwitchOff) {
    GELOGE(GRAPH_FAILED, "[GraphOpt][FusionConfig][CheckCfgFileFormat] File [%s], The pass switch value: [%s] is not on or off.",
                    custom_fusion_config_json_file.c_str(), value.c_str());
    std::ostringstream oss;
    oss << "The switch value of pass " << key;
    oss << " must be on or off, instead of " << value << "";
    return FAILED;
  }
  return SUCCESS;
}

Status LoadOldFormatFusionSwitchFile(const string &custom_fusion_config_json_file,
                                                         std::map<std::string, bool> &fusion_switch_map) {
  std::cout<<"Entering LoadOldFormatFusionSwitchFile"<<std::endl;
  std::ifstream ifs(custom_fusion_config_json_file);
  if (!ifs.is_open()) {
    GELOGD("[GraphOpt][Init][CheckCfgFileFormat] The file [%s] does not exist or has been opened.",
                    custom_fusion_config_json_file.c_str());
  }

  std::string line;
  while (std::getline(ifs, line)) {
    if (line.empty()) {
      continue;
    }

    std::string key;
    std::string value;
    Status ret = GetKeyAndValueFromJson(line, custom_fusion_config_json_file, key, value);
    if (ret != SUCCESS) {
      ifs.close();
      return ret;
    }

    if (!key.empty()) {
      if (value != kSwitchOn && value != kSwitchOff) {
        std::cout<<"Pass switch["<<key.c_str()<<", "<<value.c_str()<<"] is not correct."<<std::endl;
        GELOGE(GRAPH_FAILED, "[GraphOpt][FusionConfig][LdOldFmtFusSwtFile] Pass switch[%s, %s] is not correct.",
                        key.c_str(), value.c_str());
        ifs.close();
        return FAILED;
      }
      const std::map<std::string, bool>::const_iterator iter_switch = fusion_switch_map.find(key);
      if (iter_switch != fusion_switch_map.end()) {
        GELOGE(GRAPH_FAILED, "[GraphOpt][FusionConfig][LdOldFmtFusSwtFile] Pass[%s] is repetitive, please check it.",
                        key.c_str());
        ifs.close();
        return FAILED;
      }
      std::cout<<"key: "<<key<<" "<<"value: "<<value<<std::endl;
      fusion_switch_map.emplace(key, value == kSwitchOn);
    }
  }
  ifs.close();
  std::cout<<"LoadOldFormatFusionSwitchFile SUCCESS"<<std::endl;
  return SUCCESS;
}

void CollectFusionSwitchMap(const nlohmann::json &fusion_switch_config_json,
                            std::map<std::string, bool> &fusion_switch_map) {
  std::cout<<"Entering CollectFusionSwitchMap"<<std::endl;
  if (fusion_switch_config_json == nullptr ||
      fusion_switch_config_json.find(kSwitchKey) == fusion_switch_config_json.end() ||
      fusion_switch_config_json[kSwitchKey].find(kGraphFusionKey) == fusion_switch_config_json[kSwitchKey].end()) {
    return;
  }
  if (!fusion_switch_config_json[kSwitchKey][kGraphFusionKey].is_object()) {
    GELOGW("The third level of json file should be object.");
    return;
  }
  for (auto &item_json : fusion_switch_config_json[kSwitchKey][kGraphFusionKey].items()) {
    string key_inner = item_json.key();
    string value_inner = item_json.value();
    std::cout<<"key: "<<key_inner<<" "<<"value: "<<value_inner<<std::endl;
    if (!key_inner.empty()) {
      fusion_switch_map.emplace(key_inner, value_inner == kSwitchOn);
      std::cout<<" not empty!!!!!!"<<std::endl;
    }
  }
}

Status ParseBuiltInFusionSwitchFile(const string &fusion_switch_json_file, std::map<string, bool> &pass_name_2_switch) {
  std::cout<<"Entering ParseBuiltInFusionSwitchFile"<<std::endl;
  nlohmann::json fusion_config_json;
  GE_WARN_ASSERT(ReadJsonFile(fusion_switch_json_file, fusion_config_json) == SUCCESS,
                 "Failed to read json from file %s.", fusion_switch_json_file.c_str());

  if (fusion_config_json != nullptr && !fusion_config_json.is_object()) {
    GELOGE(GRAPH_FAILED, "[GraphOpt][Init][CheckCfgFileFormat] Top level of fusion config file should be object.");
    return FAILED;
  }
  // no need check json format, it was check in fe init stage
  CollectFusionSwitchMap(fusion_config_json, pass_name_2_switch);
  return SUCCESS;
}

Status VerifyAndParseCustomFusionSwitchFile(const string &custom_fusion_switch_file_path, std::map<string, bool> &pass_name_2_switches) {
  std::cout<<"Entering VerifyAndParseCustomFusionSwitchFile"<<std::endl;
  nlohmann::json custom_fusion_config_json;
  //旧格式
  if (ReadJsonFile(custom_fusion_switch_file_path, custom_fusion_config_json) != SUCCESS) {
    if (LoadOldFormatFusionSwitchFile(custom_fusion_switch_file_path, pass_name_2_switches) != SUCCESS) {
      std::cout<<"Failed to read this file by old format."<<std::endl;
      GELOGE(GRAPH_FAILED, "[GraphOpt][Init][CheckCfgFileFormat] Failed to read this file[%s] by old format.",
            custom_fusion_switch_file_path.c_str());
      return FAILED;
    }

  } else {
    if (custom_fusion_config_json != nullptr && !custom_fusion_config_json.is_object()) {
      std::cout<<"[VerifyAndParseCustomFusionSwitchFile] Top level of fusion config file should be object."<<std::endl;
      GELOGE(GRAPH_FAILED, "[GraphOpt][Init][CheckCfgFileFormat] Top level of fusion config file should be object.");
      return FAILED;
    }
    CollectFusionSwitchMap(custom_fusion_config_json, pass_name_2_switches);
  }
  return SUCCESS;
}

std::vector<NodePtr> ToNodePtrs(const std::vector<GNode> &nodes) {
  std::vector<NodePtr> node_ptrs;
  for (const auto &node : nodes) {
    node_ptrs.emplace_back(NodeAdapter::GNode2Node(node));
  }
  return node_ptrs;
}
}  // namespace
std::unordered_map<ComputeGraphPtr, CycleDetectorSharedPtr> FusionUtils::graph_2_cycle_detectors_;
Status FusionUtils::MarkPassNameOnReplacementNodes(const std::unique_ptr<Graph> &replacement,
                                                   const std::unique_ptr<SubgraphBoundary> &subgraph,
                                                   const std::string &pass_name) {
  const auto replacement_graph = GraphUtilsEx::GetComputeGraph(*replacement);
  InnerSubgraphBoundary inner_boundary;
  std::string boundary_invalid_reason;
  GE_ASSERT_SUCCESS(inner_boundary.Init(*subgraph, boundary_invalid_reason), boundary_invalid_reason.c_str());
  for (const auto &node : replacement_graph->GetAllNodes()) {
    GE_ASSERT_SUCCESS(
        fe::GraphPassUtil::StoreAndUpdataOriginFusionPassName(node->GetOpDesc(), inner_boundary.GetNodes(), pass_name));
  }
  return SUCCESS;
}

std::string FusionUtils::ToString(const std::unique_ptr<Graph> &graph) {
  std::stringstream ss;
  auto compute_grpah = GraphUtilsEx::GetComputeGraph(*graph);
  ss << "[";
  for (const auto &node : compute_grpah->GetDirectNode()) {
    if (OpTypeUtils::IsDataNode(node->GetType()) || OpTypeUtils::IsGraphOutputNode(node->GetType())) {
      continue;
    }
    ss << "{" << node->GetTypePtr() << "}";
  }
  ss << "]";
  return ss.str();
}
std::string GetAscendOppPath() {
  char *ascend_opp_path_ptr = std::getenv("ASCEND_OPP_PATH");
  std::cout<<"[GetAscendOppPath] ascend_opp_path_ptr: "<<ascend_opp_path_ptr<<std::endl;
  std::string ascend_opp_path = "";
  if (ascend_opp_path_ptr != nullptr) {
    ascend_opp_path = RealPath(ascend_opp_path_ptr);
    std::cout<<"[GetAscendOppPath] ascend_opp_path: "<<ascend_opp_path<<std::endl;
  }
  return ascend_opp_path;
}

std::string FusionUtils::GetFusionSwitchFileFromOption() {
  std::string fusion_switch_file_path;
  ge::graphStatus status = GetContext().GetOption(FUSION_SWITCH_FILE, fusion_switch_file_path);
  if (status != ge::GRAPH_SUCCESS) {
    GELOGD("Cannot get option value [%s].", FUSION_SWITCH_FILE.c_str());
    return "";
  }
  GELOGD("The [%s] in ge context is %s.", FUSION_SWITCH_FILE.c_str(), fusion_switch_file_path.c_str());
  return fusion_switch_file_path;
}

std::string CheckAndGetFileRealPath(const std::string &file_path) {
  std::cout<<"Enter CheckAndGetFileRealPath: "<<file_path<<std::endl;
  if (file_path.empty()) {
    GELOGD("Fusion switch file path of %s is empty", file_path.c_str());
    std::cout<<"Fusion switch file path is empty"<<std::endl;
  }
  const auto file_real_path = RealPath(file_path.c_str());
  if (file_real_path.empty()) {
    GELOGD("Fusion switch config real path of %s is empty", file_path.c_str());
    std::cout<<"Fusion switch config real path is empty"<<std::endl;
  }
  GELOGD("Fusion switch config real path is %s", file_real_path.c_str());
  std::cout<<"Fusion switch config real path is: "<<file_real_path<<std::endl;
  return file_real_path;
}

std::map<string, bool> FusionUtils::ParseFusionSwitch() {
  std::cout<<"Entering ParseFusionSwitch()"<<std::endl;
  const auto custom_fusion_switch_file_path = GetFusionSwitchFileFromOption();
  std::cout<<"custom_fusion_switch_file_path： "<<custom_fusion_switch_file_path<<std::endl;
  const auto custom_fusion_switch_real_path = CheckAndGetFileRealPath(custom_fusion_switch_file_path.c_str());

  //读取内置配置文件路径
  const auto built_in_fusion_switch_file_path =
          GetAscendOppPath() + "/lib64/plugin/opskernel/fusion_pass/config/fusion_config.json";
  std::cout<<"built_in_fusion_switch_file_path： "<<built_in_fusion_switch_file_path<<std::endl;
  const auto built_in_fusion_switch_real_path = CheckAndGetFileRealPath(built_in_fusion_switch_file_path.c_str());

  std::cout<<"built_in_fusion_switch_real_path： "<<built_in_fusion_switch_real_path<<std::endl;
  std::cout<<"custom_fusion_switch_real_path： "<<custom_fusion_switch_real_path<<std::endl;

  std::map<string, bool> pass_name_2_switches;
  // 用户自定义的配置文件可能存在一种较老的配置格式
  GE_WARN_ASSERT(VerifyAndParseCustomFusionSwitchFile(custom_fusion_switch_real_path, pass_name_2_switches) == SUCCESS);
  //内置配置文件的解析不考虑老的格式
  GE_WARN_ASSERT(ParseBuiltInFusionSwitchFile(built_in_fusion_switch_real_path, pass_name_2_switches) == SUCCESS);
  GELOGD("[FusionSwitch] is %s", SwitchToString(pass_name_2_switches).c_str());
  return pass_name_2_switches;
}

void FusionUtils::ResetCycleDetectors() {
  graph_2_cycle_detectors_.clear();
}

CycleDetectorSharedPtr FusionUtils::GetOrCreateCycleDetector(const ComputeGraphPtr &curr_graph) {
  auto iter = graph_2_cycle_detectors_.find(curr_graph);
  if (iter != graph_2_cycle_detectors_.end()) {
    return iter->second;
  }
  GE_ASSERT_SUCCESS(curr_graph->TopologicalSorting());
  auto detector = GraphUtils::CreateSharedCycleDetector(curr_graph);
  graph_2_cycle_detectors_[curr_graph] = detector;
  return detector;
}

bool FusionUtils::WillCauseCycleIfFuse(const std::unique_ptr<MatchResult> &match_result) {
  const auto matched_nodes = ToNodePtrs(match_result->GetMatchedNodes());
  if (matched_nodes.empty()) {
    return false;
  }

  const auto owner_graph = (*matched_nodes.begin())->GetOwnerComputeGraph();
  GE_ASSERT_NOTNULL(owner_graph);
  auto detector = GetOrCreateCycleDetector(owner_graph);
  GE_ASSERT_NOTNULL(detector);
  if (detector->HasDetectedCycle({matched_nodes})) {
    return true;
  }
  return false;
}

Status FusionUtils::UpdateToCycleDetector(const ComputeGraphPtr &curr_graph,
                                          const std::unique_ptr<MatchResult> &match_result,
                                          const unique_ptr<Graph> &replacement) {
  (void)match_result;
  auto replacement_graph = GraphUtilsEx::GetComputeGraph(*replacement);
  std::vector<NodePtr> replacement_nodes;
  for (const auto &node : replacement_graph->GetDirectNode()) {
    if (OpTypeUtils::IsDataNode(node->GetTypePtr()) || (strcmp(node->GetTypePtr(), NETOUTPUT) == 0)) {
      continue;
    }
    replacement_nodes.emplace_back(node);
  }

  auto detector = GetOrCreateCycleDetector(curr_graph);
  GE_ASSERT_NOTNULL(detector);
  detector->Update(curr_graph, replacement_nodes);
  return SUCCESS;
}

void FusionUtils::RecordFusionStatistic(const uint64_t session_id, const std::string graph_id, const std::string pass_name,
  const int match_times, const int effect_times) {
  fe::FusionStatisticRecorder &fusion_statistic_instance = fe::FusionStatisticRecorder::Instance();
  auto fusion_info = fe::FusionInfo(session_id, graph_id, pass_name, match_times, effect_times);
  fusion_statistic_instance.UpdateGraphFusionMatchTimes(fusion_info);
  fusion_statistic_instance.UpdateGraphFusionEffectTimes(fusion_info);
}

} // namespace fusion
}  // namespace ge