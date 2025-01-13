/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "fusion_statistic_writer.h"
#include "common/configuration.h"
#include "common/aicore_util_constants.h"
#include "mmpa/mmpa_api.h"
#include "graph/utils/file_utils.h"
#include <fcntl.h>
#include <google/protobuf/io/zero_copy_stream_impl.h>
#include <climits>
#include <cstdlib>
#include <iostream>
#include <sstream>
#include "common/fe_utils.h"

namespace fe {
namespace {
const std::string kFusionResultFilename = "fusion_result.json";
constexpr char const *kSessionAndGraphId = "session_and_graph_id";
constexpr char const *kGraphFusionLogType = "graph_fusion";
constexpr char const *kUbFusionLogType = "ub_fusion";
constexpr char const *kMatchTimesLog = "match_times";
constexpr char const *kRepoHitTimesLog = "repository_hit_times";
constexpr char const *kEffectTimesLog = "effect_times";
constexpr int kJsonDumpIndex = 4;
}

FusionStatisticWriter::FusionStatisticWriter(){};

FusionStatisticWriter::~FusionStatisticWriter(){};

FusionStatisticWriter &FusionStatisticWriter::Instance() {
  static FusionStatisticWriter fusion_statistic_writer;
  return fusion_statistic_writer;
}

void FusionStatisticWriter::ClearHistoryFile() {
  GetFusionResultFilePath();
  std::lock_guard<std::mutex> lock_guard(file_mutex_);
  int res = remove(fusion_result_path_.c_str());
  FE_LOGI("The result of removing file[%s] is %d.", fusion_result_path_.c_str(), res);
}

void FusionStatisticWriter::WriteAllFusionInfoToJsonFile() {
  FE_TIMECOST_START(FusionStatisticWriter);
  json all_fusion_info_json_data;
  SaveAllFusionInfoToJson(all_fusion_info_json_data);
  std::string temp_file_name = ConstructTempFileName();
  string temp_file_path = RealPath(temp_file_name);
  if (temp_file_path.empty()) {
    FE_LOGW("The file path[%s] is invalid.", temp_file_name.c_str());
    return;
  }
  std::ofstream file(temp_file_path);
  if (!file.is_open()) {
    FE_LOGW("Fail to open this file[%s], errmsg[%s], errno[%sd].", temp_file_path.c_str(), strerror(errno), errno);
    return;
  }
  file << all_fusion_info_json_data.dump(kJsonDumpIndex);
  all_fusion_info_json_data.clear();
  file.close();
  GetFusionResultFilePath();
  FE_LOGI("Begin to rename file[%s] to [%s].", temp_file_path.c_str(), fusion_result_path_.c_str());
  int res = rename(temp_file_path.c_str(), fusion_result_path_.c_str());
  if (res != 0) {
    FE_LOGW("Fail to rename file[%s] to [%s], errmsg[%s], errno[%d].",
            temp_file_path.c_str(), fusion_result_path_.c_str(), strerror(errno), errno);
    return;
  }
  FE_TIMECOST_END(FusionStatisticWriter, "FusionStatisticWriter.WriteAllFusionInfoToJsonFile");
}

void FusionStatisticWriter::GetFusionResultFilePath() {
  if (!fusion_result_path_.empty()) {
    return;
  }
  const std::string &ascend_work_path = Configuration::Instance(AI_CORE_NAME).GetAscendWorkPath();
  if (ascend_work_path.empty()) {
    fusion_result_path_ = kFusionResultFilename;
    return;
  }

  std::ostringstream oss;
  oss << ascend_work_path << "/" << FE_MODULE_NAME << "/" << mmGetPid();
  oss.flush();
  std::string file_path = oss.str();
  if (ge::CreateDirectory(file_path) != 0) {
    FE_LOGW("Create directory %s for fusion_result.json failed,",
            " use current directory to store this file", file_path.c_str());
    fusion_result_path_ = kFusionResultFilename;
  }
  oss << "/" << kFusionResultFilename;
  oss.flush();
  fusion_result_path_ = oss.str();
}

string FusionStatisticWriter::RealPath(const string &file_name) const {
  char resolved_path[PATH_MAX] = {0};
  if (realpath(file_name.c_str(), resolved_path) == nullptr) {
    FE_LOGD("File[%s] does not exist, it will be created.", file_name.c_str());
  }
  return resolved_path;
}


std::string FusionStatisticWriter::ConstructTempFileName() const {
  std::string pid = std::to_string(static_cast<int>(getpid()));
  auto now = std::chrono::high_resolution_clock::now();
  uint64_t ts = std::chrono::duration_cast<std::chrono::microseconds>(now.time_since_epoch()).count();
  std::ostringstream oss;
  oss << fusion_result_path_ << "_" << pid << "_" << ts << "_" << rand() << ".temp";
  oss.flush();
  return oss.str();
}

void FusionStatisticWriter::SaveAllFusionInfoToJson(json &json_data) const {
  std::vector<std::string> session_graph_id_vec;
  FusionStatisticRecorder::Instance().GetAllSessionAndGraphIdList(session_graph_id_vec);
  if (session_graph_id_vec.empty()) {
    FE_LOGD("The statistic of graph fusion and buffer fusion is empty.");
    return;
  }
  for (std::string &session_graph_id : session_graph_id_vec) {
    SaveFusionInfoToJson(session_graph_id, json_data);
  }
}

void FusionStatisticWriter::SaveFusionTimesToJson(const std::map<std::string, FusionInfo> &fusion_info_map,
                                                  const string &graph_type, json &json_data) const {
  for (auto &graph_iter : fusion_info_map) {
    json js_object_pass;
    FusionInfo fusion_info = graph_iter.second;
    js_object_pass[kMatchTimesLog] = std::to_string(fusion_info.GetMatchTimes());
    if (graph_type == kUbFusionLogType) {
      js_object_pass[kRepoHitTimesLog] = std::to_string(fusion_info.GetRepoHitTimes());
    }
    js_object_pass[kEffectTimesLog] = std::to_string(fusion_info.GetEffectTimes());
    json_data[graph_type][graph_iter.first] = js_object_pass;
  }
}

void FusionStatisticWriter::SaveFusionInfoToJson(const std::string &session_and_graph_id, json &json_data) const {
  std::map<std::string, FusionInfo> graph_fusion_info_map;
  std::map<std::string, FusionInfo> buffer_fusion_info_map;
  FusionStatisticRecorder::Instance().GetFusionInfo(session_and_graph_id,
                                                    graph_fusion_info_map, buffer_fusion_info_map);
  if (!graph_fusion_info_map.empty() || !buffer_fusion_info_map.empty()) {
    json cur_fusion_info_json_data;
    SaveFusionTimesToJson(graph_fusion_info_map, kGraphFusionLogType, cur_fusion_info_json_data);
    SaveFusionTimesToJson(buffer_fusion_info_map, kUbFusionLogType, cur_fusion_info_json_data);
    std::ostringstream oss;
    oss << kSessionAndGraphId << "_" << session_and_graph_id;
    json_data[oss.str()] = cur_fusion_info_json_data;
    FE_LOGD("Session_and_graph_id[%s]: Finish saving fusion result to json.", session_and_graph_id.c_str());
  }
}
}
