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

namespace fe {
namespace {
const std::string kFusionResultFilename = "fusion_result.json";
constexpr char const *kSessionAndGraphId = "session_and_graph_id";
constexpr char const *kGraphFusionLogType = "graph_fusion";
constexpr char const *kUbFusionLogType = "ub_fusion";
constexpr char const *kMatchTimesLog = "match_times";
constexpr char const *kRepoHitTimesLog = "repository_hit_times";
constexpr char const *kEffectTimesLog = "effect_times";
}

FusionStatisticWriter::FusionStatisticWriter(){};

FusionStatisticWriter::~FusionStatisticWriter(){};

FusionStatisticWriter &FusionStatisticWriter::Instance() {
  static FusionStatisticWriter fusion_statistic_writer;
  return fusion_statistic_writer;
}

void FusionStatisticWriter::SaveFusionTimesToJson(const std::map<std::string, FusionInfo> &fusion_info_map,
                                                  const string &graph_type, json &js) const {
  for (auto &graph_iter : fusion_info_map) {
    json js_object_pass;
    FusionInfo fusion_info = graph_iter.second;
    js_object_pass[kMatchTimesLog] = std::to_string(fusion_info.GetMatchTimes());
    if (graph_type == kUbFusionLogType) {
      js_object_pass[kRepoHitTimesLog] = std::to_string(fusion_info.GetRepoHitTimes());
    }
    js_object_pass[kEffectTimesLog] = std::to_string(fusion_info.GetEffectTimes());
    js[graph_type][graph_iter.first] = js_object_pass;
  }
}

string FusionStatisticWriter::RealPath(const string &file_name) const {
  char resolved_path[PATH_MAX] = {0};
  if (realpath(file_name.c_str(), resolved_path) == nullptr) {
    FE_LOGD("File[%s] does not exist, it will be created.", file_name.c_str());
  }
  FE_LOGD("File real_path is %s.", resolved_path);
  return resolved_path;
}

void FusionStatisticWriter::Finalize() {
  ClearHistoryFile();
  FE_LOGD("Begin to finalize FusionStatisticWriter!");
  WriteAllFusionInfoToJsonFile();
  std::lock_guard<std::mutex> lock_guard(file_mutex_);
  if (file_.is_open()) {
    file_.close();
  }
}

void FusionStatisticWriter::WriteJsonFile(const std::string &file_name,
                                          const std::map<std::string, FusionInfo> &graph_fusion_info_map,
                                          const std::map<std::string, FusionInfo> &buffer_fusion_info_map,
                                          const string &session_and_graph_id) {
  std::lock_guard<std::mutex> lock_guard(file_mutex_);
  if (!OpenJsonFile(file_name)) {
    return;
  }
  json js;
  js[kSessionAndGraphId] = session_and_graph_id;
  SaveFusionTimesToJson(graph_fusion_info_map, kGraphFusionLogType, js);
  SaveFusionTimesToJson(buffer_fusion_info_map, kUbFusionLogType, js);
  file_ << js.dump(4);
  js.clear();
  file_.close();
}

void FusionStatisticWriter::WriteFusionInfoToJsonFile(const std::string &file_name,
                                                      const std::string &session_and_graph_id) {
  // save match & effect file
  std::map<std::string, FusionInfo> graph_fusion_info_map;
  std::map<std::string, FusionInfo> buffer_fusion_info_map;
  FusionStatisticRecorder::Instance().GetFusionInfo(session_and_graph_id,
                                                    graph_fusion_info_map, buffer_fusion_info_map);
  if (!graph_fusion_info_map.empty() || !buffer_fusion_info_map.empty()) {
    WriteJsonFile(file_name, graph_fusion_info_map, buffer_fusion_info_map, session_and_graph_id);
    FE_LOGD("Session_and_graph_id[%s]: Finish saving fusion result to file[%s].",
             session_and_graph_id.c_str(), file_name.c_str());
  }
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
  return;
}

std::string FusionStatisticWriter::ConstructTempFileName() {
  std::string pid = std::to_string(static_cast<int>(getpid()));
  auto now = std::chrono::high_resolution_clock::now();
  uint64_t ts = std::chrono::duration_cast<std::chrono::microseconds>(now.time_since_epoch()).count();
  std::ostringstream oss;
  oss << fusion_result_path_ << "_" << pid << "_" << ts << "_" << rand() << ".temp";
  oss.flush();
  return oss.str();
}

void FusionStatisticWriter::WriteAllFusionInfoToJsonFile() {
  std::vector<std::string> session_graph_id_vec;
  size_t index = 1;
  FusionStatisticRecorder::Instance().GetAllSessionAndGraphIdList(session_graph_id_vec);
  if (session_graph_id_vec.empty()) {
    FE_LOGD("The statistic of graph fusion and buffer fusion is empty.");
    return;
  }
  GetFusionResultFilePath();
  std::string temp_file_path = ConstructTempFileName();
  FE_LOGI("Begin to write fusion result to file[%s].", temp_file_path.c_str());
  (void)WriteSpecialCharacterToJsonFile(temp_file_path, "[");
  for (std::string &session_graph_id : session_graph_id_vec) {
    WriteFusionInfoToJsonFile(temp_file_path, session_graph_id);
    if (index < session_graph_id_vec.size()) {
      (void)WriteSpecialCharacterToJsonFile(temp_file_path, ",");
    }
    ++index;
  }
  (void)WriteSpecialCharacterToJsonFile(temp_file_path, "]");
  std::lock_guard<std::mutex> lock_guard(file_mutex_);
  int res = rename(temp_file_path.c_str(), fusion_result_path_.c_str());
  if (res != 0) {
    FE_LOGW("Fail to rename file[%s] to [%s], errmsg[%s], errno[%d].",
            temp_file_path.c_str(), fusion_result_path_.c_str(), strerror(errno), errno);
    return;
  }
}

bool FusionStatisticWriter::OpenJsonFile(const std::string &file_name) {
  string file_path = RealPath(file_name);
  // Check file
  if (file_path.empty()) {
    FE_LOGW("The file path[%s] is invalid.", file_name.c_str());
    return false;
  }
  const int FILE_AUTHORITY = 0640;
  int fd = open(file_path.c_str(), O_WRONLY | O_CREAT | O_APPEND, FILE_AUTHORITY);
  if (fd < 0) {
    FE_LOGW("Fail to open the file[%s], errmsg[%s], errno[%sd].", file_path.c_str(), strerror(errno), errno);
    return false;
  }
  if (close(fd) != 0) {
    FE_LOGW("Fail to close the file[%s], errmsg[%s], errno[%sd].", file_path.c_str(), strerror(errno), errno);
    return false;
  }
  // Open file
  file_.open(file_path, std::ios::out | std::ios::app);
  if (!file_.is_open()) {
    FE_LOGW("Fail to open this file[%s], errmsg[%s], errno[%sd].", file_path.c_str(), strerror(errno), errno);
    return false;
  }
  return true;
}

bool FusionStatisticWriter::WriteSpecialCharacterToJsonFile(const std::string &file_name, const std::string &str) {
  std::lock_guard<std::mutex> lock_guard(file_mutex_);
  if (!OpenJsonFile(file_name)) {
    return false;
  }
  FE_LOGD("Begin to write charactor[%s].", str.c_str());
  file_ << str;
  file_.close();
  return true;
}

void FusionStatisticWriter::ClearHistoryFile() {
  FE_LOGD("Begin to clear history file!");
  GetFusionResultFilePath();
  std::lock_guard<std::mutex> lock_guard(file_mutex_);
  // Remove history files
  int res = remove(fusion_result_path_.c_str());
  FE_LOGD("The result of removing file[%s] is %d.", fusion_result_path_.c_str(), res);
}
}
