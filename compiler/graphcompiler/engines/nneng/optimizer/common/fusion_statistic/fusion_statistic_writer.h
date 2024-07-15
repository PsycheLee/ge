/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef FUSION_ENGINE_OPTIMIZER_COMMON_FUSION_STATISTIC_FUSION_STATISTIC_WRITER_H_
#define FUSION_ENGINE_OPTIMIZER_COMMON_FUSION_STATISTIC_FUSION_STATISTIC_WRITER_H_

#include <fstream>
#include <nlohmann/json.hpp>
#include "common/aicore_util_attr_define.h"
#include "common/fe_inner_error_codes.h"
#include "common/fe_log.h"
#include "common/graph_comm.h"
#include "common/util/json_util.h"
#include "register/graph_optimizer/fusion_common/fusion_statistic_recorder.h"

namespace fe {
using json = nlohmann::json;

extern const std::string kPassNameAttr;
extern const std::string kPassNameUbAttr;

class FusionStatisticWriter {
 public:
  static FusionStatisticWriter &Instance();

  FusionStatisticWriter(const FusionStatisticWriter &) = delete;

  FusionStatisticWriter &operator=(const FusionStatisticWriter &) = delete;

  void ClearHistoryFile();

  void Finalize();

 private:
  explicit FusionStatisticWriter();

  virtual ~FusionStatisticWriter();

  void WriteAllFusionInfoToJsonFile();

  void WriteFusionInfoToJsonFile(const std::string &file_name, const std::string &session_and_graph_id);

  void WriteJsonFile(const std::string &file_name, const std::map<std::string, FusionInfo> &graph_fusion_info_map,
                     const std::map<std::string, FusionInfo> &buffer_fusion_info_map,
                     const string &session_and_graph_id);

  void SaveFusionTimesToJson(const std::map<std::string, FusionInfo> &fusion_info_map, const string &graph_type,
                             json &js) const;
                             
  void GetFusionResultFilePath();

  bool OpenJsonFile(const std::string &file_name);

  bool WriteSpecialCharacterToJsonFile(const std::string &file_name, const std::string &str);

  string RealPath(const string &file_name) const;

  std::mutex file_mutex_;

  std::ofstream file_;

  std::string fusion_result_path_ = "";
};
}

#endif  // FUSION_ENGINE_OPTIMIZER_COMMON_FUSION_STATISTIC_FUSION_STATISTIC_WRITER_H_
