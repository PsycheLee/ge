/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef FUSION_ENGINE_FUSION_COMMON_FUSION_STATISTIC_FUSION_STATISTIC_WRITER_H_
#define FUSION_ENGINE_FUSION_COMMON_FUSION_STATISTIC_FUSION_STATISTIC_WRITER_H_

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
class FusionStatisticWriter {
 public:
  static FusionStatisticWriter &Instance();

  FusionStatisticWriter(const FusionStatisticWriter &) = delete;

  FusionStatisticWriter &operator=(const FusionStatisticWriter &) = delete;

  void ClearHistoryFile();

  void WriteAllFusionInfoToJsonFile(const std::string &session_graph_id = "");

 private:
  explicit FusionStatisticWriter();

  virtual ~FusionStatisticWriter();

  void GetFusionResultFilePath();

  std::string RealPath(const string &file_name) const;

  std::string ConstructTempFileName() const;

  void SaveAllFusionInfoToJson(json &json_data) const;

  void SaveFusionInfoToJson(const std::string &session_and_graph_id, json &json_data) const;

  void SaveFusionTimesToJson(const std::map<std::string, FusionInfo> &fusion_info_map,
                             const string &graph_type, json &json_data) const;

  std::mutex file_mutex_;

  std::string fusion_result_path_ = "";
};
}

#endif  // FUSION_ENGINE_FUSION_COMMON_FUSION_STATISTIC_FUSION_STATISTIC_WRITER_H_
