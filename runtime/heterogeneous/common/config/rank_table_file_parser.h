/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_RUNTIME_HETEROGENEOUS_COMMON_CONFIG_RANK_TABLE_FILE_PARSER_H_
#define AIR_RUNTIME_HETEROGENEOUS_COMMON_CONFIG_RANK_TABLE_FILE_PARSER_H_

#include <string>
#include "ge/ge_api_error_codes.h"
#include "common/config/configurations.h"

namespace ge {
struct ClusterConfig;
class RankTableFileParser {
 public:
  /*
   *  @ingroup ge
   *  @brief   parse json file
   */
  static Status ParseWorkerInfo(const std::string &file_path, DeployerConfig &deployer_config);

  static Status ParseRankInfo(const std::string &file_path, std::map<std::string, int32_t> &ip_to_rank);

 private:
  static void InitNetWorkInfo(DeployerConfig &deployer_config);

  static Status InitDeployerConfig(const ClusterConfig &cluster, DeployerConfig &deployer_config);
};
}  // namespace ge
#endif // AIR_RUNTIME_HETEROGENEOUS_COMMON_CONFIG_RANK_TABLE_FILE_PARSER_H_
