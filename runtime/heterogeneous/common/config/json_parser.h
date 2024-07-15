/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef RUNTIME_COMMON_JSON_PARSER_H_
#define RUNTIME_COMMON_JSON_PARSER_H_

#include <string>
#include <map>
#include "mmpa_api.h"
#include "nlohmann/json.hpp"
#include "ge/ge_api_error_codes.h"
#include "common/config/configurations.h"
#include "common/config/cluster_spec.h"

namespace ge {

class JsonParser {
 public:
  /*
   *  @ingroup ge
   *  @brief   parse host json file
   *  @param   [in]  std::string &
   *  @param   [in]  DeployerConfig &
   *  @return  SUCCESS or FAILED
   */
  static Status ParseHostInfoFromConfigFile(const std::string &file_path, DeployerConfig &deployer_config);

  /*
   *  @ingroup ge
   *  @brief   parse host resource config string
   *  @param   [in]  const char_t *
   *  @param   [in]  DeployerConfig &
   *  @return  SUCCESS or FAILED
   */
  static Status ParseHostInfoFromResConfig(const char_t *res_config, DeployerConfig &deployer_config);

  /*
   *  @ingroup ge
   *  @brief   parse device json file
   *  @param   [in]  std::string &
   *  @param   [in]  NodeConfig &
   *  @return  SUCCESS or FAILED
   */
  static Status ParseDeviceConfigFromConfigFile(const std::string &file_path, NodeConfig &node_config);

  /*
   *  @ingroup ge
   *  @brief   parse token from host json file
   *  @param   [in]   std::string &
   *  @param   [in]   NodeConfig &
   *  @param   [out]  std::string &
   *  @return  SUCCESS or FAILED
   */
  static Status ParseTokenFromConfigFile(const std::string &file_path, const NodeConfig &config, std::string &token);

  /*
   *  @ingroup ge
   *  @brief   parse token from host resource config string
   *  @param   [in]   const char_t *
   *  @param   [in]   NodeConfig &
   *  @param   [out]  std::string &
   *  @return  SUCCESS or FAILED
   */
  static Status ParseTokenFromResConfig(const char_t *res_config,
                                        const NodeConfig &config,
                                        std::string &token);

  static Status ReadConfigFile(const std::string &file_path, nlohmann::json &js);

  /*
   *  @ingroup ge
   *  @brief   parse cluster_spec_path
   *  @param   [in]   const std::string &
   *  @param   [out]  EsClusterCfg &
   *  @param   [out]  std::string &
   *  @return  SUCCESS or FAILED
   */
  static Status ParseClusterSpec(const std::string &cluster_spec_path,
                                 EsClusterCfg &cluster_cfg,
                                 std::string &cluster_spec);

  /*
   * @ingroup ge
   * @brief   parse worker number from cluster_spec
   * @param   [in]   std::string &
   * @param   [in]   int32_t &
   * @return  SUCCESS or FAILED
   */
  static Status ParseWorkerNumFromClusterSpec(const std::string &cluster_spec, int32_t &worker_num);

 private:
  static bool CheckFilePath(const std::string &file_path);
  static Status ParseDeployResource(const nlohmann::json &js,
                                    const std::string &default_type,
                                    std::string &resource_type);
  static Status ParseProtocol(const nlohmann::json &json, std::string &protocol);
  static Status ParseHostInfo(const nlohmann::json &json_host, DeployerConfig &deployer_config);
  static Status ParseOptionalInfo(const nlohmann::json &js,
                                  const char_t *name,
                                  std::string &value,
                                  const std::string &default_value = "");
  static Status ParseNodeConfig(const nlohmann::json &js, NodeConfig &node_config);
  static Status ParseNetworkInfo(const nlohmann::json &js, NetworkInfo &network, const std::string &default_ports);
  static Status ParseToken(const nlohmann::json &json_host, const NodeConfig &config, std::string &token);
  static Status ParseVerifyTool(const nlohmann::json &js, std::string &verify_tool);
  static Status ParseDeployResPath(const nlohmann::json &js, std::string &res_path);

  template<typename T>
  static Status GetIntValue(const nlohmann::json &js, T &value);

  static Status ParseNodeInClusterSpec(const nlohmann::json &js_node, const EsNodeType node_type, EsNodeCfg &node_cfg);
};
}  // namespace ge
#endif  // RUNTIME_COMMON_JSON_PARSER_H_
