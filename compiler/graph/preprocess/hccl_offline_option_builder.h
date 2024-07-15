/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef HCCL_OFFLINE_OPTION_BUILDER_H
#define HCCL_OFFLINE_OPTION_BUILDER_H
#include <vector>
#include <map>
#include <string>
#include "graph/compute_graph.h"
#include "ge/ge_api_error_codes.h"
#include "nlohmann/json.hpp"
#include "common/model/model_deploy_resource.h"
#include "common/helper/offline_model_config_parser.h"

namespace ge {
  struct RankMap {
    uint32_t rank_id;
    int32_t logic_device_id;
  };
  struct NodeInfo {
    uint32_t node_id;
    std::vector<RankMap> logic_rank_id_to_device_id;
  };

  struct LogicRankTable {
    std::vector<NodeInfo> node_infos;
  };

  struct ConfigItemInfo {
    int32_t item_id;
  };

  struct ConfigNodeInfo {
    uint32_t node_id;
    std::vector<ConfigItemInfo> item_list;
  };
  struct ConfigClusters {
    std::vector<ConfigNodeInfo> node_list;
  };

  struct ConfigDeviceIds {
    int32_t device_id;
  };

  struct ConfigItemDefList {
    std::string item_type;
    std::vector<ConfigDeviceIds> device_infos;
  };
class HcclOfflineOptionBuilder {
 public:
  static HcclOfflineOptionBuilder &Instance();
  Status Initialize(const std::string &soc_version, const std::string &logic_topo_config);
  void Finalize();
  const std::string &GetLogicRankTable() const { return logic_rank_table_; }
  const std::string &GetSocVersion() const { return soc_version_; }
  const std::string &GetDefaultGroupNameTable() const { return group_name_table_; }
  bool GetIsOffline() const { return inited_; }
  const std::string &GetNumaConfigStr() const { return numa_config_str_; }
  Status CheckAndUpdateNodeInfos(const std::map<std::string, std::vector<uint32_t>> &device_id_to_rank_ids);
  Status UpdateNumaStrForAutoMode(const nlohmann::json &json_config);
 private:
  HcclOfflineOptionBuilder() = default;
  ~HcclOfflineOptionBuilder() = default;
  Status ParseLogicNumaConfig();
  Status GenerateLogicRankTable();
  Status GenerateGroupNameToRankId();

  bool inited_ = false;
  // mark of compile model for helper or not
  bool is_heterogeneous_ = false;
  std::string logic_rank_table_;
  std::string group_name_table_;
  std::string soc_version_;
  std::string logic_topo_config_path_;
  std::string numa_config_str_;
  std::map<uint32_t, std::vector<int32_t>> logic_nodes_id_to_item_id_;
  std::vector<int32_t> logic_device_ids_;
  std::vector<HcomCommGroup> group_to_rank_ids_;
  LogicRankTable node_infos_;
  std::map<std::string, std::vector<int32_t>> device_ids_;
};
}
#endif // HCCL_OFFLINE_OPTION_BUILDER_H