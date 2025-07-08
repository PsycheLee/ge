/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_RUNTIME_COMMON_CONFIG_CLUSTER_SPEC_H_
#define AIR_RUNTIME_COMMON_CONFIG_CLUSTER_SPEC_H_

#include <cstdint>
#include <string>
#include <vector>
#include <mutex>
#include <unordered_map>
#include "common/config/configurations.h"
#include "ge/ge_api_types.h"

namespace ge {
enum class PanelType {
  PANEL_CTRL = 0,
  PANEL_DATA = 1,
};

enum class EsNodeType {
  PS = 0,
  WORKER = 1,
};

struct EsNodeCfg {
  std::string name;
  int32_t id = -1;
  NetworkInfo ctrl_panel;
  NetworkInfo data_panel;
};

struct EsClusterCfg {
  uint32_t ps_num = 0U;
  uint32_t worker_num = 0U;
  std::vector<EsNodeCfg> ps_nodes;
  std::vector<EsNodeCfg> worker_nodes;
};

class ClusterSpec {
 public:
  static ClusterSpec &GetInstance();
  virtual ~ClusterSpec();

  void Finalize();

  Status InitClusterSpec();

  const std::vector<EsNodeCfg> &GetPsNodesByCtrlIp(std::string &ctrl_ip) const;

  const std::vector<EsNodeCfg> &GetAllNodesByType(const EsNodeType type) const;

  const std::string &GetClusterSpec() const;

  const std::unordered_map<std::string, std::vector<EsNodeCfg>> &GetGroupedNodes(const EsNodeType node_type,
                                                                                   const PanelType panel_type) const;

  static Status GetAvailPortForCtrlPanel(const std::string &ports_range, int32_t &avail_port);

  static Status GetAvailPortsForDataPanel(const std::string &ports_range, const size_t count,
                                         std::vector<int32_t> &avail_ports);

 private:
  static Status ParsePortsRange(const std::string &ports_range, int32_t &start_port, int32_t &end_port);

 private:
  std::string cluster_spec_;
  EsClusterCfg cluster_cfg_;

  std::unordered_map<std::string, std::vector<EsNodeCfg>> ps_nodes_by_ctrl_ip_;
  std::unordered_map<std::string, std::vector<EsNodeCfg>> ps_nodes_by_data_ip_;
  std::unordered_map<std::string, std::vector<EsNodeCfg>> worker_nodes_by_ctrl_ip_;
  std::unordered_map<std::string, std::vector<EsNodeCfg>> worker_nodes_by_data_ip_;
  bool init_flag_ = false;
  mutable std::mutex mu_;
};
}
#endif // AIR_RUNTIME_COMMON_CONFIG_CLUSTER_SPEC_H_
