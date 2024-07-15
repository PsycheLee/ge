/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "deploy/resource/spmd_deploy_planner.h"
#include <regex>
#include "external/ge/ge_api_types.h"
#include "graph/ge_context.h"
#include "deploy/resource/resource_manager.h"
#include "common/config/cluster_spec.h"
#include "framework/common/util.h"

namespace ge {
namespace {
const std::string kDefaultRankId = "0";
const int32_t kDefaultHostCpuId = -1;
constexpr const char *kEnvRankId = "RANK_ID";
}

Status SpmdDeployPlanner::BuildPlan(DeployPlan &deploy_plan) const {
  std::vector<int32_t> device_id_list;
  std::vector<DeployPlan::DeviceInfo> device_list;
  GE_CHK_STATUS_RET_NOLOG(GetDeviceList(device_id_list, device_list));
  if (device_id_list.empty()) {
    GELOGI("Get device list is empty, no need to deploy with spmd.");
    return SUCCESS;
  }
  GELOGI("Get device list success, device_list = %s", ToString(device_id_list).c_str());
  GetLocalDeviceList(device_id_list, device_list);
  GE_CHK_STATUS_RET_NOLOG(FilterLocalSubmodels(device_list, deploy_plan));
  return SUCCESS;
}

Status SpmdDeployPlanner::GetDeviceList(std::vector<int32_t> &device_id_list,
                                        std::vector<DeployPlan::DeviceInfo> &device_list) {
  if (!ClusterSpec::GetInstance().GetClusterSpec().empty()) {
    auto device_id = GetContext().DeviceId();
    char_t rank_id[MMPA_MAX_PATH] = {};
    (void)mmGetEnv(kEnvRankId, &rank_id[0U], static_cast<uint32_t>(MMPA_MAX_PATH));
    GELOGI("Get rank id value is %s.", rank_id);
    if (std::string(rank_id) == kDefaultRankId) {
      device_id_list.emplace_back(kDefaultHostCpuId);
      auto num_nodes = DeployerProxy::GetInstance().NumNodes();
      GELOGI("Get deployer number success, node num = %d.", num_nodes);
      for (int32_t node_id = 0; node_id < num_nodes; ++node_id) {
        int32_t local_node_id = ResourceManager::GetInstance().GetLocalNodeId();
        if (node_id != local_node_id) {
          // master server filter all ps model
          DeployPlan::DeviceInfo device_info(CPU, node_id, 0);
          device_list.emplace_back(device_info);
        }
      }
    }
    device_id_list.emplace_back(static_cast<int32_t>(device_id));
    return SUCCESS;
  }

  std::string mode;
  (void)GetContext().GetOption(OPTION_EXEC_MODEL_DEPLOY_MODE, mode);
  if (mode == kModelDeployModeSpmd) {
    GELOGI("Get deploy mode option value, %s = %s", OPTION_EXEC_MODEL_DEPLOY_MODE, mode.c_str());
    std::string device_id_list_str;
    (void)GetContext().GetOption(OPTION_EXEC_MODEL_DEPLOY_DEVICELIST, device_id_list_str);
    GE_CHK_BOOL_RET_STATUS(!device_id_list_str.empty(), FAILED,
                           "Option[%s] is empty.", OPTION_EXEC_MODEL_DEPLOY_DEVICELIST);
    GELOGI("Get option value success, %s = %s", OPTION_EXEC_MODEL_DEPLOY_DEVICELIST, device_id_list_str.c_str());
    GE_CHK_STATUS_RET_NOLOG(ParseDeviceList(device_id_list_str, device_id_list));
    device_id_list.emplace_back(kDefaultHostCpuId);
  }
  return SUCCESS;
}

Status SpmdDeployPlanner::ParseDeviceList(const std::string &device_id_list_str,
                                          std::vector<int32_t> &device_id_list) {
  auto normalized = StringUtils::ReplaceAll(device_id_list_str, " ", "");
  if (normalized.empty()) {
    return SUCCESS;
  }

  std::regex remove_brackets(R"(\[?([0-9,]+)\]?)");
  std::smatch match_result;
  GE_CHK_BOOL_RET_STATUS(std::regex_match(normalized, match_result, remove_brackets),
                         PARAM_INVALID, "Invalid logical_device_id: %s", device_id_list_str.c_str());
  auto id_list = StringUtils::Split(match_result.str(1), ',');

  for (const auto &device_id_str : id_list) {
    int32_t device_id = 0;
    try {
      device_id = std::stoi(device_id_str);
    } catch (std::out_of_range &) {
      GELOGE(FAILED, "Get device_id[%s] is out of range.", device_id_str.c_str());
      return FAILED;
    } catch (std::invalid_argument &) {
      GELOGE(FAILED, "Get device_id[%s] is invalid.", device_id_str.c_str());
      return FAILED;
    }
    device_id_list.emplace_back(device_id);
  }
  return SUCCESS;
}

void SpmdDeployPlanner::GetLocalDeviceList(const std::vector<int32_t> &device_id_list,
                                           std::vector<DeployPlan::DeviceInfo> &device_list) {
  int32_t local_node_id = ResourceManager::GetInstance().GetLocalNodeId();
  for (auto device_id : device_id_list) {
    auto type = (device_id == kDefaultHostCpuId) ? CPU : NPU;
    int32_t id = (device_id == kDefaultHostCpuId) ? 0 : device_id;
    DeployPlan::DeviceInfo device_info(type, local_node_id, id);
    device_list.emplace_back(device_info);
  }
}

Status SpmdDeployPlanner::FilterLocalSubmodels(const std::vector<DeployPlan::DeviceInfo> &device_list,
                                               DeployPlan &deploy_plan) {
  std::set<std::string> devices;
  for (const auto &device_info : device_list) {
    devices.emplace(device_info.GetKey());
  }

  std::map<std::string, DeployPlan::SubmodelInfo> submodels;
  for (const auto &it : deploy_plan.GetSubmodels()) {
    const auto &model_info = it.second;
    if (devices.find(model_info.device_info.GetKey()) != devices.cend()) {
      submodels[it.first] = model_info;
      GELOGI("Get model to deploy success, model_name = %s", it.first.c_str());
    }
  }

  auto &models = deploy_plan.MutableSubmodels();
  models = std::move(submodels);
  return SUCCESS;
}
}  // namespace ge
