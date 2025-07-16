/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef RUNTIME_COMMUNICATION_CLUSTER_CLUSTER_DATA_H_
#define RUNTIME_COMMUNICATION_CLUSTER_CLUSTER_DATA_H_
#include <atomic>
#include <mutex>
#include <string>
#include <vector>

#include "ge/ge_api_error_codes.h"
#include "deploy/hcom/cluster/cluster_parser.h"
#include "deploy/resource/device_info.h"

namespace ge {

enum class ClusterNodeType { kHost = 0, kDevice = 1 };

struct ClusterNodeInfo {
  ClusterNodeType node_type;
  std::string ipaddr;
  std::vector<uint32_t> ranks;
  uint32_t device_id;
  pid_t pid;
  uint32_t port;
};

class ClusterChiefData {
 public:
  void Init(const ClusterMemberInfo &member_info, const std::vector<DeviceInfo> &devices);

  static ClusterChiefData &GetInstance() {
    static ClusterChiefData instance;
    return instance;
  }

  const std::vector<ClusterNodeInfo> &GetNodeList() {
    return node_;
  }

  Status RegisterChiefSelf() const {
    return SUCCESS;
  }

  bool IsRegisterOk() {
    return (member_info_.cluster_member_num == current_member_num_.load());
  }

  bool IsFinished() {
    return (member_info_.cluster_member_num == finished_member_num_.load());
  }

  uint64_t GetCurrentNum() {
    return current_member_num_;
  }
  uint64_t GetAllNum() {
    return member_info_.cluster_member_num;
  }

  Status AddNode(const ClusterNodeInfo &node);

  void AddMember() {
    current_member_num_++;
  }

  void SetFinished(__attribute__((unused)) const std::string &ipaddr) {
    finished_member_num_++;
  }

  const std::string &GetChiefAddr() {
    return member_info_.chief_addr;
  }

 private:
  bool CheckAndSetValidHost(const ClusterNodeInfo &node);
  std::vector<ClusterNodeInfo> node_;
  ClusterMemberInfo member_info_;
  std::mutex mutex_;
  std::atomic<uint32_t> current_member_num_{0U};
  std::atomic<uint32_t> finished_member_num_{0U};
  std::map<std::string, ClusterMemberStatus> work_register_record_;
};

class ClusterMemberData {
 public:
  void Init(const ClusterMemberInfo &member_info, const std::vector<DeviceInfo> &devices);

  static ClusterMemberData &GetInstance() {
    static thread_local ClusterMemberData instance;
    return instance;
  }

  const std::vector<ClusterNodeInfo> &GetNodeList() {
    return node_;
  }

  void AddNode(const ClusterNodeInfo &node) {
    node_.emplace_back(node);
    if (node.node_type == ClusterNodeType::kHost) {
      current_member_num_++;
    }
  }

  void ClearNodeList() {
    node_.clear();
  }

  bool IsRegisterOk() {
    return (member_info_.cluster_member_num == current_member_num_);
  }

  const std::string &GetChiefAddr() {
   return member_info_.chief_addr;
  }

 private:
  std::vector<ClusterNodeInfo> node_;
  ClusterMemberInfo member_info_;
  uint32_t current_member_num_;
};
}  // namespace ge
#endif  // RUNTIME_COMMUNICATION_CLUSTER_CLUSTER_DATA_H_
