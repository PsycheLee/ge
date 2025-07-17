/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef RUNTIME_COMMUNICATION_CLUSTER_CLUSTER_MANAGER_H_
#define RUNTIME_COMMUNICATION_CLUSTER_CLUSTER_MANAGER_H_

#include <vector>
#include <string>
#include <mutex>
#include <functional>
#include <memory>

#include "ge/ge_api_error_codes.h"
#include "deploy/hcom/cluster/cluster_data.h"

namespace ge {
class ClusterManager {
 public:
  ClusterManager() = default;
  virtual ~ClusterManager() = default;
  virtual Status Init() = 0;
  virtual const std::vector<ClusterNodeInfo> &GetNodeList() = 0;
  virtual Status GetChiefInfo(std::string &chief_ip, std::string &chief_port) = 0;

 protected:
  virtual void SetTimeout(uint32_t timeout) = 0;
  virtual void SetWaitInterval(uint32_t wait_interval) = 0;
  Status TryUntil(uint32_t wait_interval, uint32_t timeout, std::function<bool()> try_function) const;
};

class ClusterChiefManager : public ClusterManager {
 public:
  ClusterChiefManager(const ClusterMemberInfo &member_info, const std::vector<DeviceInfo> &devices);
  ~ClusterChiefManager() override = default;

  Status Init() override;
  const std::vector<ClusterNodeInfo> &GetNodeList() override {
    return ClusterChiefData::GetInstance().GetNodeList();
  }

  Status GetChiefInfo(std::string &chief_ip, std::string &chief_port) override;

 protected:
  void SetTimeout(uint32_t value) override {
    timeout_ = value;
  }

  void SetWaitInterval(uint32_t interval) override {
    wait_interval_ = interval;
  }

 private:
  uint32_t timeout_;
  uint32_t wait_interval_;
};

class ClusterMemberManager : public ClusterManager {
 public:
  ClusterMemberManager(const ClusterMemberInfo &member_info, const std::vector<DeviceInfo> &devices);
  ~ClusterMemberManager() override = default;

  Status Init() override;
  const std::vector<ClusterNodeInfo> &GetNodeList() override {
    return ClusterMemberData::GetInstance().GetNodeList();
  }

  Status GetChiefInfo(std::string &chief_ip, std::string &chief_port) override;

 protected:
  void SetTimeout(uint32_t timeout) override {
    timeout_ = timeout;
  }

  void SetWaitInterval(uint32_t wait_interval) override {
    wait_interval_ = wait_interval;
  }

 private:
  uint32_t timeout_;
  uint32_t wait_interval_;
};

class ClusterManagerFactory {
 public:
  std::unique_ptr<ClusterManager> Create(const std::string &local_addr, const std::vector<DeviceInfo> &devices) const;
};
}  // namespace ge
#endif  // RUNTIME_COMMUNICATION_CLUSTER_CLUSTER_MANAGER_H_
