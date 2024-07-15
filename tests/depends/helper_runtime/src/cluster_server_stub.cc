/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "deploy/hcom/cluster/cluster_server.h"

namespace ge {
class ClusterServer::Impl {
};

ClusterServer::ClusterServer() = default;
ClusterServer::~ClusterServer() = default;
Status ClusterServer::StartClusterServer(const std::string &server_addr) {
  return SUCCESS;
}
Status ClusterServer::StopClusterServer() {
  return SUCCESS;
}
std::thread &ClusterServer::GetThread() {
  static std::thread t;
  return t;
}
}  // namespace geClusterServer
