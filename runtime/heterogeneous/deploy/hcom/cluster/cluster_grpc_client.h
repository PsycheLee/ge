/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_RUNTIME_COMMUNICATION_CLUSTER_CLUSTER_GRPC_CLIENT_H_
#define AIR_RUNTIME_COMMUNICATION_CLUSTER_CLUSTER_GRPC_CLIENT_H_

#include <string>
#include <memory>

#include "grpc++/grpc++.h"
#include "ge/ge_api_error_codes.h"
#include "proto/cluster.pb.h"
#include "deploy/hcom/cluster/cluster_data.h"

namespace ge {

class ClusterGrpcClient {
 public:
  ClusterGrpcClient();
  ~ClusterGrpcClient();
  Status Initialize(const std::string &server_addr);
  Status RegisterMemberToChief(const cluster::MemberRequest &request, cluster::ClusterResponse &response);
  Status QueryAllNodes(const cluster::MemberRequest &request, cluster::ClusterResponse &response);
  Status RegisterFinished(const cluster::MemberRequest &request, cluster::ClusterResponse &response);

  Status SyncFlowTagsStart(const cluster::SyncFlowTagsRequest &request, cluster::ClusterResponse &response);
  Status QueryFlowTags(const cluster::QueryFlowTagsRequest &request, cluster::QueryFlowTagsResponse &response);
  Status SyncFlowTagsEnd(const cluster::SyncFlowTagsRequest &request, cluster::ClusterResponse &response);

  static Status CheckStatus(const ::grpc::Status &status, bool print_error = true);

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};
}  // namespace ge

#endif  // AIR_RUNTIME_COMMUNICATION_CLUSTER_CLUSTER_GRPC_CLIENT_H_
