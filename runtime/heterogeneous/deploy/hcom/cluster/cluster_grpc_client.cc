/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "deploy/hcom/cluster/cluster_grpc_client.h"

#include "common/plugin/ge_util.h"
#include "common/util.h"
#include "framework/common/debug/ge_log.h"
#include "proto/cluster.grpc.pb.h"

namespace ge {
class ClusterGrpcClient::Impl {
 public:
  Status CreateClient(const std::string &server_addr) {
    GELOGI("Start to create cluster channel, server_addr=%s", server_addr.c_str());
    grpc::ChannelArguments channel_arguments;
    channel_arguments.SetMaxReceiveMessageSize(INT32_MAX);
    channel_arguments.SetMaxSendMessageSize(INT32_MAX);
    auto channel = grpc::CreateCustomChannel(server_addr, grpc::InsecureChannelCredentials(), channel_arguments);
    if (channel == nullptr) {
      GELOGE(FAILED, "[Create][Channel]Failed to create channel, address = %s", server_addr.c_str());
      return FAILED;
    }

    stub_ = cluster::ClusterService::NewStub(channel);
    GE_CHECK_NOTNULL(stub_);
    return SUCCESS;
  }
 private:
  friend class ClusterGrpcClient;
  std::unique_ptr<cluster::ClusterService::Stub> stub_;
};

ClusterGrpcClient::ClusterGrpcClient() = default;
ClusterGrpcClient::~ClusterGrpcClient() = default;

Status ClusterGrpcClient::CheckStatus(const ::grpc::Status &status, bool print_error) {
  if (status.ok()) {
    return SUCCESS;
  }
  auto error_code = status.error_code();
  const auto &error_msg = status.error_message();
  if (print_error) {
    REPORT_INNER_ERROR("E19999", "RPC failed, gRPC error code =%d, error message=%s.", error_code, error_msg.c_str());
    GELOGE(FAILED, "[Cluster][Rpc] gRPC error code =%d, error message=%s.", error_code, error_msg.c_str());
  } else {
    GELOGW("[Cluster][Rpc] gRPC error code =%d, error message=%s.", error_code, error_msg.c_str());
  }
  return FAILED;
}

Status ClusterGrpcClient::Initialize(const std::string &server_addr) {
  impl_ = MakeUnique<Impl>();
  GE_CHECK_NOTNULL(impl_);
  return impl_->CreateClient(server_addr);
}

Status ClusterGrpcClient::RegisterMemberToChief(const cluster::MemberRequest &request,
                                                cluster::ClusterResponse &response) {
  grpc::ClientContext context;
  return CheckStatus(impl_->stub_->RegisterMemberToChief(&context, request, &response), false);
}

Status ClusterGrpcClient::QueryAllNodes(const cluster::MemberRequest &request, cluster::ClusterResponse &response) {
  grpc::ClientContext context;
  return CheckStatus(impl_->stub_->QuerryAllNodes(&context, request, &response), false);
}

Status ClusterGrpcClient::RegisterFinished(const cluster::MemberRequest &request, cluster::ClusterResponse &response) {
  grpc::ClientContext context;
  return CheckStatus(impl_->stub_->RegisterFinished(&context, request, &response));
}

Status ClusterGrpcClient::SyncFlowTagsStart(const cluster::SyncFlowTagsRequest &request,
                                            cluster::ClusterResponse &response) {
  grpc::ClientContext context;
  return CheckStatus(impl_->stub_->SyncFlowTagsStart(&context, request, &response), false);
}

Status ClusterGrpcClient::QueryFlowTags(const cluster::QueryFlowTagsRequest &request,
                                        cluster::QueryFlowTagsResponse &response) {
  grpc::ClientContext context;
  return CheckStatus(impl_->stub_->QueryFlowTags(&context, request, &response), false);
}

Status ClusterGrpcClient::SyncFlowTagsEnd(const cluster::SyncFlowTagsRequest &request,
                                          cluster::ClusterResponse &response) {
  grpc::ClientContext context;
  return CheckStatus(impl_->stub_->SyncFlowTagsEnd(&context, request, &response), false);
}
}  // namespace ge
