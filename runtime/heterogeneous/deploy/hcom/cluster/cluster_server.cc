/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "deploy/hcom/cluster/cluster_server.h"
#include <sstream>
#include <vector>

#include "grpc++/grpc++.h"
#include "proto/cluster.grpc.pb.h"
#include "common/plugin/ge_util.h"
#include "common/util.h"
#include "framework/common/debug/ge_log.h"
#include "deploy/hcom/cluster/cluster_service_impl.h"
#include "deploy/flowrm/cluster/flow_cluster_service_impl.h"
#include "common/ge_call_wrapper.h"

namespace ge {
class ClusterService : public cluster::ClusterService::Service {
 public:
  grpc::Status RegisterMemberToChief(::grpc::ServerContext *context,
                                     const ::cluster::MemberRequest *request,
                                     ::cluster::ClusterResponse *response) override {
    (void) context;
    ClusterServiceImpl::RegisterMemberToChief(request, response);
    return grpc::Status::OK;
  }

  grpc::Status QuerryAllNodes(::grpc::ServerContext *context,
                              const ::cluster::MemberRequest *request,
                              ::cluster::ClusterResponse *response) override {
    (void) context;
    ClusterServiceImpl::QueryAllNodes(request, response);
    return grpc::Status::OK;
  }

  grpc::Status RegisterFinished(::grpc::ServerContext *context,
                                const ::cluster::MemberRequest *request,
                                ::cluster::ClusterResponse *response) override {
    (void) context;
    ClusterServiceImpl::RegisterFinished(request, response);
    return grpc::Status::OK;
  }

  grpc::Status SyncFlowTagsStart(::grpc::ServerContext *context,
                                 const ::cluster::SyncFlowTagsRequest *request,
                                 ::cluster::ClusterResponse *response) override {
    FlowClusterServiceImpl::SyncFlowTagsStart(context->peer(), request, response);
    return grpc::Status::OK;
  }

  grpc::Status QueryFlowTags(::grpc::ServerContext *context,
                             const ::cluster::QueryFlowTagsRequest *request,
                             ::cluster::QueryFlowTagsResponse *response) override {
    FlowClusterServiceImpl::QueryFlowTags(context->peer(), request, response);
    return grpc::Status::OK;
  }

  grpc::Status SyncFlowTagsEnd(::grpc::ServerContext *context,
                               const ::cluster::SyncFlowTagsRequest *request,
                               ::cluster::ClusterResponse *response) override {
    FlowClusterServiceImpl::SyncFlowTagsEnd(context->peer(), request, response);
    return grpc::Status::OK;
  }
};

class ClusterServer::Impl {
 public:
  Status StartClusterServer(const std::string &server_addr) {
    grpc::ServerBuilder builder;
    builder.AddChannelArgument(GRPC_ARG_ALLOW_REUSEPORT, 0);
    builder.AddListeningPort(server_addr, grpc::InsecureServerCredentials());
    builder.RegisterService(reinterpret_cast<grpc::Service *>(&service_));
    builder.SetMaxReceiveMessageSize(INT32_MAX);
    builder.SetMaxSendMessageSize(INT32_MAX);
    server_ = builder.BuildAndStart();
    if (server_ == nullptr) {
      GELOGW("[Build][Server] Failed to build and start gRPC service, address = %s is invalid or reused",
             server_addr.c_str());
      return FAILED;
    }
    GELOGI("Server listening on %s.", server_addr.c_str());
    auto server_wait = [&]() {
      SET_THREAD_NAME(pthread_self(), "ge_dpl_csrv");
      server_->Wait();
    };
    grpc_server_thread_ = std::thread(server_wait);
    return SUCCESS;
  }

  Status StopClusterServer() {
    if (server_ == nullptr) {
      REPORT_INNER_ERROR("E19999", "Stop Cluster server，server dose not exist.");
      GELOGE(FAILED, "[Cluster][Server]Server dose not exist.");
      return FAILED;
    }
    server_->Shutdown();
    grpc_server_thread_.join();
    server_ = nullptr;
    return SUCCESS;
  }

 private:
  friend class ClusterServer;
  ClusterService service_;
  std::unique_ptr<grpc::Server> server_;
  std::thread grpc_server_thread_;
};

ClusterServer::ClusterServer() = default;
ClusterServer::~ClusterServer() = default;

Status ClusterServer::StartClusterServer(const std::string &server_addr) {
  GE_CHK_BOOL_RET_STATUS(impl_ == nullptr, INTERNAL_ERROR, "Repeat start");
  auto impl = MakeUnique<ClusterServer::Impl>();
  GE_CHECK_NOTNULL(impl);
  GE_CHK_STATUS_RET_NOLOG(impl->StartClusterServer(server_addr));
  impl_ = std::move(impl);
  return SUCCESS;
}

Status ClusterServer::StopClusterServer() {
  if (impl_ == nullptr) {
    return SUCCESS;
  }
  GE_CHK_STATUS_RET_NOLOG(impl_->StopClusterServer());
  impl_.reset();
  return SUCCESS;
}

std::thread &ClusterServer::GetThread() {
  static std::thread default_thread;
  return impl_ == nullptr ? default_thread : impl_->grpc_server_thread_;
}
}  // namespace ge
