/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include <gtest/gtest.h>
#include <gmock/gmock.h>
#include <memory>
#include <thread>

#include "macro_utils/dt_public_scope.h"
#include "macro_utils/dt_public_unscope.h"

#include "deploy/flowrm/cluster/flow_cluster_service_impl.h"
#include "deploy/flowrm/cluster/flow_cluster_proto_utils.h"

using namespace std;
using namespace ::testing;

namespace ge {
class FlowClusterServiceImplTest : public testing::Test {
};

TEST_F(FlowClusterServiceImplTest, SyncFlowTags) {
  auto &chief_state = FlowClusterChiefState::GetInstance();
  ClusterMemberInfo chief_member_info;
  chief_member_info.member_type = ClusterMemberType::kChief;
  chief_member_info.cluster_member_num = 2;
  chief_state.Init(chief_member_info);

  // 1. chief register
  FlowClusterTags prompt_flow_tags;
  {
    prompt_flow_tags.cluster_name = "Prompt";
    prompt_flow_tags.max_tag_id = 20000;
    FlowTagInfo sync_kv_0;
    sync_kv_0.rank_id = 1;
    sync_kv_0.tag_name = "sync_kv_0";
    FlowTagInfo pull_req_0;
    pull_req_0.rank_id = 1;
    pull_req_0.tag_name = "pull_req_0";
    prompt_flow_tags.flow_sends.emplace_back(std::move(sync_kv_0));
    prompt_flow_tags.flow_recvs.emplace_back(std::move(pull_req_0));
  }

  FlowClusterTags decoder_flow_tags;
  {
    decoder_flow_tags.cluster_name = "Decoder";
    decoder_flow_tags.max_tag_id = 10000;
    FlowTagInfo sync_kv_0;
    sync_kv_0.rank_id = 0;
    sync_kv_0.tag_name = "sync_kv_0";
    FlowTagInfo pull_req_0;
    pull_req_0.rank_id = 0;
    pull_req_0.tag_name = "pull_req_0";
    decoder_flow_tags.flow_recvs.emplace_back(std::move(sync_kv_0));
    decoder_flow_tags.flow_sends.emplace_back(std::move(pull_req_0));
  }

  // 1. register chief
  {
    const auto request = FlowClusterProtoUtils::CreateSyncFlowTagsRequest(prompt_flow_tags);
    cluster::ClusterResponse response;
    FlowClusterServiceImpl::SyncFlowTagsStart("chief", &request, &response);
    EXPECT_EQ(response.error_code(), 0);
    // 1.1 repeat register cause error
    FlowClusterServiceImpl::SyncFlowTagsStart("chief", &request, &response);
    EXPECT_NE(response.error_code(), 0);
  }

  // 2. member query before all members are ready
  {
    cluster::QueryFlowTagsRequest request;
    cluster::QueryFlowTagsResponse response;
    request.set_cluster_name(prompt_flow_tags.cluster_name);
    FlowClusterServiceImpl::QueryFlowTags("chief", &request, &response);
    EXPECT_EQ(response.error_code(), cluster::kClusterWaiting);
  }

  // 3. register member
  {
    const auto request = FlowClusterProtoUtils::CreateSyncFlowTagsRequest(decoder_flow_tags);
    cluster::ClusterResponse response;
    FlowClusterServiceImpl::SyncFlowTagsStart("member", &request, &response);
    EXPECT_EQ(response.error_code(), 0);
  }

  EXPECT_TRUE(chief_state.IsAllMemberRegistered());

  // 4. chief query
  {
    cluster::QueryFlowTagsRequest request;
    cluster::QueryFlowTagsResponse response;
    request.set_cluster_name(prompt_flow_tags.cluster_name);
    FlowClusterServiceImpl::QueryFlowTags("chief", &request, &response);
    EXPECT_EQ(response.error_code(), cluster::kClusterSuccess);
  }

  // 5. member query
  {
    cluster::QueryFlowTagsRequest request;
    cluster::QueryFlowTagsResponse response;
    request.set_cluster_name(decoder_flow_tags.cluster_name);
    FlowClusterServiceImpl::QueryFlowTags("decoder", &request, &response);
    EXPECT_EQ(response.error_code(), cluster::kClusterSuccess);
  }

  // 5. member query
  {
    cluster::QueryFlowTagsRequest request;
    cluster::QueryFlowTagsResponse response;
    request.set_cluster_name("NotExist");
    FlowClusterServiceImpl::QueryFlowTags("decoder", &request, &response);
    EXPECT_EQ(response.error_code(), cluster::kClusterFailed);
  }

  EXPECT_FALSE(chief_state.IsAllMemberFinished());
  // 6. member finish
  {
    cluster::SyncFlowTagsRequest request;
    cluster::ClusterResponse response;
    request.mutable_flow_cluster_tags()->set_cluster_name(decoder_flow_tags.cluster_name);
    FlowClusterServiceImpl::SyncFlowTagsEnd("decoder", &request, &response);
    EXPECT_EQ(response.error_code(), cluster::kClusterSuccess);
  }
  EXPECT_TRUE(chief_state.IsAllMemberFinished());

  // 7. repeat member finish
  {
    cluster::SyncFlowTagsRequest request;
    cluster::ClusterResponse response;
    request.mutable_flow_cluster_tags()->set_cluster_name(decoder_flow_tags.cluster_name);
    FlowClusterServiceImpl::SyncFlowTagsEnd("decoder", &request, &response);
    EXPECT_EQ(response.error_code(), cluster::kClusterFailed);
  }
}
}  // namespace ge
