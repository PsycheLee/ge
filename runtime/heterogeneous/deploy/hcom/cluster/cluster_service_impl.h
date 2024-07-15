/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_RUNTIME_COMMUNICATION_CLUSTER_CLUSTER_SERVICE_IMPL_H_
#define AIR_RUNTIME_COMMUNICATION_CLUSTER_CLUSTER_SERVICE_IMPL_H_

#include "proto/cluster.pb.h"

namespace ge {
class ClusterServiceImpl {
 public:
  static void RegisterMemberToChief(const cluster::MemberRequest *request, cluster::ClusterResponse *response);
  static void QueryAllNodes(const cluster::MemberRequest *request, cluster::ClusterResponse *response);
  static void RegisterFinished(const cluster::MemberRequest *request, cluster::ClusterResponse *response);
};
}  // namespace ge

#endif  // AIR_RUNTIME_COMMUNICATION_CLUSTER_CLUSTER_SERVICE_IMPL_H_
