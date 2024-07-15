/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef RUNTIME_COMMUNICATION_CLUSTER_CLUSTER_CLIENT_H_
#define RUNTIME_COMMUNICATION_CLUSTER_CLUSTER_CLIENT_H_

#include <string>
#include <memory>

#include "deploy/hcom/cluster/cluster_data.h"
#include "deploy/hcom/cluster/cluster_grpc_client.h"
#include "ge/ge_api_error_codes.h"

namespace ge {

class ClusterClient {
 public:
  Status CreateClient(const std::string &server_addr);
  Status RegisterMemberToChief();
  Status QueryAllNodes();
  Status RegisterFinished();
  static void GrpcClientErrorHandle(const int32_t error_code,
                                    const std::string &error_message,
                                    bool print_error = false);

 private:
  std::unique_ptr<ClusterGrpcClient> grpc_client_;
};
}  // namespace ge

#endif  // RUNTIME_COMMUNICATION_CLUSTER_CLUSTER_CLIENT_H_
