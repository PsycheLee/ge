/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_RUNTIME_HETEROGENEOUS_DEPLOY_FLOWRM_CLUSTER_FLOW_CLUSTER_INFO_H_
#define AIR_RUNTIME_HETEROGENEOUS_DEPLOY_FLOWRM_CLUSTER_FLOW_CLUSTER_INFO_H_

#include <vector>
#include <string>
#include <cstdint>

namespace ge {
struct FlowTagInfo {
  std::string tag_name;
  uint32_t tag_id = 0U;
  uint32_t rank_id = 0U;
  uint32_t peer_rank_id = 0U;
};

struct FlowClusterTags {
  std::string cluster_name;
  uint32_t max_tag_id = 0U;
  std::vector<FlowTagInfo> flow_sends;
  std::vector<FlowTagInfo> flow_recvs;
};
}  // namespace ge

#endif  // AIR_RUNTIME_HETEROGENEOUS_DEPLOY_FLOWRM_CLUSTER_FLOW_CLUSTER_INFO_H_
