/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include <gtest/gtest.h>
#include <memory>

#include "macro_utils/dt_public_scope.h"
#include "deploy/hcom/cluster/cluster_manager.h"
#include "deploy/hcom/comm_domain_manager.h"
#include "macro_utils/dt_public_unscope.h"

using namespace std;
using namespace ::testing;

namespace ge {
class ClusterManagerUnittest : public testing::Test {
};

TEST_F(ClusterManagerUnittest, GetChiefInfo) {
  std::string chief_ip,chief_port;
  ClusterMemberInfo member_info;
  member_info.chief_addr = "192.168.1.38";
  std::vector<DeviceInfo> devices;
  std::unique_ptr<ClusterManager> member;
  member = std::unique_ptr<ClusterManager>(new (std::nothrow) ClusterChiefManager(member_info, devices));
  ASSERT_EQ(member->GetChiefInfo(chief_ip, chief_port), FAILED);
  member = std::unique_ptr<ClusterManager>(new (std::nothrow) ClusterMemberManager(member_info, devices));
  ASSERT_EQ(member->GetChiefInfo(chief_ip, chief_port), FAILED);
  member_info.chief_addr = "192.168.1.38:1";
  member = std::unique_ptr<ClusterManager>(new (std::nothrow) ClusterChiefManager(member_info, devices));
  ASSERT_EQ(member->GetChiefInfo(chief_ip, chief_port), SUCCESS);
  member = std::unique_ptr<ClusterManager>(new (std::nothrow) ClusterMemberManager(member_info, devices));
  ASSERT_EQ(member->GetChiefInfo(chief_ip, chief_port), SUCCESS);
  ClusterMemberData::GetInstance().ClearNodeList();
  ClusterChiefData::GetInstance().current_member_num_ = 0;
}
}  // namespace ge
