/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef RUNTIME_COMMUNICATION_CLUSTER_CLUSTER_PARSER_H_
#define RUNTIME_COMMUNICATION_CLUSTER_CLUSTER_PARSER_H_

#include <map>
#include <string>
#include "nlohmann/json.hpp"
#include "ge/ge_api_error_codes.h"

namespace ge {
enum class ClusterMemberType {
  kChief = 0,
  kMember = 1,
};

enum class ClusterMemberStatus {
  kInit = 0,
  kRegisted = 1,
};

struct ClusterMemberInfo {
  ClusterMemberType member_type;
  std::string local_addr;
  std::string chief_addr;
  uint64_t cluster_member_num;
  std::map<std::string, ClusterMemberStatus> members;
};

class ClusterParser {
 public:
  ge::Status MemberParser(ClusterMemberInfo &member_info) const;

 private:
  Status CheckIpAddr(const std::string &ipaddr) const;
  Status ParseMembers(const nlohmann::json &j, ClusterMemberInfo &member_info) const;
  Status ParseChief(const nlohmann::json &j, ClusterMemberInfo &member_info) const;
  Status ParseMemberType(ClusterMemberInfo &member_info) const;
};
}  // namespace ge
#endif  // RUNTIME_COMMUNICATION_CLUSTER_CLUSTER_PARSER_H_
