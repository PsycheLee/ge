/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_CXX_COMPILER_GRAPH_OPTIMIZE_AUTOFUSE_POST_PROCESS_SCHEDULER_ADAPTER_ADAPTION_SERIALIZE_ASC_BACKEND_H_
#define AIR_CXX_COMPILER_GRAPH_OPTIMIZE_AUTOFUSE_POST_PROCESS_SCHEDULER_ADAPTER_ADAPTION_SERIALIZE_ASC_BACKEND_H_
#include <regex>
#include "common/checker.h"
#include "utils/autofuse_utils.h"
#include "graph/utils/hash_utils.h"

namespace ge {
namespace asc_adapt {
inline Status SerilizeAscBackendNode(const ComputeGraphPtr &graph) {
  for (const auto &node : graph->GetDirectNode()) {
    if (!BackendUtils::IsBackendFuseNode(node)) {
      continue;
    }

    auto op_desc = node->GetOpDesc();
    GE_ASSERT_NOTNULL(op_desc);
    auto node_ptr = node.get();
    GE_ASSERT_TRUE(op_desc->SetExtAttr(
        "_extra_param_builder", std::function<std::string()>([node_ptr]() -> std::string {
          std::string output;
          if (AutofuseUtils::SerilizeAscBackend(node_ptr, output) != SUCCESS) {
            GELOGE(FAILED, "node:%s(%s) serilize failed.", node_ptr->GetName().c_str(), node_ptr->GetType().c_str());
            return std::string("");
          }
          return output;
        })));
    GE_ASSERT_TRUE(op_desc->SetExtAttr(
        "_hashed_extra_param_builder", std::function<std::string(std::string)>([](std::string output) -> std::string {
          // 去除字符中name字段对应的值（graph_name、op_name）便于缓存复用,正则表达式模式：匹配name:及其后值
          std::regex pattern(R"(\bname\s*:\s*\\*"[^"]*")");

          // 使用 std::regex_replace 替换匹配的键值对为空字符串
          std::string output_exclude_name = std::regex_replace(output, pattern, "");

          // 根据除掉name后的json生成hash
          return std::to_string(ge::HashUtils::HashCombine(ge::HashUtils::MultiHash(), output_exclude_name));
        })));
  }
  return SUCCESS;
}
}  // namespace asc_adapt
}  // namespace ge
#endif  // AIR_CXX_COMPILER_GRAPH_OPTIMIZE_AUTOFUSE_POST_PROCESS_SCHEDULER_ADAPTER_ADAPTION_SERIALIZE_ASC_BACKEND_H_