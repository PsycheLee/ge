/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2024 All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "gen_api_tiling.h"
#include <set>
#include "graph/node.h"
#include "common/checker.h"
#include "base/base_types.h"
#include "api_tiling_gen/api_tiling_gen_register.h"

namespace att {
ge::Status GetApiTilingInfo(const uint32_t tiling_case_id, const ApiTilingParams &params,
                            std::map<std::string, NodeApiTilingCode> &node_name_to_api_code) {
  // 遍历图上的节点，判断节点是否需要tiling
  for (const auto &node : params.graph.GetAllNodes()) {
    // 判断节点是否需要tiling
    const auto node_type = node->GetType();
    GE_ASSERT_NOTNULL(node, "Get graph node failed.");
    // 优先注册自动融合场景的高阶API
    if (ApiTilingGenRegistry::Instance().IsApiTilingRegistered(node_type)) {
      AutofuseApiTilingGenerator generator(params.graph, node, params.tiling_data_type, tiling_case_id);
      GE_ASSERT_SUCCESS(generator.Generate(),
                        "Generate api tiling code failed, graph[%s], node[%s] tiling data type[%s]",
                        params.graph.GetName().c_str(), node->GetName().c_str(), params.tiling_data_type.c_str());
      node_name_to_api_code[node->GetName()].function_invoke = generator.GetFuncInvoke();
      node_name_to_api_code[node->GetName()].function_impl = generator.GetFuncImpl();
      node_name_to_api_code[node->GetName()].head_files = generator.GetHeadFiles();
      continue;
    }
  }
  return ge::SUCCESS;
}
}  // namespace att
