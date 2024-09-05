/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "base_executor_profiler.h"
#include "core/builder/node_types.h"
#include "subscriber/subscriber_utils.h"
namespace gert {
namespace {
constexpr size_t kInvalidHashId = 0UL;
constexpr const char *kUnknownNodeName = "UnknownNodeName";
}
void BaseExecutorProfiler::InitNameAndTypeWithHash(const ExecutionData &execution_data) {
  if (is_str_to_hash_inited_) {
    return;
  }
  (void)InitNameAndTypeWithHash(execution_data, prof_extend_infos_);
  is_str_to_hash_inited_ = true;
}

ge::graphStatus BaseExecutorProfiler::InitNameAndTypeWithHash(const ExecutionData &execution_data,
                                                              std::vector<ProfExtendInfo> &prof_extend_infos) const {
  prof_extend_infos.resize(execution_data.base_ed.node_num, ProfExtendInfo{});
  for (size_t i = 0UL; i < execution_data.base_ed.node_num; ++i) {
    const auto node = execution_data.base_ed.nodes[i];
    const auto kernel_extend_info =
        static_cast<const KernelExtendInfo *>(node->context.kernel_extend_info);
    if (kernel_extend_info == nullptr) {
      continue;
    }
    auto kernel_type = kernel_extend_info->GetKernelType();
    uint64_t type_hash_id = kInvalidHashId;
    if (SubscriberUtils::IsNodeNeedProf(kernel_type)) {
      type_hash_id = MsprofGetHashId(kernel_type, strlen(kernel_type));
    }
    GE_ASSERT_TRUE(node->node_id < execution_data.base_ed.node_num);
    prof_extend_infos[node->node_id].kernel_type_idx = type_hash_id;

    const auto compute_node_info =
        static_cast<const ComputeNodeInfo *>(execution_data.base_ed.nodes[i]->context.compute_node_info);
    uint64_t name_hash_id = kInvalidHashId;
    uint64_t node_type_hash_id = kInvalidHashId;
    if (compute_node_info == nullptr) {
      node_type_hash_id = MsprofGetHashId(kUnknownNodeName, strlen(kUnknownNodeName));
      name_hash_id = MsprofGetHashId(kUnknownNodeName, strlen(kUnknownNodeName));
    } else {
      const auto &node_type = compute_node_info->GetNodeType();
      node_type_hash_id = MsprofGetHashId(node_type, strlen(node_type));
      const auto &node_name = compute_node_info->GetNodeName();
      name_hash_id = MsprofGetHashId(node_name, strlen(node_name));
      const char *atomic_suffix[] = {"_MemSet", "_AtomicClean"};
      for (size_t j = 0; j < sizeof(atomic_suffix) / sizeof(atomic_suffix[0]); ++j) {
        const char *find_pos = strstr(node_name, atomic_suffix[j]);
        if (find_pos != nullptr) {
          std::string tmp = std::string(node_name).substr(0UL, find_pos - node_name);
          prof_extend_infos[node->node_id].origin_name_hash_for_hash = MsprofGetHashId(tmp.c_str(), tmp.length());
          break;
        }
      }
    }
    prof_extend_infos[node->node_id].node_name_idx = name_hash_id;
    prof_extend_infos[node->node_id].node_type_idx = node_type_hash_id;
  }
  return ge::SUCCESS;
}
}
