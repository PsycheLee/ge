/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "framework/common/helper/model_helper.h"
#include "external/graph/custom_op.h"
#include "graph/custom_op_factory.h"

namespace ge {
Status ModelHelper::CollectUsedCustomOpTypes(const GeRootModelPtr &ge_root_model,
                                             std::set<std::string> &used_custom_op_types) const {
  if (ge_root_model->GetRootGraph() != nullptr) {
    const auto &root_graph = ge_root_model->GetRootGraph();
    for (const auto &node : root_graph->GetAllNodes()) {
      const std::string op_type = node->GetType();
      if (CustomOpFactory::IsExistOp(AscendString(op_type.c_str()))) {
        used_custom_op_types.insert(op_type);
      }
    }
  }

  const auto &subgraph_map = ge_root_model->GetSubgraphInstanceNameToModel();
  for (const auto &subgraph_pair : subgraph_map) {
    const auto &ge_model = subgraph_pair.second;
    if (ge_model == nullptr || ge_model->GetGraph() == nullptr) {
      continue;
    }
    const auto &graph = ge_model->GetGraph();
    if (graph == ge_root_model->GetRootGraph()) {
      continue;
    }
    for (const auto &node : graph->GetAllNodes()) {
      const std::string op_type = node->GetType();
      if (CustomOpFactory::IsExistOp(AscendString(op_type.c_str()))) {
        used_custom_op_types.insert(op_type);
      }
    }
  }
  return SUCCESS;
}

Status ModelHelper::SerializeCustomOpKernel(PortableOp *serializable_op, const std::string &op_type_str,
                                            std::vector<uint8_t> &merged_kernels) {
  if (serializable_op == nullptr) {
    GELOGE(FAILED, "[Save][CustomKernelsPartition] serializable custom op is null, op_type:%s", op_type_str.c_str());
    return FAILED;
  }

  std::vector<uint8_t> kernel_bin;
  const auto ret = serializable_op->Serialize(kernel_bin);
  if (ret != GRAPH_SUCCESS) {
    GELOGE(ret, "[Save][CustomKernelsPartition] serialize failed, op_type:%s", op_type_str.c_str());
    return ret;
  }

  GELOGI("[CUSTOM OP] serialize custom kernel, op_type:%s, kernel_bin_size:%zu, merged_size_before:%zu",
         op_type.GetString(), kernel_bin.size(), merged_kernels.size());

  if (kernel_bin.empty()) {
    GELOGI("[CUSTOM OP] serialize custom kernel got empty bin, skip append, op_type:%s", op_type.GetString());
    return SUCCESS;
  }

  const std::string kernel_name = op_type_str;
  CustomKernelItemHeader header;
  header.magic = kCustomKernelItemMagic;
  header.name_len = static_cast<uint32_t>(kernel_name.size());
  header.bin_len = static_cast<uint32_t>(kernel_bin.size());

  GELOGI("[CUSTOM OP] append custom kernel item, op_type:%s, name_len:%u, bin_len:%u, entry_size:%zu",
         op_type.GetString(), header.name_len, header.bin_len,
         sizeof(CustomKernelItemHeader) + kernel_name.size() + kernel_bin.size());

  const auto *header_ptr = reinterpret_cast<const uint8_t *>(&header);
  merged_kernels.insert(merged_kernels.end(), header_ptr, header_ptr + sizeof(header));
  merged_kernels.insert(merged_kernels.end(), kernel_name.begin(), kernel_name.end());
  merged_kernels.insert(merged_kernels.end(), kernel_bin.begin(), kernel_bin.end());
  GELOGI("[CUSTOM OP] append custom kernel item done, op_type:%s, merged_size_after:%zu",
         op_type.GetString(), merged_kernels.size());
  return SUCCESS;
}

Status ModelHelper::SaveCustomKernelsPartition(std::shared_ptr<OmFileSaveHelper> &om_file_save_helper,
                                               const GeRootModelPtr &ge_root_model) {
  std::set<std::string> used_custom_op_types;
  GE_ASSERT_SUCCESS(CollectUsedCustomOpTypes(ge_root_model, used_custom_op_types));

  if (used_custom_op_types.empty()) {
    GELOGI("[CUSTOM OP] No custom ops used in graph, skip saving custom kernels partition.");
    return SUCCESS;
  }

  bool has_serializable_custom_op = false;
  bool has_non_serializable_custom_op = false;
  std::vector<std::pair<std::string, PortableOp *>> serializable_ops;
  std::vector<std::unique_ptr<BaseCustomOp>> serializable_op_owners;
  serializable_ops.reserve(used_custom_op_types.size());
  serializable_op_owners.reserve(used_custom_op_types.size());
  for (const auto &op_type_str : used_custom_op_types) {
    auto op = CustomOpFactory::CreateCustomOp(AscendString(op_type_str.c_str()));
    if (op == nullptr) {
      GELOGE(FAILED, "[Save][CustomKernelsPartition] create custom op failed, op_type:%s", op_type_str.c_str());
      return FAILED;
    }
    auto *serializable_op = dynamic_cast<PortableOp *>(op.get());
    if (serializable_op == nullptr) {
      has_non_serializable_custom_op = true;
    } else {
      has_serializable_custom_op = true;
      serializable_ops.emplace_back(op_type_str, serializable_op);
      serializable_op_owners.emplace_back(std::move(op));
    }
    if (has_serializable_custom_op && has_non_serializable_custom_op) {
      GELOGE(FAILED,
             "[Save][CustomKernelsPartition] graph contains both serializable and non-serializable custom ops.");
      return FAILED;
    }
  }

  std::vector<uint8_t> merged_kernels;
  for (const auto &serializable_op : serializable_ops) {
    GE_ASSERT_SUCCESS(SerializeCustomOpKernel(serializable_op.second, serializable_op.first, merged_kernels));
  }

  if (merged_kernels.empty()) {
    GELOGI("[CUSTOM OP] no custom kernels serialized, skip saving custom_kernels partition.");
    return SUCCESS;
  }

  GELOGI("[CUSTOM OP] custom kernels partition size:%zu", merged_kernels.size());
  return om_file_save_helper->AddOwnedPartition(ModelPartitionType::CUSTOM_KERNELS, std::move(merged_kernels), 0U);
}

Status ModelHelper::LoadCustomKernels(const OmFileLoadHelper &om_load_helper) const {
  ModelPartition custom_kernel_partition;
  if (om_load_helper.GetModelPartition(ModelPartitionType::CUSTOM_KERNELS, custom_kernel_partition, 0U) != SUCCESS) {
    GELOGI("[CUSTOM OP] custom kernels partition not found, skip load.");
    return SUCCESS;
  }

  if ((custom_kernel_partition.data == nullptr) || (custom_kernel_partition.size == 0U)) {
    GELOGI("[CUSTOM OP] custom kernels partition is empty, skip load.");
    return SUCCESS;
  }

  GE_CHK_STATUS_RET(CustomOpFactory::LoadCustomKernelsPartition(custom_kernel_partition.data,
                                                                 custom_kernel_partition.size),
                    "Load custom kernels partition failed.");
  return SUCCESS;
}
}  // namespace ge
