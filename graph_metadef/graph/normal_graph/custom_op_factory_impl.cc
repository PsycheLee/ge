/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "graph/custom_op_factory_impl.h"

#include "debug/ge_log.h"
#include "common/util/mem_utils.h"

namespace ge {
Status CustomOpFactoryImpl::RegisterCustomOpCreator(const AscendString &op_type, const BaseOpCreator &op_creator) {
  const std::lock_guard<std::mutex> lock(mu_);
  if (op_creator == nullptr) {
    GELOGE(GRAPH_PARAM_INVALID, "[Check][Param] custom op creator for %s is null.", op_type.GetString());
    return GRAPH_PARAM_INVALID;
  }
  const auto it = custom_op_creators_.find(op_type);
  if (it != custom_op_creators_.cend()) {
    GELOGW("[CUSTOM OP] custom op creator for %s already exist.", op_type.GetString());
    return GRAPH_FAILED;
  }
  (void)custom_op_creators_.emplace(op_type, op_creator);
  GELOGI("[CUSTOM OP] register custom operator creator for %s.", op_type.GetString());
  return GRAPH_SUCCESS;
}

std::unique_ptr<BaseCustomOp> CustomOpFactoryImpl::CreateCustomOp(const AscendString &op_type) {
  const std::lock_guard<std::mutex> lock(mu_);
  const auto it = custom_op_creators_.find(op_type);
  if (it != custom_op_creators_.cend()) {
    if (it->second == nullptr) {
      GELOGE(GRAPH_PARAM_INVALID, "[Check][Param] custom op creator for %s is null.", op_type.GetString());
      return nullptr;
    }
    return it->second();
  }
  GELOGW("[CUSTOM OP] get custom operator creator failed for %s.", op_type.GetString());
  return nullptr;
}
Status CustomOpFactoryImpl::GetAllRegisteredOps(std::vector<AscendString> &all_registered_ops) {
  const std::lock_guard<std::mutex> lock(mu_);
  for (const auto &op_creator : custom_op_creators_) {
    all_registered_ops.push_back(op_creator.first);
  }
  return GRAPH_SUCCESS;
}

bool CustomOpFactoryImpl::IsExistOp(const AscendString &op_type) {
  const std::lock_guard<std::mutex> lock(mu_);
  return custom_op_creators_.find(op_type) != custom_op_creators_.end();
}

graphStatus CustomOpFactoryImpl::LoadCustomKernelsPartition(const uint8_t *data, size_t len) {
  if ((data == nullptr) || (len == 0U)) {
    GELOGE(GRAPH_PARAM_INVALID, "[Check][Data] custom kernels partition data is invalid, data %p, len %zu.", data,
           len);
    return GRAPH_PARAM_INVALID;
  }

  std::vector<BaseOpCreator> creators;
  {
    const std::lock_guard<std::mutex> lock(mu_);
    for (const auto &pair : custom_op_creators_) {
      creators.emplace_back(pair.second);
    }
  }

  if (creators.empty()) {
    GELOGI("[CUSTOM OP] no registered custom op creator, skip loading custom kernels partition.");
    return GRAPH_SUCCESS;
  }

  for (const auto &creator : creators) {
    if (creator == nullptr) {
      GELOGW("[CUSTOM OP] custom op creator is null, skip loading custom kernels partition for this creator.");
      continue;
    }

    auto op = creator();
    if (op == nullptr) {
      GELOGW("[CUSTOM OP] create custom op failed when loading custom kernels partition, skip.");
      continue;
    }

    auto serializable_op = dynamic_cast<SerializableCustomOp *>(op.get());
    if (serializable_op == nullptr) {
      GELOGI("[CUSTOM OP] custom op has no serializable capability, skip loading custom kernels partition.");
      continue;
    }

    const auto ret = serializable_op->Deserialize(data, len);
    if (ret != GRAPH_SUCCESS) {
      GELOGE(ret, "[Load][CustomKernelsPartition] deserialize custom kernels partition failed.");
      return ret;
    }
  }

  GELOGI("[CUSTOM OP] load custom kernels partition success.");
  return GRAPH_SUCCESS;
}

CustomOpFactoryImpl::CustomOpFactoryImpl() = default;
} // namespace ge