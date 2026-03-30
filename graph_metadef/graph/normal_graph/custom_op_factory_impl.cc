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
#include "framework/common/types.h"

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

BaseCustomOp *CustomOpFactoryImpl::CreateCustomOp(const AscendString &op_type) {
  const std::lock_guard<std::mutex> lock(mu_);
  if (const auto it = custom_ops_.find(op_type); it != custom_ops_.cend()) {
    GELOGD("[CUSTOM OP] custom_op %s already created .", op_type.GetString());
    return it->second.get();
  }
  if (const auto op_creator_it = custom_op_creators_.find(op_type); op_creator_it != custom_op_creators_.cend()) {
    if (op_creator_it->second == nullptr) {
      GELOGE(GRAPH_PARAM_INVALID, "[Check][Param] custom op creator for %s is null.", op_type.GetString());
      return nullptr;
    }
    auto base_custom_op = op_creator_it->second();
    auto [ops_it, success] = custom_ops_.emplace(op_type, std::move(base_custom_op));
    if (success) {
      return ops_it->second.get();
    }
    GELOGW("[CUSTOM OP] custom op instance found, get failed for %s.", op_type.GetString());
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

CustomOpFactoryImpl::CustomOpFactoryImpl() = default;
} // namespace ge