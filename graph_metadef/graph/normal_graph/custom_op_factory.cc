/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <map>
#include <memory>
#include <mutex>

#include "graph/custom_op_factory.h"
#include "debug/ge_log.h"

namespace ge {
namespace {
std::map<AscendString, BaseOpCreator> &GetCustomOpCreators() {
  static std::map<AscendString, BaseOpCreator> custom_op_creators;
  return custom_op_creators;
}

std::map<AscendString, std::unique_ptr<BaseCustomOp>> &GetCustomOps() {
  static std::map<AscendString, std::unique_ptr<BaseCustomOp>> custom_ops;
  return custom_ops;
}

std::mutex &GetCustomOpFactoryMutex() {
  static std::mutex mu;
  return mu;
}
}  // namespace

graphStatus CustomOpFactory::RegisterCustomOpCreator(const AscendString &op_type, const BaseOpCreator &op_creator) {
  const std::lock_guard<std::mutex> lk(GetCustomOpFactoryMutex());
  auto &custom_op_creators = GetCustomOpCreators();
  const auto it = custom_op_creators.find(op_type);
  if (it != custom_op_creators.cend()) {
    GELOGW("[CUSTOM OP] custom op creator for %s already exist.", op_type.GetString());
    return GRAPH_FAILED;
  }
  (void)custom_op_creators.emplace(op_type, op_creator);
  GELOGI("[CUSTOM OP] register custom operator creator for %s.", op_type.GetString());
  return GRAPH_SUCCESS;
}

BaseCustomOp *CustomOpFactory::CreateOrGetCustomOp(const AscendString &op_type) {
  const std::lock_guard<std::mutex> lk(GetCustomOpFactoryMutex());
  auto &custom_ops = GetCustomOps();
  if (const auto it = custom_ops.find(op_type); it != custom_ops.cend()) {
    GELOGD("[CUSTOM OP] custom_op %s already created .", op_type.GetString());
    return it->second.get();
  }
  auto &custom_op_creators = GetCustomOpCreators();
  if (const auto op_creator_it = custom_op_creators.find(op_type); op_creator_it != custom_op_creators.cend()) {
    if (op_creator_it->second == nullptr) {
      GELOGE(GRAPH_PARAM_INVALID, "[Check][Param] custom op creator for %s is null.", op_type.GetString());
      return nullptr;
    }
    auto base_custom_op = op_creator_it->second();
    auto [ops_it, success] = custom_ops.emplace(op_type, std::move(base_custom_op));
    if (success) {
      return ops_it->second.get();
    }
    GELOGW("[CUSTOM OP] custom op instance found, get failed for %s.", op_type.GetString());
  }
  GELOGW("[CUSTOM OP] get custom operator creator failed for %s.", op_type.GetString());
  return nullptr;
}

graphStatus CustomOpFactory::GetAllRegisteredOps(std::vector<AscendString> &all_registered_ops) {
  const std::lock_guard<std::mutex> lk(GetCustomOpFactoryMutex());
  for (const auto &op_creator : GetCustomOpCreators()) {
    all_registered_ops.push_back(op_creator.first);
  }
  return GRAPH_SUCCESS;
}

bool CustomOpFactory::IsExistOp(const AscendString &op_type) {
  const std::lock_guard<std::mutex> lk(GetCustomOpFactoryMutex());
  return GetCustomOpCreators().find(op_type) != GetCustomOpCreators().end();
}

void CustomOpFactory::Clear() {
  const std::lock_guard<std::mutex> lk(GetCustomOpFactoryMutex());
  GetCustomOps().clear();
  GetCustomOpCreators().clear();
}

CustomOpCreatorRegister::CustomOpCreatorRegister(const AscendString &operator_type, BaseOpCreator const &op_creator) {
  (void)CustomOpFactory::RegisterCustomOpCreator(operator_type, op_creator);
}
}  // namespace ge
