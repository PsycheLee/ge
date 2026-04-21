/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "codegen_api_param.h"

using namespace codegen;

CodegenApiParamRegistry& CodegenApiParamRegistry::GetInstance() {
  static CodegenApiParamRegistry instance;
  return instance;
}

void CodegenApiParamRegistry::Register(const std::string& graph_name, const std::string& node_name,
                                       CodegenApiParam& api_param) {
  std::unique_lock<std::shared_mutex> lock(mutex_);
  api_param_map_[{graph_name, node_name}] = std::make_unique<CodegenApiParam>(std::move(api_param));
}

void CodegenApiParamRegistry::UnRegister(const std::string& graph_name) {
  std::unique_lock<std::shared_mutex> lock(mutex_);
  auto it = api_param_map_.begin();
  while (it != api_param_map_.end()) {
    if (it->first.first == graph_name) {
      api_param_map_.erase(it);
    } else {
      it++;
    }
  }
}

const CodegenApiParam* CodegenApiParamRegistry::GetApiParam(const std::string& graph_name,
                                                            const std::string& node_name) {
  std::shared_lock<std::shared_mutex> lock(mutex_);
  auto it = api_param_map_.find({graph_name, node_name});
  if (it == api_param_map_.end()) {
    return nullptr;
  }
  return it->second.get();
}
