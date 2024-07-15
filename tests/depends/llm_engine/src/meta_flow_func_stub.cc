/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "flow_func/meta_flow_func.h"
#include "meta_flow_func_stub.h"
#include <map>
#include <mutex>


namespace FlowFunc {
FuncMap &FuncMap::GetInstance() {
  static FuncMap instance;
  return instance;
}
void FuncMap::RegisterFlowFunc(const char *flowFuncName, const FLOW_FUNC_CREATOR_FUNC &func) {
  std::unique_lock<std::mutex> lock(guard_mutex_);
  func_map_[flowFuncName] = func;
}

FLOW_FUNC_CREATOR_FUNC FuncMap::GetFlowFunc(std::string flowFuncName) {
  std::unique_lock<std::mutex> lock(guard_mutex_);
  auto iter = func_map_.find(flowFuncName);
  if(iter == func_map_.end()){
    return nullptr;
  }
  return iter->second;
}


//extern std::map<std::string, FlowFunc::FLOW_FUNC_CREATOR_FUNC> g_func_map;
std::mutex guard_mutex;
FLOW_FUNC_VISIBILITY bool RegisterFlowFunc(const char *flowFuncName, const FLOW_FUNC_CREATOR_FUNC &func) noexcept{
    FuncMap::GetInstance().RegisterFlowFunc(flowFuncName, func);
    return true;
}

int32_t MetaFlowFunc::Init() {
  return 0;
}

/**
 * @brief flow func proc func.
 * @param inputMsgs input msgs
 * @return FLOW_FUNC_SUCCESS:success, other: failed.
 * If an unrecoverable exception occurs, return error.
 * others can call SetRetCode to out tensor, than return success.
 * if return success, schedule will be break.
 */
int32_t MetaFlowFunc::Proc(const std::vector<std::shared_ptr<FlowMsg>> &inputMsgs) {
  return 0;
}
}  // namespace FlowFunc
