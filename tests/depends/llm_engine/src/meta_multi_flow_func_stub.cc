/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "flow_func/meta_multi_func.h"
#include "flow_func/ascend_string.h"
#include "meta_multi_flow_func_stub.h"
#include "ge_log.h"
#include <map>

#include <mutex>
namespace FlowFunc {
std::unique_ptr<FlowFuncManager> FlowFuncManager::instance_;
bool RegisterMultiFunc(const char *flow_func_name, const MULTI_FUNC_CREATOR_FUNC &func) noexcept {
  if (flow_func_name == nullptr) {
    GELOGE(ge::FAILED, "flowfunc name is nullptr");
    return false;
  }
  if (func == nullptr) {
    GELOGE(ge::FAILED, "func is null, flow func name:%s.", flow_func_name);
    return false;
  }
  GELOGI("RegisterMultiFunc :%s.", flow_func_name);
  FlowFuncManager::GetInstance().Register(flow_func_name, func);
  return true;
}

FlowFuncManager::~FlowFuncManager() {
  std::unique_lock<std::mutex> lock(guard_mutex_);
  func_map_.clear();
  multi_func_map_.clear();
}

FlowFuncManager &FlowFuncManager::GetInstance() {
  if (instance_ != nullptr) {
    return *instance_;
  }
  static FlowFuncManager instance;
  return instance;
}

std::shared_ptr<FlowFunc::MetaFlowFunc> FlowFuncManager::GetFlowFunc(const std::string &name) {
  std::unique_lock<std::mutex> lock(guard_mutex_);
  if (func_map_.find(name) != func_map_.end()) {
    return func_map_[name]();
  }
  return nullptr;
}

void FlowFuncManager::Register(const std::string &flow_func_name, const FLOW_FUNC_CREATOR_FUNC &func) {
  std::unique_lock<std::mutex> lock(guard_mutex_);
  if (func_map_.count(flow_func_name) != 0U) {
    GELOGW("%s flow func creator is already exist", flow_func_name.c_str());
    return;
  }
  func_map_[flow_func_name] = func;
  GEEVENT("func: %s register successful", flow_func_name.c_str());
}

void FlowFuncManager::Register(const std::string &flow_func_name, const MULTI_FUNC_CREATOR_FUNC &multi_func) {
  std::unique_lock<std::mutex> lock(guard_mutex_);
  if (multi_func_map_.count(flow_func_name) != 0U) {
    GELOGW("%s multi flow func creator is already exist!", flow_func_name.c_str());
    return;
  }
  multi_func_map_[flow_func_name] = multi_func;
  GEEVENT("multi_func: %s register successful", flow_func_name.c_str());
}

MULTI_FUNC_CREATOR_FUNC FlowFuncManager::GetMultiFlowFunc(const std::string &name) {
  std::unique_lock<std::mutex> lock(guard_mutex_);
  std::map<AscendString, PROC_FUNC_WITH_CONTEXT> proc_func_list;
  std::unique_lock<std::mutex> guard_mutex_;
  auto creater_iter = multi_func_map_.find(name);
  if (creater_iter == multi_func_map_.cend()) {
    GELOGE(ge::FAILED, "flow func: %s is not registered in multi flow func", name.c_str());
    return nullptr;
  }
  GELOGI("GetMultiFlowFunc :%s success", name.c_str());
  return creater_iter->second;
}

const char *MetaParamsChild::GetName() const {
  return "MetaParamsChild";
}

std::shared_ptr<const AttrValue> MetaParamsChild::GetAttr(const char *attrName) const {
  auto it = attrMap_.find(attrName);
  if (it != attrMap_.end()) {
    return it->second;
  }
  return nullptr;
}

int32_t MetaParamsChild::SetAttr(const char *attrName, const std::shared_ptr<AttrValue> &value) {
  attrMap_[attrName] = value;
  return 0;
}

void MetaParamsChild::SetInitParam(const char *attr_name, const AscendString &value) {
  attrMap_[attr_name] = std::make_shared<MockAscendStringAttrValue>(value);
}

void MetaParamsChild::SetInitParam(const char *attr_name, const std::vector<AscendString> &value) {
  attrMap_[attr_name] = std::make_shared<MockAscendStringVectorAttrValue>(value);
}

void MetaParamsChild::SetInitParam(const char *attr_name, const int64_t &value) {
  attrMap_[attr_name] = std::make_shared<MockInt64AttrValue>(value);
}

void MetaParamsChild::SetInitParam(const char *attr_name, const std::vector<int64_t> &value) {
  attrMap_[attr_name] = std::make_shared<MockInt64VectorAttrValue>(value);
}

void MetaParamsChild::SetInitParam(const char *attr_name, const float &value) {
  attrMap_[attr_name] = std::make_shared<MockFloatAttrValue>(value);
}

void MetaParamsChild::SetInitParam(const char *attr_name, const std::vector<float> &value) {
  attrMap_[attr_name] = std::make_shared<MockFloatVectorAttrValue>(value);
}

void MetaParamsChild::SetInitParam(const char *attr_name, const bool &value) {
  attrMap_[attr_name] = std::make_shared<MockBoolAttrValue>(value);
}

void MetaParamsChild::SetInitParam(const char *attr_name, const std::vector<bool> &value) {
  GELOGI("SetInitParam std::vector<bool> &value ");
  attrMap_[attr_name] = std::make_shared<MockBoolVectorAttrValue>(value);
}

void MetaParamsChild::SetInitParam(const char *attr_name, const ge::DataType &value) {
  attrMap_[attr_name] = std::make_shared<MockDataTypeAttrValue>(value);
}

void MetaParamsChild::SetInitParam(const char *attr_name, const std::vector<ge::DataType> &value) {
  attrMap_[attr_name] = std::make_shared<MockDataTypeVectorAttrValue>(value);
}

size_t MetaParamsChild::GetInputNum() const {
  return 0;
}

size_t MetaParamsChild::GetOutputNum() const {
  return 0;
}

const char *MetaParamsChild::GetWorkPath() const {
  return "";
}
int32_t MetaParamsChild::GetRunningDeviceId() const {
  return 0;
}

FlowFuncLogger &FlowFuncLogger::GetLogger(FlowFuncLogType type) {
  static FlowFuncLoggerChild instance;
  printf("FlowFuncLogger::GetLogger");
  return instance;
}

const char *FlowFuncLogger::GetLogExtHeader() {
  return "FlowFuncLogger";
}

uint64_t FlowMsg::GetTransactionId() const {
  return 0UL;
}
}
