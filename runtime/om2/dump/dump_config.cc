/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify
 * it under the terms and conditions of the CANN Open Software License
 * Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file
 * except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY
 * KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO
 * NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of
 * the License.
 */

#include "framework/runtime/dump/dump_config.h"

namespace ge {
namespace dump {

DumpConfig& DumpConfig::Instance() {
  static DumpConfig instance;
  return instance;
}

bool DumpConfig::IsDataDumpEnabled() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return data_dump_enabled_;
}

bool DumpConfig::IsExceptionDumpEnabled() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return exception_dump_enabled_;
}

bool DumpConfig::IsOverflowDumpEnabled() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return overflow_dump_enabled_;
}

void DumpConfig::SetDataDumpEnabled(bool enabled) {
  std::lock_guard<std::mutex> lock(mutex_);
  data_dump_enabled_ = enabled;
}

void DumpConfig::SetExceptionDumpEnabled(bool enabled) {
  std::lock_guard<std::mutex> lock(mutex_);
  exception_dump_enabled_ = enabled;
}

void DumpConfig::SetOverflowDumpEnabled(bool enabled) {
  std::lock_guard<std::mutex> lock(mutex_);
  overflow_dump_enabled_ = enabled;
}

const std::string& DumpConfig::GetDumpPath() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return dump_path_;
}

const std::string& DumpConfig::GetDumpStep() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return dump_step_;
}

const std::string& DumpConfig::GetDumpMode() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return dump_mode_;
}

const std::string& DumpConfig::GetDumpData() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return dump_data_;
}

const std::unordered_set<std::string>& DumpConfig::GetOpList() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return op_list_;
}

void DumpConfig::SetDumpPath(const std::string& path) {
  std::lock_guard<std::mutex> lock(mutex_);
  dump_path_ = path;
}

void DumpConfig::SetDumpStep(const std::string& step) {
  std::lock_guard<std::mutex> lock(mutex_);
  dump_step_ = step;
}

void DumpConfig::SetDumpMode(const std::string& mode) {
  std::lock_guard<std::mutex> lock(mutex_);
  dump_mode_ = mode;
}

void DumpConfig::SetDumpData(const std::string& data) {
  std::lock_guard<std::mutex> lock(mutex_);
  dump_data_ = data;
}

void DumpConfig::SetOpList(const std::unordered_set<std::string>& op_list) {
  std::lock_guard<std::mutex> lock(mutex_);
  op_list_ = op_list;
}

void DumpConfig::Reset() {
  std::lock_guard<std::mutex> lock(mutex_);
  data_dump_enabled_ = false;
  exception_dump_enabled_ = false;
  overflow_dump_enabled_ = false;
  dump_path_.clear();
  dump_step_.clear();
  dump_mode_.clear();
  dump_data_.clear();
  op_list_.clear();
}

}  // namespace dump
}  // namespace ge
