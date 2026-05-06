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

#ifndef GE_FRAMEWORK_RUNTIME_DUMP_DUMP_CONFIG_H_
#define GE_FRAMEWORK_RUNTIME_DUMP_DUMP_CONFIG_H_

#include <cstdint>
#include <string>
#include <unordered_set>
#include <mutex>

namespace ge {
namespace dump {

class DumpConfig {
 public:
  static DumpConfig& Instance();

  // 开关
  bool IsDataDumpEnabled() const;
  bool IsExceptionDumpEnabled() const;
  bool IsOverflowDumpEnabled() const;

  void SetDataDumpEnabled(bool enabled);
  void SetExceptionDumpEnabled(bool enabled);
  void SetOverflowDumpEnabled(bool enabled);

  // 配置项
  const std::string& GetDumpPath() const;
  const std::string& GetDumpStep() const;
  const std::string& GetDumpMode() const;
  const std::string& GetDumpData() const;
  const std::unordered_set<std::string>& GetOpList() const;

  void SetDumpPath(const std::string& path);
  void SetDumpStep(const std::string& step);
  void SetDumpMode(const std::string& mode);
  void SetDumpData(const std::string& data);
  void SetOpList(const std::unordered_set<std::string>& op_list);

  // 重置配置
  void Reset();

 private:
  DumpConfig() = default;
  ~DumpConfig() = default;

  mutable std::mutex mutex_;

  bool data_dump_enabled_ = false;
  bool exception_dump_enabled_ = false;
  bool overflow_dump_enabled_ = false;

  std::string dump_path_;
  std::string dump_step_;
  std::string dump_mode_;
  std::string dump_data_;
  std::unordered_set<std::string> op_list_;
};

}  // namespace dump
}  // namespace ge

#endif  // GE_COMMON_DUMP_DUMP_CONFIG_H_
