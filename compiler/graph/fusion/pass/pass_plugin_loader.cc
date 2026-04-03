/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "pass_plugin_loader.h"

#include <cstdlib>
#include <mutex>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "framework/common/debug/ge_log.h"
#include "framework/common/string_util.h"
#include "register/custom_pass_helper.h"
#include "python_fusion_base_pass_pybind_bridge.h"

namespace ge {
namespace fusion {
namespace {
constexpr const char *kOptionPythonPath = "ge.py_path";
constexpr const char *kOptionPythonPathCompat = "py_path";
constexpr const char *kOptionPythonPassPath = "ge.py_pass_path";
constexpr const char *kOptionPythonPassPathCompat = "py_pass_path";
constexpr const char *kOptionPythonPassModule = "ge.py_pass_module";
constexpr const char *kOptionPythonPassModuleCompat = "py_pass_module";
constexpr const char *kEnvPythonPassPath = "ASCEND_GE_PY_PASS_PATH";

std::vector<std::string> SplitAndTrim(const std::string &raw_value, const char_t delimiter) {
  std::vector<std::string> values;
  if (raw_value.empty()) {
    return values;
  }
  for (auto item : ge::StringUtils::Split(raw_value, delimiter)) {
    ge::StringUtils::Trim(item);
    if (!item.empty()) {
      values.emplace_back(std::move(item));
    }
  }
  return values;
}

std::string JoinStrings(const std::vector<std::string> &items, const std::string &delimiter) {
  return ge::StrJoin(items.begin(), items.end(), delimiter);
}

bool GetOptionValue(const std::map<std::string, std::string> &options,
                    const std::initializer_list<const char *> &keys,
                    std::string &value) {
  for (const auto *key : keys) {
    const auto iter = options.find(key);
    if ((iter != options.cend()) && (!iter->second.empty())) {
      value = iter->second;
      return true;
    }
  }
  return false;
}

PythonPassPluginConfig BuildPythonPassPluginConfig(const std::map<std::string, std::string> &options) {
  PythonPassPluginConfig config;
  std::string raw_value;
  if (GetOptionValue(options, {kOptionPythonPath, kOptionPythonPathCompat}, raw_value)) {
    config.python_paths = SplitAndTrim(raw_value, ':');
  }
  if (GetOptionValue(options, {kOptionPythonPassPath, kOptionPythonPassPathCompat}, raw_value)) {
    config.pass_paths = SplitAndTrim(raw_value, ':');
  }
  if (GetOptionValue(options, {kOptionPythonPassModule, kOptionPythonPassModuleCompat}, raw_value)) {
    config.pass_modules = SplitAndTrim(raw_value, ',');
  }
  return config;
}

bool NeedLoadPythonPasses(const PythonPassPluginConfig &config) {
  if ((!config.python_paths.empty()) || (!config.pass_paths.empty()) || (!config.pass_modules.empty())) {
    return true;
  }
  const auto *env_value = std::getenv(kEnvPythonPassPath);
  return (env_value != nullptr) && (*env_value != '\0');
}

std::string BuildPythonPassPluginSignature(const PythonPassPluginConfig &config) {
  if (!NeedLoadPythonPasses(config)) {
    return "";
  }
  return JoinStrings(config.python_paths, ":") + "|" +
         JoinStrings(config.pass_paths, ":") + "|" +
         JoinStrings(config.pass_modules, ",");
}

class PassPluginLoader {
 public:
  static PassPluginLoader &GetInstance() {
    static PassPluginLoader instance;
    return instance;
  }

  Status Load(const std::map<std::string, std::string> &options) {
    std::lock_guard<std::mutex> lock(mutex_);

    if (load_ref_count_ == 0U) {
      const auto ret = CustomPassHelper::Instance().Load();
      if (ret != SUCCESS) {
        GELOGE(ret, "Load legacy custom pass plugins failed.");
        return ret;
      }
      custom_pass_loaded_ = true;
    }

    const auto config = BuildPythonPassPluginConfig(options);
    const auto signature = BuildPythonPassPluginSignature(config);
    if ((!signature.empty()) && (loaded_python_plugin_signatures_.find(signature) == loaded_python_plugin_signatures_.cend())) {
      const auto ret = RegisterPythonFusionBasePassesFromPlugin(config);
      if (ret != SUCCESS) {
        GELOGE(ret, "Load python fusion base pass plugins failed.");
        if (load_ref_count_ == 0U) {
          (void)CustomPassHelper::Instance().Unload();
          custom_pass_loaded_ = false;
        }
        return ret;
      }
      (void)loaded_python_plugin_signatures_.emplace(signature);
      python_pass_loaded_ = true;
    }

    ++load_ref_count_;
    return SUCCESS;
  }

  Status Unload() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (load_ref_count_ == 0U) {
      return SUCCESS;
    }

    --load_ref_count_;
    if (load_ref_count_ != 0U) {
      return SUCCESS;
    }

    if (python_pass_loaded_) {
      UnloadPythonFusionBasePasses();
      loaded_python_plugin_signatures_.clear();
      python_pass_loaded_ = false;
    }

    if (!custom_pass_loaded_) {
      return SUCCESS;
    }

    custom_pass_loaded_ = false;
    return CustomPassHelper::Instance().Unload();
  }

 private:
  std::mutex mutex_;
  size_t load_ref_count_{0U};
  bool custom_pass_loaded_{false};
  bool python_pass_loaded_{false};
  std::set<std::string> loaded_python_plugin_signatures_;
};
}  // namespace

Status LoadPassPlugins(const std::map<std::string, std::string> &options) {
  return PassPluginLoader::GetInstance().Load(options);
}

Status UnloadPassPlugins() {
  return PassPluginLoader::GetInstance().Unload();
}
}  // namespace fusion
}  // namespace ge
