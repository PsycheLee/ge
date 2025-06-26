/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "auto_fuse_config_parser.h"
#include <regex>
#include <string>
#include <fstream>
#include <unordered_map>
#include "common/checker.h"
#include "mmpa/mmpa_api.h"
namespace ge {
constexpr size_t FLAG_PREFIX_LENGTH = 2;
namespace {
std::string ReplaceDotsWithUnderscores(const std::string &input) {
  std::string result = input;
  for (auto &c : result) {
    if (c == '.') {
      c = '_';
    }
  }
  return result;
}

std::string ConvertToLowerCase(const std::string &input) {
  std::string result = input;
  for (char &c : result) {
    c = std::tolower(static_cast<uint8_t>(c));
  }
  return result;
}

void SetConfigKeyVal(const std::string &key, std::string &value,
                     std::unordered_map<std::string, std::string> &config) {
  // 去除值两端的引号
  constexpr size_t kMarkNum = 2UL;
  if (!value.empty() && value.front() == '"' && value.back() == '"') {
    value = value.substr(1UL, value.length() - kMarkNum);
  }
  const auto got_key = ReplaceDotsWithUnderscores(ConvertToLowerCase(key));
  config[got_key] = value;
  GELOGI("Setting configuration for INI file, key=%s, value=%s\n", got_key.c_str(), value.c_str());
}

std::unordered_map<std::string, std::string> ParseIniFile(const std::string &filename) {
  std::ifstream file(filename);
  if (!file.is_open()) {
    GELOGW("Can not open file[%s]", filename.c_str());
    return {};
  }
  std::unordered_map<std::string, std::string> config;
  // 定义等号左边和右边的正则表达式
  std::regex left_regex(R"([a-zA-Z_.]+)");
  std::regex right_regex(R"(\".*\"|\d+|-)");
  std::string line;
  while (std::getline(file, line)) {
    // 去除行首和行尾的空白字符
    line.erase(0UL, line.find_first_not_of(" \t"));
    line.erase(line.find_last_not_of(" \t") + 1UL);
    // 忽略空行和注释行
    if (line.empty() || line[0] == ';') {
      continue;
    }
    // 查找等号的位置
    size_t equal_pos = line.find('=');
    if (equal_pos != std::string::npos) {
      std::string left_part = line.substr(0UL, equal_pos);
      std::string right_part = line.substr(equal_pos + 1UL);
      // 去除前后空白字符
      left_part.erase(0UL, left_part.find_first_not_of(" \t"));
      left_part.erase(left_part.find_last_not_of(" \t") + 1UL);
      right_part.erase(0UL, right_part.find_first_not_of(" \t"));
      right_part.erase(right_part.find_last_not_of(" \t") + 1UL);
      // 进行正则匹配
      std::smatch left_matched;
      std::smatch right_matched;
      if (std::regex_search(left_part, left_matched, left_regex) &&
          std::regex_search(right_part, right_matched, right_regex)) {
        auto right = right_matched.str();
        SetConfigKeyVal(left_matched.str(), right, config);
      }
    }
  }
  file.close();
  return config;
}
}
std::unordered_map<std::string, std::string> AutoFuseIniConfigParser::Parse() {
  return ParseIniFile(init_file_path_);
}

inline std::vector<std::string> SplitString(const std::string &input, char delimiter) {
  std::vector<std::string> result;
  std::stringstream ss(input);
  std::string token;

  while (std::getline(ss, token, delimiter)) {
    result.push_back(token);
  }

  return result;
}

inline void ParseFlags(const std::string &input, const std::vector<std::string> &white_list,
                       std::unordered_map<std::string, std::string> &res) {
  std::unordered_map<std::string, std::string> tmp_flags;
  auto params = SplitString(input, ';');
  for (const auto &param : params) {
    auto keyValue = SplitString(param, '=');
    if (keyValue.size() == FLAG_PREFIX_LENGTH) {
      std::string key = keyValue[0];
      // 去掉--前缀
      if (key.size() >= FLAG_PREFIX_LENGTH && key[0] == '-' && key[1] == '-') {
        key = key.substr(FLAG_PREFIX_LENGTH);
      }
      tmp_flags[key] = keyValue[1];
    }
  }
  for (const auto &key : white_list) {
    const auto it = tmp_flags.find(key);
    if (it != tmp_flags.cend()) {
      res[key] = it->second;
    }
  }
  return;
}

std::unordered_map<std::string, std::string> AutoFuseEnvConfigParser::Parse() {
  std::unordered_map<std::string, std::string> res;
  const char_t *env_value = nullptr;
  // 解析AUTOFUSE_FLAGS
  MM_SYS_GET_ENV(MM_ENV_AUTOFUSE_FLAGS, env_value);
  if ((env_value != nullptr) && (strlen(env_value) > 0U)) {
    ParseFlags(env_value, flags_config_keys_, res);
  }
  // 解析AUTOFUSE_DFX_FLAGS
  env_value = nullptr;
  MM_SYS_GET_ENV(MM_ENV_AUTOFUSE_DFX_FLAGS, env_value);
  if ((env_value != nullptr) && (strlen(env_value) > 0U)) {
    ParseFlags(env_value, dfx_flags_config_keys_, res);
  }
  return res;
}
}  // namespace ge