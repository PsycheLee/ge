/**
* Copyright (c) Huawei Technologies Co., Ltd. 2025 All rights reserved.
*
* Licensed under the Apache License, Version 2.0 (the "License");
* you may not use this file except in compliance with the License.
* You may obtain a copy of the License at
*
* http://www.apache.org/licenses/LICENSE-2.0
*
* Unless required by applicable law or agreed to in writing, software
* distributed under the License is distributed on an "AS IS" BASIS,
* WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
* See the License for the specific language governing permissions and
* limitations under the License.
 */

#include "auto_fuse_config_utils.h"
namespace ge {
void ForceTilingCaseResult::Clear() {
  is_single_mode = true;
  single_case = -1;
  group_cases.clear();
}

[[nodiscard]] std::string ForceTilingCaseResult::Debug() const {
  std::stringstream ss;
  ss << "ForceTilingCaseResult[is_single_mode(" << is_single_mode << ")";
  if (is_single_mode) {
    ss << ", single_case(" << single_case << ")";
  } else {
    ss << ", group_cases(";
    for (const auto &pair : group_cases) {
      ss << "[" << pair.first << "=" << pair.second << "]";
    }
    ss << ")";
  }
  ss << "]";
  return ss.str();
}

[[nodiscard]] int32_t ForceTilingCaseResult::GetCase(size_t group_id) const {
  if (is_single_mode) {
    return single_case;
  }
  auto it = group_cases.find(group_id);
  if (it != group_cases.cend()) {
    return it->second;
  }
  return -1;
}

ge::Status AttStrategyConfigUtils::ParseForceTilingCase(const std::string &input,
                                                        ForceTilingCaseResult &force_tiling_case) {
  // 检查空输入
  GE_ASSERT_TRUE(!input.empty(), "input is empty");
  // 格式1：检查是否纯数字（单一选择模式）
  bool is_all_digit = true;
  for (ge::char_t c : input) {
    if (!std::isdigit(static_cast<uint8_t>(c))) {
      is_all_digit = false;
      break;
    }
  }
  if (is_all_digit) {
    // 返回单一选择模式结果
    force_tiling_case = {true, std::stoi(input), {}};
    return ge::SUCCESS;
  }
  // 格式2：解析逗号分隔的"gX_Y"模式
  std::map<size_t, int32_t> result_map;
  std::istringstream ss(input);
  std::string token;
  while (std::getline(ss, token, ',')) {
    // 检查基本结构：长度至少4字符，以'g'开头
    constexpr size_t kMinTokenSize = 4UL;
    GE_ASSERT_TRUE(token.size() >= kMinTokenSize && token[0] == 'g', "Invalid token format: %s", token.c_str());
    // 查找下划线位置
    size_t underscore_pos = token.find('_');
    // 1.无下划线, 2.下划线紧接'g'后（缺少组号）, 3.下划线在末尾（缺少case号）)
    GE_ASSERT_TRUE(
        (underscore_pos != std::string::npos) && (underscore_pos != 1UL) && (underscore_pos != token.size() - 1UL),
        "Invalid underscore position in: %s", token.c_str());
    // 提取组号部分（'g'之后到下划线前）
    std::string group_str = token.substr(1UL, underscore_pos - 1UL);
    // 提取case号部分（下划线之后）
    std::string case_str = token.substr(underscore_pos + 1UL);
    // 验证组号/案例号是否为有效数字
    auto is_num = [](const std::string &s) {
      return !s.empty() &&
             std::all_of(s.begin(), s.end(), [](char c) { return std::isdigit(static_cast<unsigned char>(c)); });
    };
    GE_ASSERT_TRUE(is_num(group_str), "group_str is not num, token=%s", token.c_str());
    GE_ASSERT_TRUE(is_num(case_str), "case_str is not num, token=%s", token.c_str());
    int32_t group_id = std::stoi(group_str);
    int32_t case_id = std::stoi(case_str);
    // 检查组号是否重复
    GE_ASSERT_TRUE(result_map.find(static_cast<size_t>(group_id)) == result_map.end(),
                   "Duplicate group ID: %d, token=%s", group_id, token.c_str());
    result_map[static_cast<size_t>(group_id)] = case_id;
  }
  // 返回分组选择模式结果
  force_tiling_case = {false, -1, result_map};
  GELOGD("Got input string: %s, force_tiling_case: %s", input.c_str(), force_tiling_case.Debug().c_str());
  return ge::SUCCESS;
}
}  // namespace ge