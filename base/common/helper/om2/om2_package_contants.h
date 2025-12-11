/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef BASE_COMMON_HELPER_OM2_CONTANTS_H
#define BASE_COMMON_HELPER_OM2_CONTANTS_H

#include <sstream>
#include <string>
#include <array>

namespace ge {
#define FORALL_OM2_CONSTANTS(DO)                                  \
  DO(OM2_ARCHIVE_VERSION, "om2_version")                          \
  DO(OM2_ARCHIVE_VERSION_VALUE, "0")                              \
  DO(OM2_MODEL_NUM, "model_num")                                  \
  DO(OM2_ATC_COMMAND, "atc_command")                              \
  DO(OM2_MANIFEST_PATH, "manifest.json")                          \
  DO(OM2_DATA_DIR, "data/")                                       \
  DO(OM2_MODEL_DIR_FORMAT, "data/model_{}/")                      \
  DO(OM2_MODEL_META_PATH_FORMAT, "data/model_{}/model_meta.json") \
  DO(OM2_RUNTIME_DIR_FORMAT, "data/model_{}/runtime/")            \
  DO(OM2_KERNELS_DIR_FORMAT, "data/kernels_{}/")                  \
  DO(OM2_CONSTANTS_DIR, "data/constants/")                        \
  DO(OM2_CONSTANTS_FILE_PREFIX, "constant_")                      \
  DO(OM2_CONSTANTS_CONFIG_PATH_FORMAT, "data/constants/model_{}_constants_config.json")

#define DEFINE_OM2_CONST(name, value) inline constexpr const char *name = value;
FORALL_OM2_CONSTANTS(DEFINE_OM2_CONST)
#undef DEFINE_OM2_CONST

template <typename... Args>
std::string FormatOm2Path(const std::string &fmt, Args &&...args) {
  std::ostringstream oss;
  const char *p = fmt.c_str();
  size_t idx = 0;
  std::array<std::string, sizeof...(Args)> arr{
      (static_cast<std::ostringstream &&>(std::ostringstream{} << args).str())...};

  while (*p) {
    if (*p == '{' && *(p + 1) == '}') {
      oss << arr[idx++];
      p += 2;
    } else {
      oss << *p++;
    }
  }
  return oss.str();
}
}  // namespace ge
#endif  // BASE_COMMON_HELPER_OM2_CONTANTS_H
