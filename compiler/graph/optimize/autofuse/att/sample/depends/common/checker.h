/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2024 All rights reserved.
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

#ifndef SAMPLEPROJECT_ATT_SAMPLE_UTILS_CHECKER_H_
#define SAMPLEPROJECT_ATT_SAMPLE_UTILS_CHECKER_H_
#include <sstream>
#include <cstdarg>
#include <memory>
#include "error_code.h"
#include "log.h"
namespace sample {
struct ErrorResult {
  operator bool() const {
    return false;
  }
  operator Status() const {
    return PARAM_INVALID;
  }
  template <typename T>
  operator std::unique_ptr<T>() const {
    return nullptr;
  }
  template <typename T>
  operator std::shared_ptr<T>() const {
    return nullptr;
  }
  template <typename T>
  operator T *() const {
    return nullptr;
  }
  template <typename T>
  operator std::vector<std::shared_ptr<T>>() const {
    return {};
  }
  template <typename T>
  operator std::vector<T>() const {
    return {};
  }
  operator std::string() const {
    return "";
  }
  template <typename T>
  operator T() const {
    return T();
  }
};
inline std::vector<char> CreateErrorMsg(const char *format, ...) {
  va_list args;
  va_start(args, format);
  va_list args_copy;
  va_copy(args_copy, args);
  const size_t len = static_cast<size_t>(vsnprintf(nullptr, 0, format, args_copy));
  va_end(args_copy);
  std::vector<char> msg(len + 1U, '\0');
  const auto ret = vsnprintf(msg.data(), len, format, args);
  va_end(args);
  return (ret > 0) ? msg : std::vector<char>{};
}

inline std::vector<char> CreateErrorMsg() {
  return {};
}
}

#define ST_ASSERT(exp, ...)                       \
  do {                                            \
    if (!(exp)) {                                 \
      auto msg = sample::CreateErrorMsg(__VA_ARGS__);     \
      if (msg.empty()) {                          \
        ATTLOGE(FAILED, "Assert %s failed", #exp); \
      } else {                                    \
        ATTLOGE(FAILED, "%s", msg.data());         \
      }                                           \
      return sample::ErrorResult();               \
    }                                             \
  } while (false)

#define ST_ASSERT_NOTNULL(v, ...) ST_ASSERT(((v) != nullptr), __VA_ARGS__)
#define ST_ASSERT_SUCCESS(v, ...) ST_ASSERT(((v) == SUCCESS), __VA_ARGS__)
#define ST_ASSERT_EOK(v, ...) ST_ASSERT(((v) == EOK), __VA_ARGS__)
#define ST_ASSERT_TRUE(v, ...) ST_ASSERT((v), __VA_ARGS__)

#endif  // SAMPLEPROJECT_ATT_SAMPLE_UTILS_CHECKER_H_
