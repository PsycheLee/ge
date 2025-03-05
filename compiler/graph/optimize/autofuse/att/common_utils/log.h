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

#ifndef ATT_LOG_H_
#define ATT_LOG_H_

#include <cstdio>
#include <cstdbool>
#include <cstdint>
#include <memory>
#include <unistd.h>
#include <securec.h>
#include <sstream>
#include <vector>
#include "common_utils/error_code.h"
#include "toolchain/slog.h"

template <typename _Tp, typename... _Args>
static inline std::shared_ptr<_Tp> MakeShared(_Args &&...__args) {
  using _Tp_nc = typename std::remove_const<_Tp>::type;
  const std::shared_ptr<_Tp> ret(new (std::nothrow) _Tp_nc(std::forward<_Args>(__args)...));
  return ret;
}

#ifdef __cplusplus
extern "C" {
#endif

#define ATT_GET_ERRORNO_STR "ATT_ERRORNO_STR"
#define ATT_GET_ERROR_LOG_HEADER "[ATT][MODULE]"
// 日志模块码需与日志模块对齐
#define ATT_MODULE_NAME 46

// 后续删除
static inline uint64_t mmGetTaskId(void) {
  return 1LU;
}

static inline uint64_t GetTid(void) {
  const uint64_t tid = (uint64_t)(mmGetTaskId());
  return tid;
}

#if defined(RUN_TEST)
#define ATTLOGD(fmt, ...)                                                                         \
  do {                                                                                            \
    printf("[DEBUG][%s:%d]%ld " fmt "\n", __FILE__, __LINE__, (long int)GetTid(), ##__VA_ARGS__); \
  } while (false)

#define ATTLOGI(fmt, ...)                                                                        \
  do {                                                                                           \
    printf("[INFO][%s:%d]%ld " fmt "\n", __FILE__, __LINE__, (long int)GetTid(), ##__VA_ARGS__); \
  } while (false)

#define ATTLOGW(fmt, ...)                                                                           \
  do {                                                                                              \
    printf("[WARNING][%s:%d]%ld " fmt "\n", __FILE__, __LINE__, (long int)GetTid(), ##__VA_ARGS__); \
  } while (false)

#define ATTLOGE(ERROR_CODE, fmt, ...)                                                                               \
  do {                                                                                                              \
    printf("[ERROR][%s:%d]%ld ErrorNo:%ld " fmt "\n", __FILE__, __LINE__, (long int)GetTid(), (long int)ERROR_CODE, \
           ##__VA_ARGS__);                                                                                          \
  } while (false)

#define ATTEVENT(fmt, ...)                                                                        \
  do {                                                                                            \
    printf("[EVENT][%s:%d]%ld " fmt "\n", __FILE__, __LINE__, (long int)GetTid(), ##__VA_ARGS__); \
  } while (false)
#else
#define ATTLOGD(fmt, ...)                                                                                          \
  do {                                                                                                             \
    DlogRecord(ATT_MODULE_NAME, DLOG_DEBUG, "[DEBUG][%s:%d]%ld " fmt "\n", __FILE__, __LINE__, (long int)GetTid(), \
               ##__VA_ARGS__);                                                                                     \
  } while (false)

#define ATTLOGI(fmt, ...)                                                                                        \
  do {                                                                                                           \
    DlogRecord(ATT_MODULE_NAME, DLOG_INFO, "[INFO][%s:%d]%ld " fmt "\n", __FILE__, __LINE__, (long int)GetTid(), \
               ##__VA_ARGS__);                                                                                   \
  } while (false)

#define ATTLOGW(fmt, ...)                                                                                           \
  do {                                                                                                              \
    DlogRecord(ATT_MODULE_NAME, DLOG_WARN, "[WARNING][%s:%d]%ld " fmt "\n", __FILE__, __LINE__, (long int)GetTid(), \
               ##__VA_ARGS__);                                                                                      \
  } while (false)

#define ATTEVENT(fmt, ...)                                                                                         \
  do {                                                                                                             \
    DlogRecord(ATT_MODULE_NAME, DLOG_EVENT, "[Event][%s:%d]%ld " fmt "\n", __FILE__, __LINE__, (long int)GetTid(), \
               ##__VA_ARGS__);                                                                                     \
  } while (false)

#define ATTLOGE(ERROR_CODE, fmt, ...)                                                                           \
  do {                                                                                                          \
    DlogRecord(ATT_MODULE_NAME, DLOG_ERROR, "[ERROR][%s:%d]%ld:ErrorNo:%u(%s)%s " fmt "\n", __FILE__, __LINE__, \
               (long int)GetTid(), (uint32_t)ERROR_CODE, ATT_GET_ERRORNO_STR, ATT_GET_ERROR_LOG_HEADER,         \
               ##__VA_ARGS__);                                                                                  \
  } while (false)
#endif

#define ATTLOGE_NO_RETURN(fmt, ...)                                                                           \
  do {                                                                                                        \
    DlogRecord(ATT_MODULE_NAME, DLOG_ERROR, "[ERROR][%s:%d]%ld:ErrorNo:(%s)%s " fmt "\n", __FILE__, __LINE__, \
               (long int)GetTid(), ATT_GET_ERRORNO_STR, ATT_GET_ERROR_LOG_HEADER, ##__VA_ARGS__);             \
  } while (false)

// If expr is not SUCCESS, print the log and return the same value
#define ATT_CHK_STATUS_RET(expr, ...)       \
  do {                                      \
    const att::Status _chk_status = (expr); \
    if (_chk_status != att::SUCCESS) {      \
      ATTLOGE(_chk_status, __VA_ARGS__);    \
      return _chk_status;                   \
    }                                       \
  } while (false)

// If expr is not SUCCESS, print the log and do not execute return
#define ATT_CHK_STATUS(expr, ...)           \
  do {                                      \
    const att::Status _chk_status = (expr); \
    if (_chk_status != att::SUCCESS) {      \
      ATTLOGE(_chk_status, __VA_ARGS__);    \
    }                                       \
  } while (false)

#define ATT_CHECK_NOTNULL(val, ...)      \
  do {                                   \
    if ((val) == nullptr) {              \
      ATTLOGE(att::FAILED, __VA_ARGS__); \
      return att::PARAM_INVALID;         \
    }                                    \
  } while (false)

#define ATT_CHECK_NOTNULL_DEBUG(val, ...) \
  do {                                    \
    if ((val) == nullptr) {               \
      ATTLOGE(att::FAILED, __VA_ARGS__);  \
    }                                     \
  } while (false)
#ifdef __cplusplus
}
#endif

struct AttErrorResult {
  operator bool() const {
    return false;
  }
  template <typename T>
  operator T *() const {
    return nullptr;
  }
  operator std::string() const {
    return "";
  }
  template <typename T>
  operator T() const {
    return T();
  }
  operator att::Status() const {
    return att::PARAM_INVALID;
  }
};

inline std::vector<char> AttCreateErrorMsg(const char *format, ...) {
  va_list args;
  va_start(args, format);
  va_list args_copy;
  va_copy(args_copy, args);
  const auto len = static_cast<size_t>(vsnprintf_s(nullptr, 0, 0, format, args_copy));
  va_end(args_copy);
  std::vector<char> msg(len + 1U, '\0');
  const auto ret = vsnprintf_s(msg.data(), len + 1U, len, format, args);
  va_end(args);
  return (ret > 0) ? msg : std::vector<char>{};
}

inline std::vector<char> AttCreateErrorMsg() {
  return {};
}

#define ATT_ASSERT(exp, ...)                            \
  do {                                                  \
    if (!(exp)) {                                       \
      auto msg = AttCreateErrorMsg(__VA_ARGS__);           \
      if (msg.empty()) {                                \
        ATTLOGE(att::FAILED, "Assert %s failed", #exp); \
      } else {                                          \
        ATTLOGE(att::FAILED, "%s", msg.data());         \
      }                                                 \
      return ::AttErrorResult();                           \
    }                                                   \
  } while (false)

#define ATT_ASSERT_NOTNULL(v, ...) ATT_ASSERT(((v) != nullptr), __VA_ARGS__)
#define ATT_ASSERT_SUCCESS(v, ...) ATT_ASSERT(((v) == att::SUCCESS), __VA_ARGS__)
#define ATT_ASSERT_TRUE(v, ...) ATT_ASSERT((v), __VA_ARGS__)

#endif  // ATT_LOG_H_