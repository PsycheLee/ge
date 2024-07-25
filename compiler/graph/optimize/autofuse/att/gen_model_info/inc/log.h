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
#ifndef GENERAL_TILING_GEN_LOG_H
#define GENERAL_TILING_GEN_LOG_H
#include <sys/syscall.h>
#include <unistd.h>
#include <cstdint>
#include <cstddef>
#include <cstdlib>
#include <thread>
#include <memory>
#include "toolchain/slog.h"

namespace att {
enum Status {
  SUCCESS,
  FAILED,
  INPUT_PARAM_NULL,
  PARAM_INVALID,
  MEM_ALLOC_FAILED,
};

constexpr int GTC_MODULE = static_cast<int>(ASCENDCKERNEL);
inline pid_t GetGTCTid()
{
  thread_local const static pid_t tid = static_cast<pid_t>(syscall(__NR_gettid));
  return tid;
}

inline bool IsGTCLogEnable(const int moduleName, const int logLevel)
{
  const int32_t enable = CheckLogLevel(moduleName, logLevel);
  return enable == 1 ? true : false;
}

template <typename _Tp, typename... _Args>
static inline std::shared_ptr<_Tp> MakeShared(_Args &&... __args) {
  using _Tp_nc = typename std::remove_const<_Tp>::type;
  const std::shared_ptr<_Tp> ret(new (std::nothrow) _Tp_nc(std::forward<_Args>(__args)...));
  return ret;
}
}

#define GTC_INNER_LOG_DEBUG(MOD_NAME, fmt, ...)                                                    \
  if (IsGTCLogEnable((MOD_NAME), DLOG_DEBUG)) {                                                  \
    dlog_debug((MOD_NAME), "[GTC]%d %s:" #fmt "\n", GetGTCTid(), __FUNCTION__, ##__VA_ARGS__); \
  }

#define GTC_INNER_LOG_INFO(MOD_NAME, fmt, ...)                                                     \
  if (IsGTCLogEnable((MOD_NAME), DLOG_INFO)) {                                                   \
    dlog_info((MOD_NAME), "[GTC]%d %s:" #fmt "\n", GetGTCTid(), __FUNCTION__, ##__VA_ARGS__);  \
  }

#define GTC_INNER_LOG_WARN(MOD_NAME, fmt, ...)                                                     \
  if (IsGTCLogEnable((MOD_NAME), DLOG_WARN)) {                                                   \
    dlog_warn((MOD_NAME), "[GTC]%d %s:" #fmt "\n", GetGTCTid(), __FUNCTION__, ##__VA_ARGS__);  \
  }

#define GTC_INNER_LOG_ERROR(MOD_NAME, fmt, ...)                                                    \
    dlog_error((MOD_NAME), "[GTC]%d %s:" #fmt "\n", GetGTCTid(), __FUNCTION__, ##__VA_ARGS__)

#define GTC_INNER_LOG_EVENT(MOD_NAME, fmt, ...)                                                    \
    dlog_event((MOD_NAME), "[GTC]%d %s:" #fmt "\n", GetGTCTid(), __FUNCTION__, ##__VA_ARGS__)

#define GTC_LOG_COUT(msg, ...) (void)printf("\033[K[GTC]" msg "\n", ##__VA_ARGS__);
#define GTC_LOG_OUT(...) GTC_LOG_COUT(__VA_ARGS__)
//#define GTC_LOGD_(...) GTC_INNER_LOG_DEBUG(GTC_MODULE, __VA_ARGS__)
//#define GTC_LOGI_(...) GTC_INNER_LOG_INFO(GTC_MODULE, __VA_ARGS__)
//#define GTC_LOGW_(...) GTC_INNER_LOG_WARN(GTC_MODULE, __VA_ARGS__)
//#define GTC_LOGE_(...) GTC_INNER_LOG_ERROR(GTC_MODULE, __VA_ARGS__)
//#define GTC_LOGV_(...) GTC_INNER_LOG_EVENT(GTC_MODULE, __VA_ARGS__)

#define GTC_LOGD_(...) GTC_LOG_OUT(__VA_ARGS__)
#define GTC_LOGI_(...) GTC_LOG_OUT(__VA_ARGS__)
#define GTC_LOGW_(...) GTC_LOG_OUT(__VA_ARGS__)
#define GTC_LOGE_(...) GTC_LOG_OUT(__VA_ARGS__)
#define GTC_LOGV_(...) GTC_LOG_OUT(__VA_ARGS__)

#define ATTLOGD(...) GTC_LOGD_(__VA_ARGS__)
#define ATTLOGI(...) GTC_LOGI_(__VA_ARGS__)
#define ATTLOGW(...) GTC_LOGW_(__VA_ARGS__)
#define ATTLOGE(...) GTC_LOGE_(__VA_ARGS__)
#define ATTEVENT(...) GTC_LOGV_(__VA_ARGS__)

#define GTC_CHECK_IF(cond, logFunc, returnExpr) \
  do {                                        \
    if ((cond)) {                           \
      logFunc;                            \
      returnExpr;                         \
    }                                       \
  } while (false)

#endif

// If expr is not SUCCESS, print the log and return the same value
#define ATT_CHK_STATUS_RET(expr, ...)        \
  do {                                      \
    const att::Status _chk_status = (expr);  \
    if (_chk_status != att::SUCCESS) {       \
      ATTLOGE(__VA_ARGS__);    \
      return _chk_status;                   \
    }                                       \
  } while (false)

// If expr is not SUCCESS, print the log and do not execute return
#define ATT_CHK_STATUS(expr, ...)            \
  do {                                      \
    const att::Status _chk_status = (expr);  \
    if (_chk_status != att::SUCCESS) {       \
      ATTLOGE(__VA_ARGS__);     \
    }                                       \
  } while (false)


#define ATT_CHECK_NOTNULL(val, ...)                                                          \
  do {                                                                                      \
    if ((val) == nullptr) {                                                                 \
      ATTLOGE("[Check][Param:" #val "]null is invalid\n" __VA_ARGS__);             \
      return att::PARAM_INVALID;                                                             \
    }                                                                                       \
  } while (false)