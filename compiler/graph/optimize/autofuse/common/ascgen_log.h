#ifndef __ASCGEN_COMMON_H__
#define __ASCGEN_COMMON_H__

#include <cstdio>
#include <cstdbool>
#include <cstdint>
#include <memory>
#include <unistd.h>
#include "toolchain/slog.h"

#ifdef __cplusplus
extern "C" {
#endif

#define ASCGEN_LOG_HEADER "[AUTOFUSE]"
#define LOG_ERROR_HEADER "[ERROR]"
#define WARNING_ERROR_HEADER "[WARNING]"

#define ASCGEN_MODULE_NAME static_cast<int32_t>(GE)

using Status = uint32_t;
constexpr std::int32_t ASCCOMMON_SUC = 0;
constexpr std::int32_t ASCCOMMON_ERR = 1;

int is_log_enabled();
// 日志宏定义
#define LOG_PRINT(fmt, ...)                                                      \
  do {                                                                           \
    if (is_log_enabled()) {                                                      \
      dlog_info(ASCGEN_MODULE_NAME, ASCGEN_LOG_HEADER fmt ".\n", ##__VA_ARGS__); \
    }                                                                            \
  } while (0)

#define ERROR_PRINT(fmt, ...)                                                     \
  do {                                                                            \
    if (is_log_enabled()) {                                                       \
      dlog_error(ASCGEN_MODULE_NAME, ASCGEN_LOG_HEADER fmt ".\n", ##__VA_ARGS__); \
    }                                                                             \
  } while (0)

#define WARNING_PRINT(fmt, ...)                                                  \
  do {                                                                           \
    if (is_log_enabled()) {                                                      \
      dlog_warn(ASCGEN_MODULE_NAME, ASCGEN_LOG_HEADER fmt ".\n", ##__VA_ARGS__); \
    }                                                                            \
  } while (0)

#define ASCCOMMONLOG(fmt, ...)                                               \
  do {                                                                       \
    if (is_log_enabled()) {                                                  \
      dlog_info(ASCGEN_MODULE_NAME, "[ASCCOMMON]" fmt ".\n", ##__VA_ARGS__); \
    }                                                                        \
  } while (false)

#define ASCCOMMON_CHK_STATUS_RET(expr, ...)                                     \
  do {                                                                          \
    if ((expr) != ASCCOMMON_SUC) {                                          \
      ERROR_PRINT(__VA_ARGS__);                                                \
      return ASCCOMMON_ERR;                                                 \
    }                                                                           \
  } while (false)

#define ASCCOMMON_ASSERT_NOTNULL(ptr, ...)                                      \
  do {                                                                          \
    if ((ptr) == nullptr) {                                                     \
      ERROR_PRINT(__VA_ARGS__);                                                \
      return ASCCOMMON_ERR;                                                 \
    }                                                                           \
  } while (false)

#define ASCCOMMON_ASSERT_TRUE(ptr, ...)                                         \
  do {                                                                          \
    if (!(ptr)) {                                                               \
      ERROR_PRINT(__VA_ARGS__);                                                \
      return ASCCOMMON_ERR;                                                     \
    }                                                                           \
  } while (false)

#define ASCCOMMON_CHECK_NOTNULL(ptr, ...)                                       \
  do {                                                                          \
    if ((ptr) == nullptr) {                                                     \
      ERROR_PRINT(__VA_ARGS__);                                                \
      return ASCCOMMON_ERR;                                                 \
    }                                                                           \
  } while (false)

#ifdef __cplusplus
}
#endif
#endif