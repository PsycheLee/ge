#include <cinttypes>
#include <sys/syscall.h>
#include <unistd.h>
#include <cstdint>
#include <stdio.h>
#include <stdlib.h>
#include "toolchain/slog.h"

#ifdef __cplusplus
extern "C" {
#endif

#define GE_MODULE_NAME static_cast<int32_t>(GE)
#define GE_MODULE_NAME_U16 static_cast<uint16_t>(GE)

// trace status of log
enum TraceStatus { TRACE_INIT = 0, TRACE_RUNNING, TRACE_WAITING, TRACE_STOP };

inline bool IsLogEnable(const int32_t module_name, const int32_t log_level) {
 const int32_t enable = CheckLogLevel(module_name, log_level);
 // 1:enable, 0:disable
 return (enable == 1);
}

inline bool IsLogPrintStdout() {
 static int32_t stdout_flag = -1;
 if (stdout_flag == -1) {
   const char *env_ret = getenv("ASCEND_SLOG_PRINT_TO_STDOUT");
   const bool print_stdout = ((env_ret != nullptr) && (strcmp(env_ret, "1") == 0));
   stdout_flag = print_stdout ? 1 : 0;
 }
 return (stdout_flag == 1) ? true : false;
}

inline uint64_t GetTid() {
   return static_cast<uint64_t>(syscall(__NR_gettid));
}

#define GELOGE(ERROR_CODE, fmt, ...)                                                                \
 do {                                                                                                               \
    dlog_error(GE_MODULE_NAME, "%" PRIu64 " %s: ErrorNo: %" PRIuLEAST8 "(%s) %s" fmt, GetTid(), &__FUNCTION__[0U], \
               (ERROR_CODE), "", "", ##__VA_ARGS__);                                                                 \
  } while (false)

#define GELOGW(fmt, ...)                                                                          \
 do {                                                                                            \
   dlog_warn(GE_MODULE_NAME, "%" PRIu64 " %s:" fmt, GetTid(), &__FUNCTION__[0U], ##__VA_ARGS__); \
 } while (false)

#define GELOGI(fmt, ...)                                                                          \
 do {                                                                                            \
   dlog_info(GE_MODULE_NAME, "%" PRIu64 " %s:" fmt, GetTid(), &__FUNCTION__[0U], ##__VA_ARGS__); \
 } while (false)

#define GELOGD(fmt, ...)                                                                           \
 do {                                                                                             \
   dlog_debug(GE_MODULE_NAME, "%" PRIu64 " %s:" fmt, GetTid(), &__FUNCTION__[0U], ##__VA_ARGS__); \
 } while (false)

#define GEEVENT(fmt, ...)                                                                        \
 do {                                                                                                               \
   dlog_info(static_cast<int32_t>(static_cast<uint32_t>(RUN_LOG_MASK) | static_cast<uint32_t>(GE_MODULE_NAME)),     \
       "%" PRIu64 " %s:" fmt, GetTid(), &__FUNCTION__[0U], ##__VA_ARGS__);                            \
   if (!IsLogPrintStdout()) {                                                \
     dlog_info(GE_MODULE_NAME, "%" PRIu64 " %s:" fmt, GetTid(), &__FUNCTION__[0U], ##__VA_ARGS__); \
   }                                                                                            \
 } while (false)


#ifdef __cplusplus
}
#endif
