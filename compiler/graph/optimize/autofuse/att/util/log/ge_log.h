#include <cinttypes>
#include <sys/syscall.h>
#include <unistd.h>
#include <cstdint>
#include <stdio.h>
#include <stdlib.h>
#include <map>

#ifdef __cplusplus
extern "C" {
#endif

#define GE_MODULE_NAME static_cast<int32_t>(45)
#define DLOG_DEBUG 0x0      // debug level id
#define DLOG_INFO  0x1      // info level id
#define DLOG_WARN  0x2      // warning level id
#define DLOG_ERROR 0x3      // error level id
#define DLOG_EVENT 0x10     // event log print level id
#define RUN_LOG_MASK        (0x01000000U)    // print log to directory run
const char *g_log_level = std::getenv("ASCEND_GLOBAL_LOG_LEVEL");
const char *g_event_open = std::getenv("ASCEND_GLOBAL_EVENT_ENABLE");
static std::map<int, std::string> log_level_map{
    {DLOG_ERROR, "[ERROR]"}, {DLOG_WARN, "[WARN]"}, {DLOG_INFO, "[INFO]"}, {DLOG_DEBUG, "[DEBUG]"},
    {DLOG_EVENT, "[EVENT]"}};

int32_t CheckLogLevel(int32_t log_level_check) {
  if (g_log_level == nullptr) {
    return 1;
  }
  static int32_t log_level = -1;
  if (log_level == -1) {
    log_level = std::atoi(g_log_level);
  }
  return log_level_check >= log_level;
}

#define __DO_PRINT(LEVEL)                                       \
  do {                                                          \
    const int FMT_BUFF_SIZE = 1024;                             \
    char fmt_buff[FMT_BUFF_SIZE] = {0};                         \
    va_list valist;                                             \
    va_start(valist, fmt);                                      \
    vsnprintf(fmt_buff, FMT_BUFF_SIZE, fmt, valist);            \
    va_end(valist);                                             \
    printf("%s %s \n", log_level_map[LEVEL].c_str(), fmt_buff); \
  } while (false)

inline void DlogRecord(int moduleId, int level, const char *fmt, ...) {
  if (g_log_level != nullptr) {
    if (CheckLogLevel(level)) {
      __DO_PRINT(level);
    }
    return;
  }
  if (g_event_open != nullptr) {
    __DO_PRINT(level);
  }
}

// trace status of log
enum TraceStatus { TRACE_INIT = 0, TRACE_RUNNING, TRACE_WAITING, TRACE_STOP };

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

#define dlog_error(moduleId, fmt, ...)                                                  \
  do {                                                                                  \
    DlogRecord(moduleId, DLOG_ERROR, "[%s:%d]" fmt, __FILE__, __LINE__, ##__VA_ARGS__); \
  } while (false)
#define dlog_warn(moduleId, fmt, ...)                                                    \
  do {                                                                                   \
    if (CheckLogLevel(DLOG_WARN) == 1) {                                       \
      DlogRecord(moduleId, DLOG_WARN, "[%s:%d]" fmt, __FILE__, __LINE__, ##__VA_ARGS__); \
    }                                                                                    \
  } while (false)
#define dlog_info(moduleId, fmt, ...)                                                    \
  do {                                                                                   \
    if (CheckLogLevel(DLOG_INFO) == 1) {                                       \
      DlogRecord(moduleId, DLOG_INFO, "[%s:%d]" fmt, __FILE__, __LINE__, ##__VA_ARGS__); \
    }                                                                                    \
  } while (false)
#define dlog_debug(moduleId, fmt, ...)                                                    \
  do {                                                                                    \
    if (CheckLogLevel(DLOG_DEBUG) == 1) {                                                 \
      DlogRecord(moduleId, DLOG_DEBUG, "[%s:%d]" fmt, __FILE__, __LINE__, ##__VA_ARGS__); \
    }                                                                                     \
  } while (false)
#define dlog_event(moduleId, fmt, ...)                                          \
  do {                                                                          \
    if (g_event_open != nullptr) {                                              \
      DlogRecord(moduleId, DLOG_EVENT, "[%s:%d]" fmt, __FILE__, __LINE__, ##__VA_ARGS__); \
    }                                                                           \
  } while (false)

#define GELOGE(ERROR_CODE, fmt, ...)                                                                               \
  do {                                                                                                             \
    dlog_error(GE_MODULE_NAME, "%" PRIu64 " %s: ErrorNo: %" PRIuLEAST8 "(%s) %s" fmt, GetTid(), &__FUNCTION__[0U], \
               (ERROR_CODE), "", "", ##__VA_ARGS__);                                                               \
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

#define GEEVENT(fmt, ...)                                                                                        \
  do {                                                                                                           \
    dlog_info(static_cast<int32_t>(static_cast<uint32_t>(RUN_LOG_MASK) | static_cast<uint32_t>(GE_MODULE_NAME)), \
              "%" PRIu64 " %s:" fmt, GetTid(), &__FUNCTION__[0U], ##__VA_ARGS__);                                \
    if (!IsLogPrintStdout()) {                                                                                   \
      dlog_info(GE_MODULE_NAME, "%" PRIu64 " %s:" fmt, GetTid(), &__FUNCTION__[0U], ##__VA_ARGS__);              \
    }                                                                                                            \
  } while (false)

#ifdef __cplusplus
}
#endif
