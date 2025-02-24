#include <iostream>
#include <cstdlib>
#include "ascgen_log.h"

#ifdef __cplusplus
extern "C" {
#endif
// 检查日志是否使能
int is_log_enabled() {
    static int32_t log_enable = -1;
    if (log_enable == -1) {
        const char *env_ret = getenv("ASCGEN_LOG_ENABLE");
        const bool print_stdout = ((env_ret != nullptr) && (std::string(env_ret) == "1"));
        log_enable = print_stdout ? 1 : 0;
    }
    return (log_enable == 1) ? true : false;
}

#ifdef __cplusplus
}
#endif