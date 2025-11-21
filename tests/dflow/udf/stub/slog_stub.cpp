/**
 * Copyright 2019-2020 Huawei Technologies Co., Ltd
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

#include "dlog_pub.h"

#include <ctime>
#include <stdarg.h>
#include <stdio.h>
#include <string.h>
#include <sys/time.h>
#include <unistd.h>

static int g_runlog_level = DLOG_INFO;
static int g_debuglog_level = DLOG_WARN;
static int g_enableEvent = 1;

#define __DO_PRINT(log_level)                        \
  do {                                               \
    const int FMT_BUFF_SIZE = 1024;                  \
    char fmt_buff[FMT_BUFF_SIZE] = {0};              \
    va_list valist;                                  \
    va_start(valist, fmt);                           \
    vsnprintf(fmt_buff, FMT_BUFF_SIZE, fmt, valist); \
    va_end(valist);                                  \
    struct timeval ts;                               \
    gettimeofday(&ts, 0);                            \
    time_t t = time(NULL);                           \
    struct tm *lt = localtime(&t);                   \
    printf("[%s]%04d-%02d-%02d-%02d:%02d:%02d.%03d.%03d %s \n", #log_level,  \
            (lt->tm_year + 1900), (lt->tm_mon + 1), lt->tm_mday, lt->tm_hour, \
            lt->tm_min, lt->tm_sec, static_cast<int>(ts.tv_usec / 1000),      \
            static_cast<int>(ts.tv_usec % 1000), fmt_buff); \
  } while (0)

void DlogRecord(int moduleId, int level, const char *fmt, ...)
{
    auto logLevel = dlog_getlevel(moduleId, nullptr);
    if (logLevel > level) {
        return;
    }
    switch (level) {
        case DLOG_DEBUG:
            __DO_PRINT(DEBUG);
            break;
        case DLOG_INFO:
            __DO_PRINT(INFO);
            break;
        case DLOG_WARN:
            __DO_PRINT(WARN);
            break;
        case DLOG_ERROR:
            __DO_PRINT(ERROR);
            break;
        default:
            __DO_PRINT(UNKNOWN);
            break;
    }
}

void DlogErrorInner(int moduleId, const char *fmt, ...)
{
    auto logLevel = dlog_getlevel(moduleId, nullptr);
    if (logLevel > DLOG_ERROR) {
        return;
    }
    __DO_PRINT(ERROR);
}

void DlogWarnInner(int moduleId, const char *fmt, ...)
{
    auto logLevel = dlog_getlevel(moduleId, nullptr);
    if (logLevel > DLOG_WARN) {
        return;
    }
    __DO_PRINT(WARN);
}

void DlogInfoInner(int moduleId, const char *fmt, ...)
{
    auto logLevel = dlog_getlevel(moduleId, nullptr);
    if (logLevel > DLOG_INFO) {
        return;
    }
    __DO_PRINT(INFO);
}

void DlogDebugInner(int moduleId, const char *fmt, ...)
{
    auto logLevel = dlog_getlevel(moduleId, nullptr);
    if (logLevel > DLOG_DEBUG) {
        return;
    }
    __DO_PRINT(DEBUG);
}

void DlogEventInner(int moduleId, const char *fmt, ...)
{
    if (g_enableEvent != 0) {
        __DO_PRINT(EVENT);
    }
}

void DlogVaList(int moduleId, int level, const char *fmt, va_list valist)
{
    auto logLevel = dlog_getlevel(moduleId, nullptr);
    if (logLevel > level) {
        return;
    }
    const int FMT_BUFF_SIZE = 1024;
    char fmt_buff[FMT_BUFF_SIZE] = {0};
    vsnprintf(fmt_buff, FMT_BUFF_SIZE, fmt, valist);
    switch (level) {
        case DLOG_DEBUG:
            printf("[DEBUG]%s\n", fmt_buff);
            break;
        case DLOG_INFO:
            printf("[INFO]%s\n", fmt_buff);
            break;
        case DLOG_WARN:
            printf("[WARN]%s\n", fmt_buff);
            break;
        case DLOG_ERROR:
            printf("[ERROR]%s\n", fmt_buff);
            break;
        default:
            printf("[UNKNOWN]%s\n", fmt_buff);
            break;
    }
}

int CheckLogLevel(int moduleId, int log_level_check)
{
    auto logLevel = dlog_getlevel(moduleId, nullptr);
    return logLevel <= log_level_check;
}

int DlogSetAttr(LogAttr logAttr)
{
    return 0;
}

int dlog_getlevel(int moduleId, int *enableEvent)
{
    if (enableEvent != nullptr) {
        *enableEvent = g_enableEvent;
    }
    return (moduleId & RUN_LOG_MASK) != 0 ? g_runlog_level : g_debuglog_level;
}

int dlog_setlevel(int moduleId, int level, int enableEvent)
{
    if ((moduleId & RUN_LOG_MASK) != 0) {
        g_runlog_level = level;
    } else {
        g_debuglog_level = level;
    }
    g_enableEvent = enableEvent;
    return 0;
}

void DlogFlush()
{}

#ifdef __cplusplus
extern "C" {
#endif // __cplusplus
int StackcoreSetSubdirectory(const char *subdir)
{
    return 0;
}
#ifdef __cplusplus
}
#endif