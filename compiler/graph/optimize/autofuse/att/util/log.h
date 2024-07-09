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

#include <stdio.h>
#include <stdbool.h>
#include <stdint.h>
#if !defined (RUN_TEST)
#include "toolchain/slog.h"
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define ATT_GET_ERRORNO_STR "ATT_ERRORNO_STR"
#define ATT_GET_ERROR_LOG_HEADER "[ATT][MODULE]"
//日志模块码需与日志模块对齐
#define ATT_MODULE_NAME 46

//后续删除
static inline uint64_t mmGetTaskId(void) {
  return 1LU;
}

static inline uint64_t GetTid(void) {
  const uint64_t tid = (uint64_t)(mmGetTaskId());
  return tid;
}

#if defined(RUN_TEST)
#define ATTLOGD(fmt, ...)                                                                          \
do {                                                                                              \
    printf("[DEBUG][%s:%d]%ld " fmt "\n", __FILE__, __LINE__, (long int)GetTid(), ##__VA_ARGS__); \
  } while (false)

#define ATTLOGI(fmt, ...)                                                                         \
  do {                                                                                           \
    printf("[INFO][%s:%d]%ld " fmt "\n", __FILE__, __LINE__, (long int)GetTid(), ##__VA_ARGS__); \
  } while (false)

#define ATTLOGW(fmt, ...)                                                                            \
  do {                                                                                              \
    printf("[WARNING][%s:%d]%ld " fmt "\n", __FILE__, __LINE__, (long int)GetTid(), ##__VA_ARGS__); \
  } while (false)

#define ATTLOGE(ERROR_CODE, fmt, ...)                                                                                \
  do {                                                                                                              \
    printf("[ERROR][%s:%d]%ld ErrorNo:%ld " fmt "\n", __FILE__, __LINE__, (long int)GetTid(), (long int)ERROR_CODE, \
           ##__VA_ARGS__);                                                                                          \
  } while (false)

#define ATTEVENT(fmt, ...)                                                                         \
  do {                                                                                            \
    printf("[EVENT][%s:%d]%ld " fmt "\n", __FILE__, __LINE__, (long int)GetTid(), ##__VA_ARGS__); \
  } while (false)
#else
#define ATTLOGD(fmt, ...)                                                                           \
  do {                                                                                             \
    DlogRecord(ATT_MODULE_NAME, DLOG_DEBUG, "[DEBUG][%s:%d]%ld " fmt "\n", __FILE__, __LINE__,       \
              (long int)GetTid(), ##__VA_ARGS__);                                                  \
  } while (false)

#define ATTLOGI(fmt, ...)                                                                           \
  do {                                                                                             \
    DlogRecord(ATT_MODULE_NAME, DLOG_INFO, "[INFO][%s:%d]%ld " fmt "\n", __FILE__, __LINE__,         \
              (long int)GetTid(), ##__VA_ARGS__);                                                  \
  } while (false)

#define ATTLOGW(fmt, ...)                                                                           \
  do {                                                                                             \
    DlogRecord(ATT_MODULE_NAME, DLOG_WARN, "[WARNING][%s:%d]%ld " fmt "\n", __FILE__, __LINE__,      \
              (long int)GetTid(), ##__VA_ARGS__);                                                  \
  } while (false)

#define ATTEVENT(fmt, ...)                                                                          \
  do {                                                                                             \
    DlogRecord(ATT_MODULE_NAME, DLOG_EVENT, "[Event][%s:%d]%ld " fmt "\n", __FILE__, __LINE__,       \
              (long int)GetTid(), ##__VA_ARGS__);                                                  \
  } while (false)

#define ATTLOGE(ERROR_CODE, fmt, ...)                                                               \
  do {                                                                                             \
    DlogRecord(ATT_MODULE_NAME, DLOG_ERROR, "[ERROR][%s:%d]%ld:ErrorNo:%u(%s)%s " fmt "\n",          \
              __FILE__, __LINE__, (long int)GetTid(), (uint32_t)ERROR_CODE,                        \
              ATT_GET_ERRORNO_STR, ATT_GET_ERROR_LOG_HEADER, ##__VA_ARGS__);                         \
  } while (false)
#endif

#ifdef __cplusplus
}
#endif
#endif  // ATT_LOG_H_