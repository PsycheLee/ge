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

#ifndef SAMPLEPROJECT_ATT_SAMPLE_INC_LOG_H_
#define SAMPLEPROJECT_ATT_SAMPLE_INC_LOG_H_
#include <pthread.h>
#include <stdio.h>
namespace att{
static inline uint64_t GetTid(void) {
  return pthread_self();
}

#define ATTLOGD(fmt, ...)                                                                         \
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
}
#endif  // SAMPLEPROJECT_ATT_SAMPLE_INC_LOG_H_
