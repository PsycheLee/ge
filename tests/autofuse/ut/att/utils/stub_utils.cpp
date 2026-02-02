/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "stub_utils.h"
#include <fstream>
#include <iostream>

namespace att {

static const char* kDlogPubHeaderContent = R"(#ifndef __DLOG_PUB_H__
#define __DLOG_PUB_H__
#include <stdarg.h>
#include <stdio.h>
#include <inttypes.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif /* __cplusplus */

// 日志级别定义（与 CANN dlog_pub.h 保持一致）
#ifndef DLOG_ERROR
#define DLOG_ERROR 0
#endif /* DLOG_ERROR */
#ifndef DLOG_WARN
#define DLOG_WARN 1
#endif /* DLOG_WARN */
#ifndef DLOG_INFO
#define DLOG_INFO 2
#endif /* DLOG_INFO */
#ifndef DLOG_DEBUG
#define DLOG_DEBUG 3
#endif /* DLOG_DEBUG */
#ifndef DLOG_EVENT
#define DLOG_EVENT 4
#endif /* DLOG_EVENT */

// CheckLogLevel 函数声明（用于与 CANN ge_log.h 兼容）
// stub 实现：始终返回 1（启用所有日志）
static inline int32_t CheckLogLevel(int32_t moduleId, int32_t logLevel) {
    (void)moduleId;  // 未使用参数
    (void)logLevel;  // 未使用参数
    return 1;        // 始终启用日志
}

// DlogRecord 函数声明（用于与 CANN ge_log.h 兼容）
static inline void DlogRecord(int32_t moduleId, int32_t level, const char *fmt, ...) {
    (void)moduleId;  // 未使用参数
    (void)level;     // 未使用参数
    va_list args;
    va_start(args, fmt);
    vprintf(fmt, args);
    va_end(args);
    printf("\n");
}

#define dlog_debug(module, fmt, ...) printf("[DEBUG] " fmt "\n", ##__VA_ARGS__)
#define dlog_info(module, fmt, ...) printf("[INFO] " fmt "\n", ##__VA_ARGS__)
#define dlog_warn(module, fmt, ...) printf("[WARN] " fmt "\n", ##__VA_ARGS__)
#define dlog_error(module, fmt, ...) printf("[ERROR] " fmt "\n", ##__VA_ARGS__)
#define dlog_fatal(module, fmt, ...) printf("[FATAL] " fmt "\n", ##__VA_ARGS__)

#define REPORT_INNER_ERR_MSG(err_code, fmt, ...) printf("[ERROR %s] " fmt "\n", err_code, ##__VA_ARGS__)

#define GE_MODULE_NAME "GE"

#ifdef __cplusplus
}
#endif /* __cplusplus */

#endif /* __DLOG_PUB_H__ */)";

bool StubUtils::CreateSecureCStub() {
  std::ofstream stub_file;
  stub_file.open("securec.h", std::ios::out);
  if (!stub_file.is_open()) {
    std::cerr << "Failed to create securec.h" << std::endl;
    return false;
  }

  stub_file << R"(#ifndef __SECUREC_H__
#define __SECUREC_H__
#include <string.h>
#include <stdarg.h>
#include <stddef.h>
#include <stdio.h>

#ifdef __cplusplus
extern "C" {
#endif

#define vsnprintf_s(buf, size, count, fmt, args) vsnprintf(buf, size, fmt, args)
#define snprintf_s(buf, size, count, fmt, ...) snprintf(buf, size, fmt, ##__VA_ARGS__)
#define memcpy_s(dest, destMax, src, count) memcpy(dest, src, count)
#define strcpy_s(dest, destMax, src) strcpy(dest, src)
#define strncpy_s(dest, destMax, src, count) strncpy(dest, src, count)

#ifdef __cplusplus
}
#endif

#endif /* __SECUREC_H__ */)";
  stub_file.close();
  return true;
}

bool StubUtils::CreateDlogPubStub() {
  std::ofstream stub_file;
  stub_file.open("dlog_pub.h", std::ios::out);
  if (!stub_file.is_open()) {
    std::cerr << "Failed to create dlog_pub.h" << std::endl;
    return false;
  }
  stub_file << kDlogPubHeaderContent;
  stub_file.close();
  return true;
}

bool StubUtils::CreateErrMgrStub() {
  std::ofstream stub_file;
  stub_file.open("err_mgr.h", std::ios::out);
  if (!stub_file.is_open()) {
    std::cerr << "Failed to create err_mgr.h" << std::endl;
    return false;
  }

  stub_file << R"(#ifndef __ERR_MGR_H__
#define __ERR_MGR_H__

#ifdef __cplusplus
extern "C" {
#endif

#define ERR_MSG_LENGTH 256
#define ADK_LOG_ERROR(fmt, ...)
#define ADK_LOG_WARN(fmt, ...)
#define ADK_LOG_INFO(fmt, ...)

typedef enum {
    ERR_SUCCESS = 0,
    ERR_COMMON = 1
} ErrorCode;

#ifdef __cplusplus
}
#endif

#endif /* __ERR_MGR_H__ */)";
  stub_file.close();
  return true;
}

bool StubUtils::CreateGeErrorCodesStub() {
  std::ofstream stub_file;
  stub_file.open("ge_error_codes.h", std::ios::out);
  if (!stub_file.is_open()) {
    std::cerr << "Failed to create ge_error_codes.h" << std::endl;
    return false;
  }

  stub_file << R"(#ifndef __GE_ERROR_CODES_H__
#define __GE_ERROR_CODES_H__

#define GE_SUCCESS 0
#define GE_ERROR 1

#endif /* __GE_ERROR_CODES_H__ */)";
  stub_file.close();
  return true;
}

bool StubUtils::CreateCANNStubHeaders() {
  bool success = true;
  success &= CreateSecureCStub();
  success &= CreateDlogPubStub();
  success &= CreateErrMgrStub();
  success &= CreateGeErrorCodesStub();

  if (!success) {
    std::cerr << "Failed to create one or more CANN stub headers" << std::endl;
  }

  return success;
}

}  // namespace att
