/* Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/
#ifndef CCE_RUNTIME_LOG_H
#define CCE_RUNTIME_LOG_H
#include <cstdint>
#include <string>
namespace cce {
namespace runtime {
constexpr int32_t RT_MAX_LOG_BUF_SIZE = 768;  // slog head Use 256 bytes
void RecordErrorLog(const char *file, const int32_t line, const char *fun, const char *fmt, ...);
void RecordLog(int32_t level, const char *file, const int32_t line, const char *fun, const char *fmt, ...);
}
}
#endif

