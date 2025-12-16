/* Copyright (c) Huawei Technologies Co., Ltd. 2024. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef GE_EXECUTOR_C_DBG_DUMP_CONFIG_H_
#define GE_EXECUTOR_C_DBG_DUMP_CONFIG_H_
#include <stdbool.h>
#include "framework/executor_c/ge_executor_types.h"
#ifdef __cplusplus
extern "C" {
#endif

Status DumpConfigInit(const char *cfg);
void FreeDumpConfigRes(void);
bool IsOriOpNameMatch(uint8_t *opName, uint16_t opNameLen, const char *mdlName);
bool IsOpNameMatch(uint8_t *opName, uint16_t opNameLen, const char *mdlName);
char *GetDumpPath(void);
uint32_t GetDumpData(void);
uint32_t GetDumpMode(void);
uint32_t GetDumpStatus(void);
#ifdef __cplusplus
}
#endif
#endif  // GE_EXECUTOR_C_DBG_DUMP_CONFIG_H_
