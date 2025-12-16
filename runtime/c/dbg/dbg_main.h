/* Copyright (c) Huawei Technologies Co., Ltd. 2024. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef GE_EXECUTOR_C_DBG_MAIN_H_
#define GE_EXECUTOR_C_DBG_MAIN_H_
#include "framework/executor_c/ge_executor.h"
#ifdef __cplusplus
extern "C" {
#endif
GE_FUNC_VISIBILITY Status DbgInit(const char *cfg);
GE_FUNC_VISIBILITY Status DbgDeInit(void);
GE_FUNC_VISIBILITY Status DbgLoadModelPostProcess(uint32_t modelId, char *om, uint64_t *stepIdAddr, void *dbgHandle);
#ifdef __cplusplus
}
#endif
#endif  // GE_EXECUTOR_C_DBG_MAIN_H_
