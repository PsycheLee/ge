/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef GE_EXECUTOR_C_MODEL_LOADER_H_
#define GE_EXECUTOR_C_MODEL_LOADER_H_
#include "framework/executor_c/ge_executor_types.h"
#include "framework/executor_c/types.h"
#include "model_parse.h"
#ifdef __cplusplus
extern "C" {
#endif
Status LoadOfflineModelFromFile(const char *modelPath, ModelData *modelData);
Status LoadOfflineModelFromData(uint32_t *modelId, const ModelData *modelData);
Status UnloadOfflineModel(const uint32_t modelId);
void FreeModelData(ModelData *data);
#ifdef __cplusplus
}
#endif
#endif  // GE_EXECUTOR_C_MODEL_LOADER_H_
