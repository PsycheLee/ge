/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_CXX_RUNTIME_V2_CORE_EXECUTOR_SEQUENTIAL_EXECUTION_DATA_H_
#define AIR_CXX_RUNTIME_V2_CORE_EXECUTOR_SEQUENTIAL_EXECUTION_DATA_H_
#include <stdlib.h>
#include "core/executor/executor_base_def.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct {
  size_t node_num;
  Node **nodes;

  size_t input_num;
  AsyncAnyValue **input_values;  // 图的输入，需要外部传入

  size_t output_num;
  AsyncAnyValue **output_values;  // 图的输出，需要外部传入
} SequentialExecutionData;
#ifdef __cplusplus
}
#endif
#endif  // AIR_CXX_RUNTIME_V2_CORE_EXECUTOR_SEQUENTIAL_EXECUTION_DATA_H_
