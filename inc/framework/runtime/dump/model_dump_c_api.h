/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GE_FRAMEWORK_RUNTIME_DUMP_MODEL_DUMP_C_API_H_
#define GE_FRAMEWORK_RUNTIME_DUMP_MODEL_DUMP_C_API_H_

#include <cstdint>
#include "framework/common/ge_types.h"
#include "framework/runtime/dump/model_dump_manager.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief 设置模型 Dump 信息（弱符号）
 * @param handle ModelDumpManager 指针，为空则直接返回
 * @param model_info 模型 Dump 信息
 * @return Status 状态码
 */
__attribute__((weak)) int32_t ge_model_dump_manager_set_model_info(void* handle,
                                                                     const ge::dump::ModelDumpInfo* model_info);

/**
 * @brief 添加 Task Dump 信息（弱符号）
 * @param handle ModelDumpManager 指针，为空则直接返回
 * @param task_info Task Dump 信息
 * @return Status 状态码
 */
__attribute__((weak)) int32_t ge_model_dump_manager_add_task_info(void* handle,
                                                                   const ge::dump::TaskDumpInfo* task_info);

/**
 * @brief 下发 Dump 信息（弱符号）
 * @param handle ModelDumpManager 指针，为空则直接返回
 * @return Status 状态码
 */
__attribute__((weak)) int32_t ge_model_dump_manager_dispatch_dump_info(void* handle);

/**
 * @brief 获取算子描述信息（弱符号）
 * @param handle ModelDumpManager 指针，为空则直接返回
 * @param task_id 任务 ID
 * @param stream_id 流 ID
 * @param op_info 输出的算子信息
 * @return Status 状态码
 */
__attribute__((weak)) int32_t ge_model_dump_manager_get_op_desc_info(void* handle,
                                                                      uint32_t task_id,
                                                                      uint32_t stream_id,
                                                                      ge::OpDescInfo* op_info);

/**
 * @brief 清理资源（弱符号）
 * @param handle ModelDumpManager 指针，为空则直接返回
 */
__attribute__((weak)) void ge_model_dump_manager_clear(void* handle);

#ifdef __cplusplus
}
#endif

#endif  // GE_FRAMEWORK_RUNTIME_DUMP_MODEL_DUMP_C_API_H_
