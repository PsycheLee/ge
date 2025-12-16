/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_CXX_RUNTIME_V2_CORE_EXECUTOR_PRIORITY_TOPOLOGICAL_EXECUTOR_H_
#define AIR_CXX_RUNTIME_V2_CORE_EXECUTOR_PRIORITY_TOPOLOGICAL_EXECUTOR_H_
#include "exe_graph/runtime/base_type.h"
#include "runtime/subscriber/executor_subscriber_c.h"
#ifdef __cplusplus
extern "C" {
#endif
KernelStatus PriorityTopologicalExecute(void *execution_data);
KernelStatus PriorityTopologicalExecuteWithCallback(int sub_graph_type, void *execution_data,
                                                    ExecutorSubscriber *callback);
#ifdef __cplusplus
}
#endif
#endif  // AIR_CXX_RUNTIME_V2_CORE_EXECUTOR_PRIORITY_TOPOLOGICAL_EXECUTOR_H_
