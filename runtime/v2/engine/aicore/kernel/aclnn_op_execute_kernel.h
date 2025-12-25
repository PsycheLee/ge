/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_CXX_RUNTIME_V2_KERNEL_ACLNN_OP_EXECUTE_KERNEL_H_
#define AIR_CXX_RUNTIME_V2_KERNEL_ACLNN_OP_EXECUTE_KERNEL_H_

#include "graph/ge_error_codes.h"
#include "exe_graph/runtime/kernel_context.h"
#include "platform/platform_infos_def.h"
#include "runtime/op_execute_context.h"
#include "runtime/op_execute_prepare_context.h"

namespace gert {
namespace kernel {
enum class AclnnOpFwkDataInput {
  kExecutePrepareFunc,
  kExecuteLaunchFunc,
  kPlatformInfo,
  kCoreNumInfos
};
enum class InnerOpExecuteInputExtendIndex : size_t {
  kCoreNumInfos = static_cast<size_t>(OpExecuteInputExtendIndex::kExecuteFunc) + 1U,
  // add new extend input here
  kNum
};

enum class InnerOpExecutePrepareInputExtendIndex : size_t {
  kStream = static_cast<size_t>(OpExecutePrepareInputExtendIndex::kFwkData) + 1U,
  // add new extend input here
  kNum
};
struct AclnnOpFwkData {
  void *op_execute_prepare_func;
  void *op_execute_launch_func;
  fe::PlatFormInfos *platform_info;
  int32_t op_aicore_num;
  int32_t op_vec_core_num;
  int32_t global_aicore_num;
  int32_t global_vec_core_num;
};

ge::graphStatus FindOpExeFunc(KernelContext *context);
ge::graphStatus ExecuteOpFunc(KernelContext *context);
ge::graphStatus FindOpExe2PhaseFunc(KernelContext *context);
ge::graphStatus ExecuteOpPrepare(KernelContext *context);
ge::graphStatus ExecuteOpLaunch(KernelContext *context);
ge::graphStatus BuildAclnnOpFwkData(KernelContext *context);
}
}
#endif  // AIR_CXX_RUNTIME_V2_KERNEL_ACLNN_OP_EXECUTE_KERNEL_H_
