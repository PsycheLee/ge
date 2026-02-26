/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_CXX_BASE_COMMON_OM2_CODEGEN_OM2_CODEGEN_UTILS_H
#define AIR_CXX_BASE_COMMON_OM2_CODEGEN_OM2_CODEGEN_UTILS_H
#include <string>
#include "common/opskernel/ops_kernel_info_types.h"
#include "ge_common/ge_api_types.h"
#include "graph/op_desc.h"
#include "framework/common/taskdown_common.h"

namespace ge {
class Om2CodegenUtils {
 public:
  static std::string GetKernelNameWithExtension(const std::string &kernel_name);
  static std::string GetOpName(const OpDescPtr &op_desc);
  static Status GetMagic(const OpDescPtr &op_desc, std::string &magic);
  static bool IsSupportedTask(ModelTaskType model_task_type);
  static bool IsAllKernel(const ModelTaskType task_type);
  static bool IsAICoreKernel(const ge::ccKernelType kernel_type);
  static bool RequireBinaryKernel(const ModelTaskType kernel_type);
  static bool RequireArgsTable(ModelTaskType model_task_type);
  static bool IsSuppoprtAddrRefreshable(const uint64_t mem_type);
  static bool IsUnsupportedNodeType(const std::string &type);
  static bool IsNeedAtomicCleanTask(const OpDescPtr &op_desc);
  static bool IsSeparatelyCleanTask(const OpDescPtr &op_desc, const std::string &kernel_name);
  static bool OpNeedDump(const OpDescPtr &op_desc);
  static bool OpNeedPrint(const OpDescPtr &op_desc);
  static bool IsSoftSyncOp(const OpDescPtr &op_desc);
  static bool IsBlockingAicpuOp(const OpDescPtr &op_desc);
};
}  // namespace ge
#endif  // AIR_CXX_BASE_COMMON_OM2_CODEGEN_OM2_CODEGEN_UTILS_H
