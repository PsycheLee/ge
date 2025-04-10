/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===========================================================================================================*/

#ifndef AIR_COMPILER_GRAPHCOMPILER_ENGINES_NNENG_OPTIMIZER_OPS_KERNEL_BUILDER_AST_TASK_BUILDER_H_
#define AIR_COMPILER_GRAPHCOMPILER_ENGINES_NNENG_OPTIMIZER_OPS_KERNEL_BUILDER_AST_TASK_BUILDER_H_

#include <memory>
#include <vector>
#include "proto/task.pb.h"
#include "common/fe_utils.h"
#include "common/fe_error_code.h"
#include "common/opskernel/ops_kernel_info_types.h"
#include "register/graph_optimizer/graph_optimize_register_error_codes.h"
namespace fe {
class AscendCppTaskBuilder {
 public:
  static Status GenerateTask(const ge::Node &node, std::vector<domi::TaskDef> &task_defs);
};
}  // namespace fe
#endif
