/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef COMPILER_GRAPH_OPTIMIZE_AUTOFUSE_ATT_GENERATOR_STABLE_STABLE_SOLVER_CODEGEN_H_
#define COMPILER_GRAPH_OPTIMIZE_AUTOFUSE_ATT_GENERATOR_STABLE_STABLE_SOLVER_CODEGEN_H_

#include <cstdint>
#include <map>
#include <string>

#include "graph/ge_error_codes.h"
#include "generator/stable/stable_codegen_context.h"

namespace ge {
namespace autofuse {
namespace att {

class StableSolverCodegen {
 public:
  uint32_t Generate(const StableCodegenContext &ctx,
                    std::map<std::string, std::string> &stable_solver_files) const;
};

}  // namespace att
}  // namespace autofuse
}  // namespace ge

#endif  // COMPILER_GRAPH_OPTIMIZE_AUTOFUSE_ATT_GENERATOR_STABLE_STABLE_SOLVER_CODEGEN_H_
