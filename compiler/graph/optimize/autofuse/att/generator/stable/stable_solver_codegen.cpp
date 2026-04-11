/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "generator/stable/stable_solver_codegen.h"

#include <sstream>

#include "generator/solver_pass/axes_reorder_solver_code.h"

namespace ge {
namespace autofuse {
namespace att {
namespace {
std::string GenStableSolverTypesHeader() {
  std::stringstream ss;
  ss << "#ifndef ATT_TILING_SOLVER_TYPES_H_\n";
  ss << "#define ATT_TILING_SOLVER_TYPES_H_\n\n";
  ss << "#include <cstdint>\n#include <cstddef>\n#include <string>\n#include <sstream>\n\n";
  ss << "namespace att {\n\n";
  ss << ::att::GenConstraintType();
  ss << ::att::GenStructDef();
  ss << ::att::GenVariable();
  ss << ::att::GenConstraint();
  ss << ::att::GenTilingVariable();
  ss << ::att::GenAxesReorderSolverInput();
  ss << "}  // namespace att\n\n";
  ss << "#endif  // ATT_TILING_SOLVER_TYPES_H_\n";
  return ss.str();
}

std::string GenStableSolverClassHeader() {
  std::stringstream ss;
  ss << "#ifndef ATT_TILING_SOLVER_CLASS_H_\n";
  ss << "#define ATT_TILING_SOLVER_CLASS_H_\n\n";
  ss << "#include <functional>\n";
  ss << "#include <utility>\n";
  ss << "#include <vector>\n";
  ss << "#include \"tiling_solver_types.h\"\n\n";
  ss << "namespace att {\n\n";
  ss << ::att::GenAxesReorderSolver(true);
  ss << "}  // namespace att\n\n";
  ss << "#endif  // ATT_TILING_SOLVER_CLASS_H_\n";
  return ss.str();
}

std::string GenStableSolverFuncSource() {
  std::stringstream ss;
  ss << "#include <algorithm>\n";
  ss << "#include <cmath>\n";
  ss << "#include <cstddef>\n";
  ss << "#include <cstdint>\n";
  ss << "#include <map>\n";
  ss << "#include <vector>\n\n";
  ss << "#include \"tiling_solver_class.h\"\n\n";
  ss << "#ifndef OP_LOGD\n#define OP_LOGD(name, fmt, ...)\n#endif\n";
  ss << "#ifndef OP_LOGI\n#define OP_LOGI(name, fmt, ...)\n#endif\n";
  ss << "#ifndef OP_LOGW\n#define OP_LOGW(name, fmt, ...)\n#endif\n";
  ss << "#ifndef OP_LOGE\n#define OP_LOGE(name, fmt, ...)\n#endif\n";
  ss << "#ifndef OP_NAME\n#define OP_NAME \"autofuse_stable_solver\"\n#endif\n\n";
  ss << "template <typename T>\n";
  ss << "inline T gcd(T a, T b) {\n";
  ss << "  while (b != 0) {\n";
  ss << "    T t = b;\n";
  ss << "    b = a % b;\n";
  ss << "    a = t;\n";
  ss << "  }\n";
  ss << "  return a;\n";
  ss << "}\n\n";
  ss << "template <typename T>\n";
  ss << "inline T lcm(T a, T b) {\n";
  ss << "  return (a / gcd(a, b)) * b;\n";
  ss << "}\n\n";
  ss << "template <typename T>\n";
  ss << "inline T Mod(T a, T b) {\n";
  ss << "  return a % b;\n";
  ss << "}\n\n";
  ss << "namespace att {\n\n";
  ss << "inline int64_t CeilDiv(int64_t a, int64_t b) {\n";
  ss << "  int64_t res = a / b;\n";
  ss << "  return (res * b == a) ? res : (res + 1);\n";
  ss << "}\n\n";
  ss << "inline int64_t Ceiling(double value) {\n";
  ss << "  return static_cast<int64_t>(std::ceil(value));\n";
  ss << "}\n\n";
  ss << "template <typename T>\n";
  ss << "inline T Max(const T &lhs, const T &rhs) {\n";
  ss << "  return (lhs > rhs) ? lhs : rhs;\n";
  ss << "}\n\n";
  ss << ::att::GetAxesSolverSolverFunc(true);
  ss << "}  // namespace att\n";
  return ss.str();
}
}  // namespace

uint32_t StableSolverCodegen::Generate(const StableCodegenContext &ctx,
                                       std::map<std::string, std::string> &stable_solver_files) const {
  (void)ctx;
  stable_solver_files.clear();
  stable_solver_files["tiling_solver_types.h"] = GenStableSolverTypesHeader();
  stable_solver_files["tiling_solver_class.h"] = GenStableSolverClassHeader();
  stable_solver_files["tiling_solver_func.cpp"] = GenStableSolverFuncSource();
  return 0U;
}

}  // namespace att
}  // namespace autofuse
}  // namespace ge
