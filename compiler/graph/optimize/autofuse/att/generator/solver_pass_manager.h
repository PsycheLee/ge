/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2024 All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef ATT_SOLVER_PASS_MANAGER_H_
#define ATT_SOLVER_PASS_MANAGER_H_

#include "args_manager.h"

namespace att {
class SolverPassManager {
 public:
  explicit SolverPassManager(const ArgsManager & argsManager) {
    (void)argsManager;
  }

  std::pair<std::string, std::string> Gen() {
    std::pair<std::string, std::string> output;
    output.first = "void test_tiling_func(uint32_t x, uint32_t y, uint32_t &z) {\n  z = x + y;\n}\n";
    output.second = "  test_tiling_func(tilingData.x, tilingData.y, tilingData.z);\n";
    return output;
  }
};
} // namespace att
#endif