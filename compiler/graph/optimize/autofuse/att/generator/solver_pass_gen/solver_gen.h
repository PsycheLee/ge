/**
 * Copyright (C) Huawei Technologies Co., Ltd. 2024 All rights reserved.
 *
 * Licensed unde the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the license is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#ifndef ATT_SOLVER_GEN_H_
#define ATT_SOLVER_GEN_H_
#include <string>

namespace att {
static const std::string SOLVER_GEN_ERROR = "Solver Gen Error";
class SolverGen {
public:
  SolverGen(std::string tiling_case_id) : tiling_case_id_(tiling_case_id) {};
  virtual ~SolverGen() = default;

protected:
  virtual const std::string GenSolverImpl() = 0;
  virtual const std::string GenSolverInvoke() = 0;
  std::string tiling_case_id_;
};
} // namespace att
#endif