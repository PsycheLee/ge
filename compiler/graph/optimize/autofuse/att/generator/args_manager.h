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

#ifndef ATT_ARGS_MANAGER_H_
#define ATT_ARGS_MANAGER_H_

#include <vector>
#include <string>
#include "model_info.h"
#include "error_code.h"

namespace att {
class Expr {
 public:
  explicit Expr(const std::string &expr) {
      str = expr;
  }
  std::string Str() const {
      return str;
  }
 private:
  std::string str;
};

class ArgsManager {
 public:
  explicit ArgsManager(const ModelInfo &modelInfo) {
    for (const auto &var : modelInfo.vars) {
      exprs_.emplace_back(Expr(var));
    }
    tilingCaseId_ = modelInfo.tilingCaseId;
  }

  std::vector<Expr> GetInputVars() {
    std::vector<Expr> exprs;
    exprs.emplace_back(exprs_[0]);
    exprs.emplace_back(exprs_[1]);
    return exprs;
  }

  std::vector<Expr> GetSearchableVars() {
    std::vector<Expr> exprs;
    exprs.emplace_back(exprs_[2]);
    return exprs;
  }

  uint32_t GetTilingCaseId() {
      return tilingCaseId_;
  }

  Status Process() {
      return SUCCESS;
  }

 private:
  std::vector<Expr> exprs_;
  uint32_t tilingCaseId_;
};
} // namespace att
#endif