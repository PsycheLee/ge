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

#ifndef ATT_HIGH_PERF_TILING_CODE_GEN_IMPL_H_
#define ATT_HIGH_PERF_TILING_CODE_GEN_IMPL_H_

#include <string>
#include <set>
#include <map>
#include "tiling_code_gen_impl.h"

namespace att {
class HighPerfTilingCodeGenImpl : public TilingCodeGenImpl {
 public:
  explicit HighPerfTilingCodeGenImpl(const std::string &tiling_path) :
    TilingCodeGenImpl(tiling_path) {}
 protected:
  Status GenTilingSolver(const ModelInfo &model_info) override;
  void GenCommonSolver(const TilingModelInfo &tiling_model_info) override;
 private:
  void GenDerivedTilingCaseImplBefore(const ModelInfo &model_info);
  void GenDerivedTilingCaseImplAfter();
  void GenOptionParamCode(const ModelInfo &model_info);
  void GenContainerOrTensorOccupyCode(
    std::string &func_call_code, std::string &func_define_code,
    const std::map<std::string, Expr> &expr_map,
    std::set<std::string> &var_names);
};
}
#endif