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
  explicit HighPerfTilingCodeGenImpl(const std::string &op_name, const TilingCodeGenConfig &config, const TilingModelInfo &model_infos)
      : TilingCodeGenImpl(op_name, config, model_infos) {}

 protected:
  Status GenExternFuncDef() override;
  Status GenTilingImplPublicFunc() override;
  Status GenToolFuncs() override;
  Status GenSolverBaseClass() override;
  Status GenSolverTiling(const ModelInfo &model_info) override;
  Status GenDoTiling(const ModelInfo &model_info) override;
  Status GenExtraEvalFunc(const ModelInfo &model_info) override;
  Status GenExtraTilingData(const ModelInfo &model_info) override;
  Status GenExtraSummaryInfo(const ArgsManager &args_manager) override;
  Status GenGetTilingKey() override;
 private:
  // -----------------------以下函数生成评估函数---------------------------
  Status GenPipeTypeObj(const ModelInfo &model_info);
  Status GenGetObj(const ModelInfo &model_info);

  //该函数用于构造tiling data的set与get内容
  Status GenExtraParamCode(const ModelInfo &model_info, std::string &pass_code);
  Status GenGetSetTilingImpl(const ModelInfo &model_info);

  // 以下函数为多模板选择函数的补充
  Status GenFindPerfBetterTilingbyCaseId();
  Status GenGetTilingbyCaseId();
  
  //该函数用于生成extra tiling的相关参数
  Status GenOptionParamCode(const ModelInfo &model_info);
  Status GenExtraTilingFuncImpl(const ModelInfo &model_info);
  Status GenExtraTilingFuncInvoke(const ModelInfo &model_info);

  Status GenDoDtTiling(const ModelInfo &model_info);
  Status GenGetDtTiling();
};
}  // namespace att
#endif