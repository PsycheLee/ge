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
  Status GenTilingSolver(const ModelInfo &model_info) override;
  void GenSelectTiling() override;
  void GenConfig() override;
  void GenAdditionalFunc() override;
  void GenEntranceFunc() override;
  void GenCommonSolver() override;
  void GenDTEntrance() override;

 private:
  void ReadWriteOpTilingFunc();
  void EvaluateOpTilingFunc();
  void GenFindPerfBetterTilingbyCaseId();
  void GenSelectBestTiling();
  void GenDoTiling(const ModelInfo &model_info, const std::string &invoke_codes);
  void GenEvaluateTiling(int tilingId);
  void GenGetSetTilingImpl(const ModelInfo &model_info);
  void GenExtraTilingFuncInvoke(const ModelInfo &model_info);
  void GenExtraTilingFuncImpl(const ModelInfo &model_info);
  Status GenOptionParamCode(const ModelInfo &model_info);
  void GenPassExtraCode(const ModelInfo &model_info, std::string &pass_code);
};
}  // namespace att
#endif