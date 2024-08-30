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

#ifndef ATT_TILING_CODE_GEN_IMPL_H_
#define ATT_TILING_CODE_GEN_IMPL_H_

#include <string>
#include <set>
#include <memory>
#include "code_printer.h"
#include "error_code.h"
#include "model_info.h"
#include "generator_config.h"

namespace att {
class TilingCodeGenImpl {
 public:
  explicit TilingCodeGenImpl(const std::string &tiling_path);
  Status GenTiling(const TilingModelInfo &tiling_model_info);

 protected:
  virtual Status GenTilingSolver(const ModelInfo &model_info) = 0;
  virtual void GenCommonSolver(const TilingModelInfo &tiling_model_info) {}
  CodePrinter tiling_data_;
  CodePrinter tiling_func_;
  CodePrinter tiling_data_check_func_;
  std::string output_path_;
 private:
  Status GenTilingData(const TilingModelInfo &tiling_model_info);
  void GenConfig();
  void GenTilingDataHead();
  void GenTilingDataTail();
  void GenCommonCode();
  void GenCalTiling(const TilingModelInfo &tiling_model_info);
  void GenTryTiling(const TilingModelInfo &tiling_model_info);
  void GenEntrance(const TilingModelInfo &tiling_model_info);
  void GenOptionParam(const ModelInfo &model_info,
                      std::set<std::string> &tiling_data_vars);
  void GenTensorParam(const ModelInfo &model_info,
                      std::set<std::string> &tiling_data_vars);
  void GenContainerParam(const ModelInfo &model_info,
                         std::set<std::string> &tiling_data_vars);
  void GenEntranceHead();
  void GenEntranceTail();
};

using TilingCodeGenImplPtr = std::shared_ptr<TilingCodeGenImpl>;
} // namespace att
#endif
