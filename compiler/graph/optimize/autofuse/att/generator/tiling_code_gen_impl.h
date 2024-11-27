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
#include "tiling_data_gen/tiling_data_generator.h"
#include "extra_info_gen/extra_info_generator.h"

namespace att {
class TilingCodeGenImpl {
 public:
  TilingCodeGenImpl(const std::string &op_name, const TilingCodeGenConfig &config, const TilingModelInfo &tiling_model_info);
  Status GenTiling(std::map<std::string, std::string> &tiling_res);

 protected:
  virtual Status GenTilingSolver(const ModelInfo &model_info) = 0;
  virtual void GenConfig() {};
  virtual void GenAdditionalFunc() {};
  virtual void GenEntranceFunc();
  virtual void GenDTEntrance() {};
  virtual void GenSelectTiling() {};
  virtual void GenCommonSolver() {};
  void GenImplPtr();
  CodePrinter tiling_data_;
  CodePrinter tiling_func_;
  std::string op_name_;
  std::string output_path_;
  TilingCodeGenConfig config_;
  ExtraInfoConfig extra_info_config_;
  TilingDataGenerator tiling_data_manager_;
  ExtraInfoGenerator extra_info_generator_;
  const TilingModelInfo &tiling_model_info_;
 private:
  Status GenTilingData(const TilingModelInfo &tiling_model_info, std::string &tiling_data_def);
  void GenTilingDataHead();
  void GenTilingDataTail();
  void GenCommonCode();
  void GenDoOpTiling();
  void GenObtainTIling();
  void GenEntrance();
  void GenCtxTiling();
  void GenParseInfo();
  void GenPostTiling();
  void GenIncludeMacro();
  void GenDurationCommonCode();
  Status GenHardwareCons();
  Status GenPipeTypeObj();
  Status GenGetObj();
  Status GenSummary();
  Status GenCtxTemplate();
  Status GetRelatedHardware(std::map<std::string, std::string> &hardware_info);
  Status GenCheckPlatform();
  Status GenCtxPreTiling();
  Status GenBaseTilingData(const std::vector<ModelInfo> &model_info_list,
                           std::map<std::string, std::string> &type_name_to_definition);
  void WriteTilingData();
  void GenCheckImpl();
  void GenSetTilingImpl();
  Status GenExtraInfoImpl();
};

using TilingCodeGenImplPtr = std::shared_ptr<TilingCodeGenImpl>;
} // namespace att
#endif
