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

#ifndef ATT_EXTRA_INFO_GENERATOR_H_
#define ATT_EXRTA_INFO_GENERATOR_H_
#include <set>
#include <vector>
#include <string>
#include "log.h"
#include "error_code.h"
#include "common_utils/error_code.h"
#include "base/model_info.h"
#include "preprocess/args_manager.h"
#include "extra_info_config.h"
#include "tiling_data_gen/tiling_data_generator.h"
namespace att {
class ExtraInfoGenerator {
 public:
  ExtraInfoGenerator(const ExtraInfoConfig &config, const std::vector<ModelInfo> &model_info_list,
                     const TilingDataGenerator &tiling_data_manager)
      : config_(config), tiling_data_generator_(tiling_data_manager), model_info_list_(model_info_list) {}
  ~ExtraInfoGenerator() = default;
  /**
   * @brief 获取所有的modelinfo tilingdata字段的定义
   * @param model_info_list
   * @param type_name_to_definition_map tilingdata字段的类型名--tilingdata定义 例如 LoopNumData -- "struct LoopNumData
   * {... }"
   */
  Status GetExtraTilingDataDef(std::map<std::string, std::string> &type_name_to_definition_map);
  /**
   * @brief 获取tilingdata字段
   * @param const uint32_t tiling_key 一个modelinfo
   * @param tiling_vars 变量名
   */
  Status GetExtraTilingVars(const uint32_t tiling_key, std::set<std::string> &tiling_vars);

  /**
   * @brief 获取额外可推导的tilingdata字段的tiling实现
   * @param const uint32_t tiling_key 一个modelinfo，每个modelinfo需要生成的实现不一样。
   * @param tiling_name_to_impl 函数名--函数实现。例如，GenApiTiling -- GenApiTiling(TilingData& tiling_data) {...}
   */
  Status GetExtraTilingFuncDef(const uint32_t tiling_key, const ArgsManager &args_manager,
                               std::map<std::string, std::string> &tiling_name_to_impl);
  Status GetAttrCheck(const ArgsManager &args_manager, std::vector<std::string> &impl_code);
  Status GetExtraCheckFuncDef(const ModelInfo &model_info, const ArgsManager &args_manager,
                              std::vector<std::string> &impl_code);
  Status TilingBackAxisFuncDef(const ModelInfo &model_info, const ArgsManager &args_manager, std::string &impl_code);

 private:
  void WriteCheckNumFunc(const ArgsManager &args_manager, std::vector<std::string> &def_func,
                         std::vector<std::string> &call_func);
  void WriteCheckDtypeFunc(const ArgsManager &args_manager, std::vector<std::string> &def_func,
                           std::vector<std::string> &call_func);
  void WriteCheckFormatFunc(const ArgsManager &args_manager, std::vector<std::string> &def_func,
                            std::vector<std::string> &call_func);
  Status WriteCheckShapeDimFunc(const ArgsManager &args_manager, std::vector<std::string> &def_func,
                                std::vector<std::string> &call_func);
  void WriteCheckShapeFunc(const ArgsManager &args_manager, std::vector<std::string> &def_func,
                           std::vector<std::string> &call_func);
  void WriteCheckCoverFunc(const ArgsManager &args_manager, std::vector<std::string> &def_func,
                           std::vector<std::string> &call_func);
  void WriteCheckFunc(const ArgsManager &args_manager, std::pair<std::string, std::string> &func_call_to_def);
  void WriteAssignAttAndOutputSize(const ModelInfo &model_info, std::pair<std::string, std::string> &func_call_to_def);
  std::string WriteCoreParamData(const ModelInfo &model_info, const TilingDataGenType tiling_data_gen_type,
                                 std::set<std::string> &tiling_data_vars);
  const ModelInfo *GetModelInfo(const uint32_t tiling_key) const;
  const TilingDataGenerator &tiling_data_generator_;
  const ExtraInfoConfig &config_;
  const std::vector<ModelInfo> &model_info_list_;
};
Status GetDimCheckCode(std::string &check_codes,
                       std::map<std::string, std::map<uint32_t, std::vector<int64_t>>> axis_map);
}  // namespace att
#endif  // ATT_EXRTA_INFO_GENERATOR_H_