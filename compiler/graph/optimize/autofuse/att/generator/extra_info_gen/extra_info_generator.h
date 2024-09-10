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
#include "base/model_info.h"
#include "preprocess/args_manager.h"
namespace att {
struct ExtraInfoConfig {
  std::string tiling_data_type_name{"TilingData"};
  bool do_api_tiling{false};  // 控制高阶api tiling是否需要生成
  bool do_input_args_proc{false};  // 控制入参校验逻辑是否需要生成
  bool do_axes_calc{false};  // 控制外轴、尾轴等逻辑是否需要生成
  bool do_buf_use_calc{false};  // 控制buffer占用以及tensor大小等逻辑是否需要生成

  bool with_tiling_ctx{false};
};

class ExtraInfoGenerator {
 public:
  explicit ExtraInfoGenerator(const ExtraInfoConfig &config) : config_(config) {}
  ~ ExtraInfoGenerator() {}
  /**
   * @brief 获取tilingdata字段的定义
   * @param model_info_list 所有的modelinfo
   * @param type_name_to_definition_map tilingdata字段的类型名--tilingdata定义 例如 LoopNumData -- "struct LoopNumData {... }"
   */
  Status GetExtraTilingDataDef(const std::vector<ModelInfo> &model_info_list,
                               std::map<std::string, std::string> &type_name_to_definition_map);
 /**
   * @brief 获取tilingdata字段
   * @param model_info 一个modelinfo
   * @param tiling_vars 变量名
   */
  Status GetExtraTilingVars(const ModelInfo &model_info, std::set<std::string> &tiling_vars);

  /**
   * @brief 获取额外可推导的tilingdata字段的tiling实现
   * @param model_info 一个modelinfo，每个modelinfo需要生成的实现不一样。
   * @param tiling_name_to_impl 函数名--函数实现。例如，GenApiTiling -- GenApiTiling(TilingData& tiling_data) {...}
   */
  Status GetExtraTilingFuncDef(const ModelInfo &model_info, const ArgsManager &args_manager, 
                               std::map<std::string, std::string> &tiling_name_to_impl);

 private:
  void WriteCheckFunc(const ArgsManager &args_manager, std::pair<std::string, std::string> &func_call_to_def);
  void WriteAssignAttAndOutputSize(const ModelInfo &model_info, std::pair<std::string, std::string> &func_call_to_def);
  const ExtraInfoConfig &config_;
};
}  // namespace att
#endif // ATT_EXRTA_INFO_GENERATOR_H_