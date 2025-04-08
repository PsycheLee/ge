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

#ifndef ATT_TILING_CODE_GENERATOR_H_
#define ATT_TILING_CODE_GENERATOR_H_

#include "base/model_info.h"
#include "tiling_code_gen_impl.h"
#include "generator_config.h"
#include "decision_tree/decision_tree_gen.h"
#include "high_perf_tiling_code_gen_impl.h"
#include "axes_reorder_tiling_code_gen_impl.h"
#include "golden_tiling_code_gen_impl.h"

namespace att {
class TilingCodeGenerator {
 public:
  Status GenTilingCode(const std::string &op_type, const TilingModelInfo &model_infos,
                       const TilingCodeGenConfig &config, std::map<std::string, std::string> &tiling_res);
  Status GenTilingCode(const std::string &op_type, const TilingModelInfo &model_infos,
                       const TilingCodeGenConfig &config);
  // for autofuse
  Status GenTilingCode(const std::string &op_type,
                       const std::map<size_t, std::map<size_t, std::vector<ModelInfo>>> &model_infos,
                       const TilingCodeGenConfig &config,
                       std::map<std::string, std::string> &tiling_res);
 protected:
  virtual TilingCodeGenImplPtr CreateTilingCodeGenImpl(const std::string &op_name, const TilingCodeGenConfig &config,
                                                       const TilingModelInfo &model_infos,
                                                       const bool is_uniq_group);
private:
  Status GenTilingCode(const std::string &op_type, const TilingModelInfo &model_infos,
                        const TilingCodeGenConfig &config, const bool is_uniq_group,
                        std::map<std::string, std::string> &tiling_res);
  Status GenTilingHead(const std::string &op_type, const TilingModelInfo &all_model_infos, const bool is_uniq_group,
                        const TilingCodeGenConfig &config, std::map<std::string, std::string> &tiling_res);
  Status GenTilingBody(const std::string &op_type, const TilingModelInfo &all_model_infos, const bool is_uniq_group,
                        const TilingCodeGenConfig &config, std::map<std::string, std::string> &tiling_res);
  Status GenTilingTail(const std::string &op_type, const TilingModelInfo &all_model_infos, const bool is_uniq_group,
                        const TilingCodeGenConfig &config, std::map<std::string, std::string> &tiling_res);
};
}  // namespace att
#endif