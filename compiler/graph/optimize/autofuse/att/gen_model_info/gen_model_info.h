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

#ifndef GEN_MODEL_INFO_H_
#define GEN_MODEL_INFO_H_

#include <string>
#include <vector>
#include <map>
#include "log.h"
#include "base_types.h"
#include "error_code.h"
#include "model_info.h"
#include "parser/tuning_space.h"
#include "ascend_ir/ascend_ir_core/ascend_ir.h"

namespace att {
Status GenerateModelInfo(const ge::AscGraph &graph, ModelInfo &model_info, TuningSpacePtr &tuning_space,
                         const uint32_t tiling_case_id = 0U);
Status GenerateModelInfo(const std::vector<ge::AscGraph> &graph_list, std::vector<ModelInfo> &model_info_list);
Status GenerateModelInfo(const std::vector<ge::AscGraph> &graph_list, std::vector<ModelInfo> &model_info_list,
                         const std::map<std::string, std::string> &options);
Status MakeJson(ModelInfo &model_info, std::string &json_info);
Status MakeJson(std::vector<ModelInfo> &model_info_list, std::string &json_info);
} // namespace att

#endif // GEN_MODEL_INFO_H_
