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

#ifndef GEN_API_TILING_H_
#define GEN_API_TILING_H_

#include <string>
#include <map>
#include "ascendc_ir/ascendc_ir_core/ascendc_ir.h"
#include "base/base_types.h"
#include "gen_autofuse_api_tiling.h"

namespace att {
struct ApiTilingParams {
  ge::AscGraph graph;
  std::string tiling_data_type;
};

ge::Status GetApiTilingInfo(const uint32_t tiling_case_id, const ApiTilingParams &params,
                            std::map<std::string, NodeApiTilingCode> &node_name_to_api_code);
}  // namespace att
#endif  // GEN_API_TILING_H_
