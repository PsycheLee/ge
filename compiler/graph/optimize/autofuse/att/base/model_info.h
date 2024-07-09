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

#ifndef ATT_MODEL_INFO_H_
#define ATT_MODEL_INFO_H_

#include <vector>
#include <string>

namespace att {
struct ModelInfo {
    uint32_t tilingCaseId;
    std::vector<std::string> vars;
};
using TilingModelInfo = std::vector<ModelInfo>;

enum class TilingImplType {
    HIGH_PERF,
    MAX,
};

struct TilingCodeGenConfig {
  TilingImplType type;
  std::string path;
};
} // namespace att
#endif