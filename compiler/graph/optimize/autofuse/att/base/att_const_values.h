/**
 * Copyright (C) Huawei Technologies Co., Ltd. 2024 All rights reserved.
 *
 * Licensed unde the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the license is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef ATT_BASE_ATT_CONST_VALUE_H_
#define ATT_BASE_ATT_CONST_VALUE_H_
#include <string>
#include <cstdint>

namespace att {
const uint32_t kNumOne = 1u;
const uint32_t kNumTwo = 2u;
const size_t kBinaryOpFirstArgIdx = 0u;
const size_t kBinaryOpSecondArgIdx = 1u;
const std::string kNullStr = "";
const int32_t kMinusOne = -1;
const int32_t kConstOne = 1;
const int32_t kConstTwo = 2;
const size_t kSizeNumTwo = 2u;
const size_t kIndexOne = 1u;
const size_t kIndexTwo = 2u;
const int32_t kBaseTwo = 2;
const uint32_t SUCCESS = 0;
const uint32_t FAILED = 1;
const int32_t kMinDimLength = 1;
}  // namespace att

#endif  // ATT_BASE_ATT_CONST_VALUE_H_