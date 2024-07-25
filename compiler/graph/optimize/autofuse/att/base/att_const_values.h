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
const uint32_t g_num_one = 1u;
const uint32_t g_num_two = 2u;
const size_t g_binary_op_first_arg_idx = 0u;
const size_t g_binary_op_second_arg_idx = 1u;
const std::string g_null_str = "";
const int32_t g_minus_one = -1;
const int32_t g_const_one = 1;
const int32_t g_const_two = 2;
const size_t g_size_num_two = 2u;
const size_t g_index_one = 1u;
const size_t g_index_two = 2u;
const int32_t g_base_two = 2;
const uint32_t SUCCESS = 0;
const uint32_t FAILED = 1;
const int32_t g_min_dim_length = 1;
}  // namespace att

#endif  // ATT_BASE_ATT_CONST_VALUE_H_