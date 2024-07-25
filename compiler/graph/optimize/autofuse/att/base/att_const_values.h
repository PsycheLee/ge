/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================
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