/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef ATT_TOPN_SOLUTION_GENERATOR_H_
#define ATT_TOPN_SOLUTION_GENERATOR_H_

#include <string>
#include <vector>

namespace att {
class TopnSolutionGenerator {
 public:
  static std::string GenGetTilingRequestStruct();
  static std::string GenCandidateSolutionStruct();
  static std::string GenGetTilingResponseStruct();
  static std::string GenScheduleResultContextStruct();
  static std::string GenGroupTilingContextStruct();
  static std::string GenGroupCandidateSolutionStruct(const std::string &tiling_data_type_name);
  static std::string GenGetTilingDataReprFunc(const std::string &tiling_type_name, bool is_uniq_group);
};
}  // namespace att

#endif  // ATT_TOPN_SOLUTION_GENERATOR_H_
