/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ASCIR_COMMON_H_
#define ASCIR_COMMON_H_

namespace ge {
namespace ascir {
  bool OnlySecondInputSupportScalar(const std::vector<bool> &is_scalar_list);
  [[nodiscard]] std::pair<std::vector<ge::DataType>, std::vector<ge::DataType>>
  GetConversionFromDtypeMap(const ge::AscNode &node, const std::map<ge::DataType, ge::DataType> &dtype_conversion_map);
  bool IsAllVecAxisContinuous(const ge::AscNode &node);
  Status ValidateShapeConsistencyWithSingleOutput(const ge::AscNode &node, std::vector<size_t> support_brc_list = {});
  bool IsNodeHasScalarInput(const ge::AscNode &node);
  bool IsNodeFirstInputScalar(const ge::AscNode &node);
}  // namespace ascir
}  // namespace ge

#endif  // ASCIR_COMMON_H_