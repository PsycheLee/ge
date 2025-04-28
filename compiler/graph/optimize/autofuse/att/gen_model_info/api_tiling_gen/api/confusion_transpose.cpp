/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
* This file is a part of the CANN Open Software.
* Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
* Please refer to the License for details. You may not use this file except in compliance with the License.
* THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
* INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
* See LICENSE in the root of the software repository for the full text of the License.
* ===================================================================================================================*/

#include "api_tiling_gen/api_tiling_gen_register.h"

namespace att {
const std::string kConfusionTransposeType = "Transpose";
// 临时修改，仅用于验证，后续正式方案上库后需要修改掉
std::string GetConfusionTransposeTilingDefine([[maybe_unused]] const std::string &tiling_data_type,
                                              [[maybe_unused]] const ge::AscGraph &graph,
                                              [[maybe_unused]] const ge::AscNodePtr &node) {
  return "void GetConfusionTransposeTilingInfo(int32_t stackBufferSize, uint32_t type_size) {}";
}
std::string GetConfusionTransposeTilingCall([[maybe_unused]] const std::string &tiling_data_type,
                                            [[maybe_unused]] const ge::AscGraph &graph,
                                            [[maybe_unused]] const ge::AscNodePtr &node) {
  std::string call_code;
  call_code.append("  constexpr uint32_t stackBufferSize = 32U;\n");
  call_code.append("  constexpr uint32_t type_size = 2U;\n");
  return call_code.append("  GetConfusionTransposeTilingInfo(stackBufferSize, type_size);");
}

std::string GetConfusionTransposeTilingHeadFiles([[maybe_unused]] const std::string &tiling_data_type,
                                                 [[maybe_unused]] const ge::AscGraph &graph,
                                                 [[maybe_unused]] const ge::AscNodePtr &node) {
  return "#include <set>";
}
REGISTER_API_TILING_FUNC(kConfusionTransposeType, GetConfusionTransposeTilingCall, GetConfusionTransposeTilingDefine,
                         GetConfusionTransposeTilingHeadFiles);
}  // namespace att