/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef INC_REGISTER_PLATFORM_INFOS_UTILS_H
#define INC_REGISTER_PLATFORM_INFOS_UTILS_H

#include "graph/ge_error_codes.h"
#include "platform/platform_info_def.h"
#include "platform/platform_infos_def.h"
#include "graph/op_desc.h"

constexpr ge::char_t const *kAiCoreCntIni = "ai_core_cnt";
constexpr ge::char_t const *kCubeCoreCntIni = "cube_core_cnt";
constexpr ge::char_t const *kVectorCoreCntIni = "vector_core_cnt";
constexpr ge::char_t const *kVectorcoreNum = "ge.vectorcoreNum";
constexpr ge::char_t const *kAiCoreNumOp = "_op_aicore_num";
constexpr ge::char_t const *kVectorCoreNumOp = "_op_vectorcore_num";
constexpr ge::char_t const *kSocInfo = "SoCInfo";

namespace ge {
class CoreNumUtils {
 public:
  static graphStatus ParseAicoreNumFromOption(std::map<std::string, std::string> &options);

  static graphStatus ParseAndValidateCoreNum(const std::string &param_name, const std::string &param_value_str,
                                                  int32_t min_value, int32_t max_value, int32_t &parsed_value);

  static graphStatus GetGeDefaultPlatformInfo(const std::string &soc_version, fe::PlatformInfo &platform_info);

  static graphStatus UpdateCoreCountWithOpDesc(const std::string &param_name, const std::string &op_core_num_str, int32_t soc_core_num,
                                          const std::string &res_key, std::map<std::string, std::string> &res);

  static graphStatus UpdatePlatformInfosWithOpDesc(const fe::PlatformInfo &platform_info, const ge::OpDescPtr &op_desc,
                                         fe::PlatFormInfos &platform_infos, bool &is_op_core_num_set);
};
}  // namespace ge

#endif  // INC_REGISTER_PLATFORM_INFOS_UTILS_H
