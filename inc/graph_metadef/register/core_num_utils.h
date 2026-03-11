/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef INC_REGISTER_CORE_NUM_UTILS_H
#define INC_REGISTER_CORE_NUM_UTILS_H

#include "graph/ge_error_codes.h"
#include "platform/platform_info_def.h"
#include "platform/platform_infos_def.h"
#include "graph/op_desc.h"

namespace ge {
const std::string kAiCoreCntIni = "ai_core_cnt";
const std::string kCubeCoreCntIni = "cube_core_cnt";
const std::string kVectorCoreCntIni = "vector_core_cnt";
const std::string kVectorCoreNum = "ge.vectorcoreNum";
const std::string kAiCoreNumOp = "_op_aicore_num";
const std::string kVectorCoreNumOp = "_op_vectorcore_num";
const std::string kEffectiveAiCoreSource = "_effective_aicore_source";
const std::string kEffectiveVectorCoreSource = "_effective_vectorcore_source";
const std::string kSocInfo = "SoCInfo";

enum class CoreNumSource : int64_t {
  kUnset = 0,
  kOp = 1,
  kSession = 2,
  kGlobal = 3,
  kDevice = 4,
  kAvailable = 5,
};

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

  static graphStatus UpdatePlatformInfosWithMap(std::map<std::string, std::string> &res,
                                                fe::PlatFormInfos &platform_infos);

  static graphStatus ParseCoreNumFromPlatformInfos(const fe::PlatFormInfos &platform_infos, const std::string &key,
                                                   int32_t &core_num);

  static graphStatus BuildEffectivePlatformInfos(const ge::OpDescPtr &op_desc, const fe::PlatformInfo &platform_info,
                                                 const fe::PlatFormInfos &platform_infos,
                                                 fe::PlatFormInfos *&effective_platform_infos);

  static graphStatus ParseCoreNumSourceValue(const std::string &param_name, int64_t source_value,
                                             CoreNumSource &source);

  static graphStatus ParseCoreNumSourceAttr(const ge::OpDescPtr &op_desc, const std::string &attr_name,
                                            CoreNumSource &source, bool &has_attr);

  static int32_t ResolveRuntimeCoreNum(int32_t serialized_value, bool has_serialized_value,
                                       CoreNumSource source, int32_t runtime_baseline);

  static bool NeedModelScopedPlatformMemory(CoreNumSource aic_source, CoreNumSource vec_source);
};
}  // namespace ge

#endif  // INC_REGISTER_CORE_NUM_UTILS_H
