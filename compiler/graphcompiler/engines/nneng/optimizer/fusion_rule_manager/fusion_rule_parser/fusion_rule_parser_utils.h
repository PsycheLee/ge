/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef FUSION_ENGINE_OPTIMIZER_FUSION_RULE_MANAGER_FUSION_RULE_PARSER_FUSION_RULE_PARSER_UTILS_H_
#define FUSION_ENGINE_OPTIMIZER_FUSION_RULE_MANAGER_FUSION_RULE_PARSER_FUSION_RULE_PARSER_UTILS_H_

#include <map>
#include <memory>
#include <nlohmann/json.hpp>
#include <string>
#include "common/fe_utils.h"
#include "graph/utils/attr_utils.h"
#include "ops_kernel_store/fe_ops_kernel_info_store.h"

namespace fe {
Status GetFromJson(const nlohmann::json &json_object, std::string &str);

bool AnalyseCheckMap(const std::map<std::string, bool> &check_map);

/*
 * @brief: Split input string by format "key:value"
 */
Status SplitKeyValueByColon(const std::string &str, std::string &key, std::string &value);

/*
 * @brief: Split input string by format "key.value"
 */
Status SplitKeyValueByDot(const std::string &str, std::string &key, std::string &value);

Status StringToInt(const std::string &str, int &value);

Status StringToInt64(const std::string &str, int64_t &value);

Status StringToFloat(const std::string &str, float &value);
/*
 * @brief: Get value stored in GeAttrValue, and convert it to string.
 */
std::string GetStrFromAttrValue(ge::GeAttrValue &attr_value);

std::string GetStrOfInt(ge::GeAttrValue &attr_value);

std::string GetStrOfFloat(ge::GeAttrValue &attr_value);

std::string GetStrOfBool(ge::GeAttrValue &attr_value);

std::string GetStrOfListInt(ge::GeAttrValue &attr_value);

std::string GetStrOfListFloat(ge::GeAttrValue &attr_value);

std::string GetStrOfListBool(ge::GeAttrValue &attr_value);
class FusionRuleParserUtils {
 public:
  FusionRuleParserUtils() : ops_kernel_info_store_ptr_(nullptr) {}

  ~FusionRuleParserUtils() {}

  static FusionRuleParserUtils *Instance() {
    static FusionRuleParserUtils instance;
    return &instance;
  }

  void SetValue(FEOpsKernelInfoStorePtr ops_kernel_info_store_ptr) {
    std::lock_guard<std::mutex> lock_guard(ops_kernel_info_mutex_);
    ops_kernel_info_store_ptr_ = ops_kernel_info_store_ptr;
  }

  FEOpsKernelInfoStorePtr GetValue() {
    std::lock_guard<std::mutex> lock_guard(ops_kernel_info_mutex_);
    return ops_kernel_info_store_ptr_;
  }

 private:
  FEOpsKernelInfoStorePtr ops_kernel_info_store_ptr_;
  std::mutex ops_kernel_info_mutex_;
};

}  // namespace fe

#endif  // FUSION_ENGINE_OPTIMIZER_FUSION_RULE_MANAGER_FUSION_RULE_PARSER_FUSION_RULE_PARSER_UTILS_H_
