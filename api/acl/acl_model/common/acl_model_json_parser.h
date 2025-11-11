/**
* @file acl_model_json_parser.h
*
* Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
*
* This program is distributed in the hope that it will be useful,
* but WITHOUT ANY WARRANTY; without even the implied warranty of
* MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
 */

#ifndef ASCEND_COMMON_JSON_PARSER_H_
#define ASCEND_COMMON_JSON_PARSER_H_

#include "nlohmann/json.hpp"
#include "acl/acl_base.h"

namespace acl {
class JsonParser {
public:
  static aclError ParseJson(const char *const configStr, nlohmann::json &js);
  static aclError GetJsonCtxByKey(const char *const configStr,
                                  std::string &strJsonCtx, const std::string &subStrKey, bool &found);
};
} // namespace acl

#endif  // ASCEND_COMMON_JSON_PARSER_H_