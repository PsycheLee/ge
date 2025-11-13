/**
 * @file acl_op_executor_json_parser.h
 *
 * Copyright (c) Huawei Technologies Co., Ltd. 2019-2020. All rights reserved.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
 */

#ifndef ACL_JSON_PARSER_H
#define ACL_JSON_PARSER_H

#include "nlohmann/json.hpp"
#include "acl/acl_base.h"
#include "acl_op_executor_log_inner.h"

namespace acl {
class JsonParser {
public:
    static aclError ParseJson(const char *const buffer, nlohmann::json &js);
    static aclError GetJsonCtxByKeyFromBuffer(const char *const buffer,
                                    std::string &strJsonCtx, const std::string &subStrKey, bool &found);
};
}
#endif // ACL_JSON_PARSER_H
