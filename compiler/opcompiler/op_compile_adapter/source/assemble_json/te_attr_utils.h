/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2018-2024. All rights reserved.
 * Description: te_attr_utils.h
 */

#ifndef ATC_OPCOMPILER_TE_FUSION_SOURCE_ASSEMBLE_JSON_TE_ATTR_UTILS_H_
#define ATC_OPCOMPILER_TE_FUSION_SOURCE_ASSEMBLE_JSON_TE_ATTR_UTILS_H_

#include <nlohmann/json.hpp>
#include "tensor_engine/tbe_attr_value.h"
#include "inc/te_fusion_types.h"

namespace te {
namespace fusion {
void SetAttrDtype2Json(const TbeAttrValue &cattr, nlohmann::json &jsonData);
void GetAttrValueToJson(const TbeAttrValue &attrValue, nlohmann::json &attrValueJson, NullDesc &nullDesc);
void GetAttrValueToJson(const TbeAttrValue &attrValue, nlohmann::json &attrValueJson);
}
}
#endif  // ATC_OPCOMPILER_TE_FUSION_SOURCE_ASSEMBLE_JSON_TE_ATTR_UTILS_H_