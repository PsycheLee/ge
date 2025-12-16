/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2018-2024. All rights reserved.
 * Description: te_json_utils.h
 */

#ifndef ATC_OPCOMPILER_TE_FUSION_SOURCE_ASSEMBLE_JSON_TE_JSON_UTILS_H_
#define ATC_OPCOMPILER_TE_FUSION_SOURCE_ASSEMBLE_JSON_TE_JSON_UTILS_H_

#include <string>
#include <nlohmann/json.hpp>

namespace te {
namespace fusion {
class TeJsonUtils {
public:
    static void DeleteValuesFromJson(const std::string &key, nlohmann::json &nodeJson);
    static bool CheckIfOutputNode(const std::string &name, const nlohmann::json &jsonData);
    static void GenerateFusionName(const nlohmann::json &jsonData, std::string &fusionName);
    static bool FilterJsonValueFromJsonListByKey(const std::string &key, const std::string &keyValue,
                                                 nlohmann::json &jsonList);
};
}
}
#endif  // ATC_OPCOMPILER_TE_FUSION_SOURCE_ASSEMBLE_JSON_TE_JSON_UTILS_H_