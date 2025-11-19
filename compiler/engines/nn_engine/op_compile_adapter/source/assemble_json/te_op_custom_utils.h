/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2018-2024. All rights reserved.
 * Description: te_json_assemble.h
 */

#ifndef ATC_OPCOMPILER_TE_FUSION_SOURCE_ASSEMBLE_JSON_TE_OP_CUSTOM_UTILS_H_
#define ATC_OPCOMPILER_TE_FUSION_SOURCE_ASSEMBLE_JSON_TE_OP_CUSTOM_UTILS_H_

#include <vector>
#include <nlohmann/json.hpp>
#include "graph/node.h"

namespace te {
namespace fusion {
bool ChangeInputDescShape(const std::vector<ge::Node *> &teGraphNode,
                          const ge::Node *currNode, const std::vector<int64_t> &currShape,
                          uint32_t inputGroupIdx, nlohmann::json &inputDescJson);
}
}
#endif  // ATC_OPCOMPILER_TE_FUSION_SOURCE_ASSEMBLE_JSON_TE_OP_CUSTOM_UTILS_H_
