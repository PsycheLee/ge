/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "cann_kb_api.h"

namespace CannKb {
CANN_KB_STATUS PyInterfaceIinalize() {
  return CANN_KB_STATUS::CANN_KB_SUCC;
}

CANN_KB_STATUS PyInterfaceFinalize() {
  return CANN_KB_STATUS::CANN_KB_SUCC;
}

CANN_KB_STATUS CannKbInit(const std::map<std::string, std::string> &sys_config,
                          const std::map<std::string, std::string> &load_config) {
  return CANN_KB_STATUS::CANN_KB_SUCC;
}

CANN_KB_STATUS CannKbFinalize() {
  return CANN_KB_STATUS::CANN_KB_SUCC;
}

CANN_KB_STATUS CannKbSearch(const std::string &info_dict,
                            const std::map<std::string, std::string> &search_config,
                            std::vector<std::map<std::string, std::string>> &search_result) {
  if (info_dict == "ScatterNdUpdate") {
    std::map<std::string, std::string> knowledge_map;
    knowledge_map.emplace("knowledge", "{\"dynamic_compile_static\":\"false\", \"op_impl_switch\":\"dsl\"}");
    search_result.push_back(knowledge_map);
  }
  if (info_dict == "AA") {
    std::map<std::string, std::string> knowledge_map;
    knowledge_map.emplace("knowledge", "{\"input0\":\"NHWC\", \"output0\":\"NHWC\"}");
    search_result.push_back(knowledge_map);
  }
  if (info_dict == "BB") {
    std::map<std::string, std::string> knowledge_map;
    knowledge_map.emplace("knowledge", "{\"input0\":\"NHWC\"}");
    search_result.push_back(knowledge_map);
  }
  if (info_dict == "BBB") {
    std::map<std::string, std::string> knowledge_map;
    knowledge_map.emplace("knowledge", "");
    search_result.push_back(knowledge_map);
  }
  if (info_dict == "BBBB") {
    std::map<std::string, std::string> knowledge_map;
    knowledge_map.emplace("knowledge", "{\"input0\":\"NCHW\", \"output0\":\"NCHW\"}");
    search_result.push_back(knowledge_map);
  }
  if (info_dict == "BBBBB") {
    std::map<std::string, std::string> knowledge_map;
    knowledge_map.emplace("knowledge", "{\"input0\":\"NCHW\", \"output0\":\"NCHW\",(),[]}");
    search_result.push_back(knowledge_map);
  }
  return CANN_KB_STATUS::CANN_KB_SUCC;
}
}
