/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef BASE_EXEC_RUNTIME_DEPLOY_MODEL_EVENTS_BUILDER_H
#define BASE_EXEC_RUNTIME_DEPLOY_MODEL_EVENTS_BUILDER_H

#include <string>
#include <vector>
#include <algorithm>
#include <memory>
#include "external/ge/ge_api_types.h"

namespace ge {
struct EventNode {
  std::string type;
  std::string group_name;
  std::string event_name;
  int32_t group_tag;
  int32_t model_peer_rank;
  int32_t logic_peer_rank;
};

class ModelEventsBuilder {
 public:
  explicit ModelEventsBuilder(const std::string &event_table) : event_table_(event_table) {};
  ~ModelEventsBuilder() = default;
  Status Build();
  const std::vector<EventNode> &GetModelEvents() const;
 private:
  std::vector<EventNode> event_nodes_;
  std::string event_table_;
};

class HcomExecUtils {
 public:
  static std::string ToJson(const std::vector<EventNode> &event_nodes);
};
} // namespace ge

#endif  // BASE_EXEC_RUNTIME_DEPLOY_MODEL_EVENTS_BUILDER_H
