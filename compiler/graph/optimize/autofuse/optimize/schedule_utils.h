/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef __OPTIMIZE_SCHEDULE_UTILS_H__
#define __OPTIMIZE_SCHEDULE_UTILS_H__

#include "ascend_ir/ascend_ir_core/ascend_ir.h"
#include "ascend_ir/ascend_ir_core/ascend_ir_def.h"
namespace optimize {
class ScheduleUtils {
 public:
  static ge::ComputeType GetComputeType(const ge::AscNodePtr &node) {
    return node->attr.api.compute_type;
  }

  static bool IsElewise(const ge::AscNodePtr &node) {
    return node->attr.api.compute_type == ge::ComputeType::kComputeElewise;
  }

  static bool IsBroadcast(const ge::AscNodePtr &node) {
    return node->attr.api.compute_type == ge::ComputeType::kComputeBroadcast;
  }

  static bool IsReduce(const ge::AscNodePtr &node) {
    return node->attr.api.compute_type == ge::ComputeType::kComputeReduce;
  }

  static bool IsTranspose(const ge::AscNodePtr &node) {
    return node->attr.api.compute_type == ge::ComputeType::kComputeTranspose;
  }

  static bool IsLoad(const ge::AscNodePtr &node) {
    return node->attr.api.compute_type == ge::ComputeType::kComputeLoad;
  }

  static bool IsStore(const ge::AscNodePtr &node) {
    return node->attr.api.compute_type == ge::ComputeType::kComputeStore;
  }

  static bool IsConcat(const ge::AscNodePtr &node) {
    return node->attr.api.compute_type == ge::ComputeType::kComputeConcat;
  }

  static bool IsBuffer(const ge::AscNodePtr &node) {
    return node->attr.api.type == ge::ApiType::kAPITypeBuffer;
  }
};
}  // namespace optimize

#endif  //__OPTIMIZE_SCHEDULE_UTILS_H__
