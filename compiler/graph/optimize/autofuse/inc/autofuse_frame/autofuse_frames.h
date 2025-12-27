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

#ifndef __INC_AUTOFUSE_FRAME_AUTOFUSE_FRAME_H__
#define __INC_AUTOFUSE_FRAME_AUTOFUSE_FRAME_H__

#include <cstdint>

#include "ge_common/ge_api_types.h"
#include "graph/gnode.h"

namespace ge {
extern "C" {
class Counter;
using CounterPtr = Counter*;
ge::Status LoweringAndCanFuse(const ge::ComputeGraphPtr &graph);
ge::Status LoweringAndCanFuseWithCounter(const ge::ComputeGraphPtr &graph, CounterPtr counter);
}
class Counter {
 public:
  Counter() = default;
  virtual ~Counter() = default;
  virtual int64_t NextId() = 0;
};
}  // namespace autofusion

#endif
