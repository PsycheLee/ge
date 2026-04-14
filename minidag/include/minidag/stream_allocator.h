/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MINIDAG_STREAM_ALLOCATOR_H_
#define MINIDAG_STREAM_ALLOCATOR_H_

#include <functional>
#include <cstdint>

#include "minidag/graph.h"

namespace minidag {

using StreamAllocFunc = std::function<void(DAGGraph &)>;

class StreamAllocator {
public:
    StreamAllocator() = delete;
    ~StreamAllocator() = delete;

    static void ByLoadBalance(DAGGraph &graph, int32_t max_streams);
    static void ByCostAware(DAGGraph &graph, int32_t max_streams);
    static void ByTopological(DAGGraph &graph, int32_t max_streams);

    static void Apply(DAGGraph &graph, StreamAllocFunc func);

private:
    static int64_t AllocateRoundRobin(int64_t &counter, int32_t max_streams);
};

}  // namespace minidag

#endif  // MINIDAG_STREAM_ALLOCATOR_H_
