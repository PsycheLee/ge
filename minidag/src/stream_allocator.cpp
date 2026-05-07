/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "minidag/stream_allocator.h"
#include <algorithm>
#include <unordered_map>

namespace minidag {

int64_t StreamAllocator::AllocateRoundRobin(int64_t &counter, int32_t max_streams) {
    int64_t result = counter % static_cast<int64_t>(max_streams);
    counter++;
    return result;
}

void StreamAllocator::ByLoadBalance(DAGGraph &graph, int32_t max_streams) {
    if (max_streams <= 0) {
        return;
    }

    graph.TopologicalSort();

    std::vector<int64_t> stream_loads(static_cast<size_t>(max_streams), 0);

    auto nodes = graph.GetAllNodes();
    std::sort(nodes.begin(), nodes.end(),
              [](const std::shared_ptr<DAGNode> &a, const std::shared_ptr<DAGNode> &b) {
                  return a->GetTopoId() < b->GetTopoId();
              });

    for (auto &node : nodes) {
        int64_t min_load_stream = 0;
        int64_t min_load = stream_loads[0];
        for (int32_t i = 1; i < max_streams; ++i) {
            if (stream_loads[static_cast<size_t>(i)] < min_load) {
                min_load = stream_loads[static_cast<size_t>(i)];
                min_load_stream = static_cast<int64_t>(i);
            }
        }
        node->SetStreamId(min_load_stream);
        stream_loads[static_cast<size_t>(min_load_stream)] +=
            static_cast<int64_t>(node->GetCost().compute_cycles);
    }
}

void StreamAllocator::ByCostAware(DAGGraph &graph, int32_t max_streams) {
    if (max_streams <= 0) {
        return;
    }

    graph.TopologicalSort();

    struct StreamInfo {
        int64_t compute_cycles = 0;
        int64_t memory_usage = 0;
        int64_t node_count = 0;
    };

    std::vector<StreamInfo> stream_info(static_cast<size_t>(max_streams));

    auto nodes = graph.GetAllNodes();
    std::sort(nodes.begin(), nodes.end(),
              [](const std::shared_ptr<DAGNode> &a, const std::shared_ptr<DAGNode> &b) {
                  return a->GetTopoId() < b->GetTopoId();
              });

    for (auto &node : nodes) {
        const auto &cost = node->GetCost();

        int64_t best_stream = 0;
        double best_score = -1.0;

        for (int32_t i = 0; i < max_streams; ++i) {
            auto &info = stream_info[static_cast<size_t>(i)];
            double compute_score = 1.0 / (1.0 + static_cast<double>(info.compute_cycles));
            double memory_score = 1.0 / (1.0 + static_cast<double>(info.memory_usage));
            double balance_score = 1.0 / (1.0 + static_cast<double>(info.node_count));

            double total_score = compute_score * 0.5 + memory_score * 0.3 + balance_score * 0.2;

            if (total_score > best_score) {
                best_score = total_score;
                best_stream = static_cast<int64_t>(i);
            }
        }

        node->SetStreamId(best_stream);

        auto &selected_info = stream_info[static_cast<size_t>(best_stream)];
        selected_info.compute_cycles += static_cast<int64_t>(cost.compute_cycles);
        selected_info.memory_usage += static_cast<int64_t>(cost.memory_usage);
        selected_info.node_count++;
    }
}

void StreamAllocator::ByTopological(DAGGraph &graph, int32_t max_streams) {
    if (max_streams <= 0) {
        return;
    }

    graph.TopologicalSort();

    auto nodes = graph.GetAllNodes();
    std::sort(nodes.begin(), nodes.end(),
              [](const std::shared_ptr<DAGNode> &a, const std::shared_ptr<DAGNode> &b) {
                  return a->GetTopoId() < b->GetTopoId();
              });

    int64_t counter = 0;
    for (auto &node : nodes) {
        node->SetStreamId(AllocateRoundRobin(counter, max_streams));
    }
}

void StreamAllocator::Apply(DAGGraph &graph, StreamAllocFunc func) {
    if (func) {
        func(graph);
    }
}

}  // namespace minidag
