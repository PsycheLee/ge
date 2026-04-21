/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "graph/build/stream/dag_adapter.h"
#include "graph/build/dag/dag_stream_allocator.h"
#include "register/register_custom_pass.h"

namespace {

// 负载均衡策略：轮询分配计算节点到 stream
void BalancedStreamAllocation(minidag::DAGGraph& g, minidag::StreamAllocConfig& cfg) {
    int64_t stream_counter = 0;
    int64_t max_used = 0;

    for (auto& node : g.GetAllNodes()) {
        if (node->GetType() == "Data" || node->GetType() == "NetOutput") {
            node->SetStreamId(0);
        } else {
            int64_t stream_id;
            if (cfg.max_stream_id < 0) {
                // 无上限：自由分配
                stream_id = stream_counter + 1;
            } else {
                // 有上限：收敛到允许范围
                stream_id = (stream_counter % (cfg.max_stream_id + 1));
            }
            node->SetStreamId(stream_id);
            max_used = std::max(max_used, stream_id);
            stream_counter++;
        }
    }
    cfg.required_streams = max_used + 1;
}

}  // namespace

REGISTER_CUSTOM_PASS("MiniDAGStreamPass")
    .CustomAllocateStreamPassFn([](const ge::ConstGraphPtr& graph,
                                    ge::StreamPassContext& context) -> ge::Status {
        ge::AscendString graph_name;
        graph->GetName(graph_name);
        std::string name(graph_name.GetString());

        if (name.find("minidag") == std::string::npos &&
            name.find("MiniDAG") == std::string::npos &&
            !name.empty()) {
            return ge::SUCCESS;
        }

        auto dag = minidag::DAGAdapter::FromGEGraph(graph);
        if (dag == nullptr) {
            return ge::FAILED;
        }

        // Step 1: Apply 执行策略（无上限分析）
        minidag::StreamAllocConfig config{-1, 0};
        minidag::DagStreamAllocator::Apply(*dag, BalancedStreamAllocation, config);

        // Step 2: 按需分配 stream
        for (int64_t i = 0; i < config.required_streams; ++i) {
            (void)context.AllocateNextStreamId();
        }

        // Step 3: 刷新到 GE
        auto ret = minidag::DAGAdapter::RefreshStreamIdsToGE(*dag, graph, context);
        return (ret == ge::GRAPH_SUCCESS) ? ge::SUCCESS : ge::FAILED;
    })
    .Stage(ge::CustomPassStage::kAfterAssignLogicStream);