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

// 简单负载均衡策略：使用已分配的stream进行轮询分配
// 注意：CustomPass只能使用通过AllocateNextStreamId预分配的stream
void BalancedStreamAllocation(minidag::DAGGraph& g, int64_t max_stream_id) {
    int64_t current_stream = 0;

    for (auto& node : g.GetAllNodes()) {
        if (node->GetType() == "Data" || node->GetType() == "NetOutput") {
            node->SetStreamId(0);  // Data/NetOutput固定stream 0
        } else {
            // 计算节点轮询分配到 0 ~ max_stream_id
            node->SetStreamId(current_stream);
            current_stream = (current_stream + 1) % (max_stream_id + 1);
        }
    }
}

}  // namespace

REGISTER_CUSTOM_PASS("MiniDAGStreamPass")
    .CustomAllocateStreamPassFn([](const ge::ConstGraphPtr& graph,
                                    ge::StreamPassContext& context) -> ge::Status {
        // MVP: 仅在特定图名下执行，避免影响其他测试用例
        // 后续可通过环境变量或配置控制
        ge::AscendString graph_name;
        graph->GetName(graph_name);
        std::string name(graph_name.GetString());

        // 仅处理包含 "minidag" 或 "MiniDAG" 的图名，或为空图名
        if (name.find("minidag") == std::string::npos &&
            name.find("MiniDAG") == std::string::npos &&
            !name.empty()) {
            // 跳过非 MiniDAG 相关的图，返回 NOT_CHANGED
            return ge::SUCCESS;
        }

        // Step 1: GE Graph -> MiniDAG
        auto dag = minidag::DAGAdapter::FromGEGraph(graph);
        if (dag == nullptr) {
            return ge::FAILED;
        }

        // Step 2: 分配足够的stream（MVP: 分配2个额外stream，总共3个）
        int64_t max_stream_id = context.GetCurrMaxStreamId();
        // 预分配2个额外stream，用于负载均衡
        for (int i = 0; i < 2; ++i) {
            (void)context.AllocateNextStreamId();
        }
        max_stream_id = context.GetCurrMaxStreamId();

        // Step 3: 执行流分配（传入已分配的最大stream id）
        BalancedStreamAllocation(*dag, max_stream_id);

        // Step 4: MiniDAG -> GE Graph
        auto ret = minidag::DAGAdapter::RefreshStreamIdsToGE(*dag, graph, context);
        return (ret == ge::GRAPH_SUCCESS) ? ge::SUCCESS : ge::FAILED;
    })
    .Stage(ge::CustomPassStage::kAfterAssignLogicStream);