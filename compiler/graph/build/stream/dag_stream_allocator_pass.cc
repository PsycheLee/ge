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

// 简单负载均衡策略：节点均匀分配到stream 1和stream 2
void BalancedStreamAllocation(minidag::DAGGraph& g) {
    int64_t stream1_count = 0;
    int64_t stream2_count = 0;

    for (auto& node : g.GetAllNodes()) {
        if (node->GetType() == "Data" || node->GetType() == "NetOutput") {
            node->SetStreamId(0);  // Data/NetOutput固定stream 0
        } else {
            if (stream1_count <= stream2_count) {
                node->SetStreamId(1);
                stream1_count++;
            } else {
                node->SetStreamId(2);
                stream2_count++;
            }
        }
    }
}

}  // namespace

REGISTER_CUSTOM_PASS("MiniDAGStreamPass")
    .CustomAllocateStreamPassFn([](const ge::ConstGraphPtr& graph,
                                    ge::StreamPassContext& context) -> ge::Status {
        // Step 1: GE Graph -> MiniDAG
        auto dag = minidag::DAGAdapter::FromGEGraph(graph);
        if (dag == nullptr) {
            return ge::FAILED;
        }

        // Step 2: 执行流分配（通过Apply注入策略）
        minidag::DagStreamAllocator::Apply(*dag, BalancedStreamAllocation);

        // Step 3: MiniDAG -> GE Graph
        // RefreshStreamIdsToGE返回graphStatus，需转换为Status
        auto ret = minidag::DAGAdapter::RefreshStreamIdsToGE(*dag, graph, context);
        return (ret == ge::GRAPH_SUCCESS) ? ge::SUCCESS : ge::FAILED;
    })
    .Stage(ge::CustomPassStage::kAfterAssignLogicStream);