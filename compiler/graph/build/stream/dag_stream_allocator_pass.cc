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
#include "graph/ge_context.h"
#include "framework/common/debug/ge_log.h"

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
        // 开关控制：检查 option
        std::string multi_stream_mode;
        if (ge::GetContext().GetOption("ge.autoMultistreamParallelMode", multi_stream_mode) != ge::GRAPH_SUCCESS ||
            multi_stream_mode != "dag_multi_stream") {
            GELOGI("MiniDAGStreamPass skipped: ge.autoMultistreamParallelMode=%s (require dag_multi_stream)",
                   multi_stream_mode.empty() ? "not set" : multi_stream_mode.c_str());
            return ge::SUCCESS;  // 跳过，继续后续 pass
        }

        std::shared_ptr<minidag::DAGGraph> dag;
        auto ret = minidag::DAGAdapter::FromGEGraph(graph, dag);
        if (ret != ge::GRAPH_SUCCESS || dag == nullptr) {
            GELOGE(ge::FAILED, "MiniDAGStreamPass failed: FromGEGraph failed, ret=%d", ret);
            return ge::FAILED;
        }

        minidag::StreamAllocConfig config{-1, 0};
        minidag::DagStreamAllocator::Apply(*dag, BalancedStreamAllocation, config);

        for (int64_t i = 0; i < config.required_streams; ++i) {
            (void)context.AllocateNextStreamId();
        }

        ret = minidag::DAGAdapter::RefreshStreamIdsToGE(*dag, graph, context);
        return (ret == ge::GRAPH_SUCCESS) ? ge::SUCCESS : ge::FAILED;
    })
    .Stage(ge::CustomPassStage::kAfterAssignLogicStream);