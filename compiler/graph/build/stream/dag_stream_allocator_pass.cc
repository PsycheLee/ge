/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdlib>

#include "graph/build/stream/dag_adapter.h"
#include "graph/build/dag/dag_stream_allocator.h"
#include "register/register_custom_pass.h"
#include "graph/ge_context.h"
#include "framework/common/debug/ge_log.h"

namespace {
// 路径覆盖策略：使用ByPathCover算法进行流分配
void PathCoverStreamAllocation(minidag::DAGGraph& g, minidag::StreamAllocConfig& cfg) {
    minidag::DagStreamAllocator::ByPathCover(g, cfg);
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

        // 2. 环境变量读取（MINIDAG_STREAM_LIMIT）
        const char* stream_limit_str = std::getenv("MINIDAG_STREAM_LIMIT");
        int64_t max_stream_id_param = -1;
        int64_t effective_max_stream_id = max_stream_id_param;

        if (stream_limit_str != nullptr) {
            // MINIDAG_STREAM_LIMIT=8 表示8个物理流，对应max_stream_id=7（0-based）
            effective_max_stream_id = atoi(stream_limit_str) - 1;
            GELOGI("Environment variable MINIDAG_STREAM_LIMIT=%d detected, override max_stream_id to %ld",
                   atoi(stream_limit_str), effective_max_stream_id);
        }

        // 3. 获取base_stream_id（对齐pr_2126）
        const int64_t base_stream_id = context.GetNextStreamId();

        // 4. 构建DAG（已改为GetDirectNode）
        auto dag = minidag::DAGAdapter::FromGEGraph(graph);
        if (dag == nullptr) {
            GELOGE(ge::FAILED, "MiniDAGStreamPass failed: FromGEGraph returned nullptr");
            return ge::FAILED;
        }

        // 5. 执行ByPathCover
        minidag::StreamAllocConfig config{effective_max_stream_id, 0, base_stream_id};  // 注意字段顺序：max, required, base
        minidag::DagStreamAllocator::Apply(*dag, PathCoverStreamAllocation, config);

        // 6. 分配物理流并更新context
        for (int64_t i = 0; i < config.required_streams; ++i) {
            (void)context.AllocateNextStreamId();
        }

        // 7. 写回GE图（保持不变）
        auto ret = minidag::DAGAdapter::RefreshStreamIdsToGE(*dag, graph, context);
        return (ret == ge::GRAPH_SUCCESS) ? ge::SUCCESS : ge::FAILED;
    })
    .Stage(ge::CustomPassStage::kAfterAssignLogicStream);