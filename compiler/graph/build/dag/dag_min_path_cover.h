/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GE_GRAPH_BUILD_DAG_DAG_MIN_PATH_COVER_H_
#define GE_GRAPH_BUILD_DAG_DAG_MIN_PATH_COVER_H_

#include <cstdint>
#include "graph/build/dag/dag_stream_allocator.h"
#include "graph/build/dag/dag_stream_merger.h"

namespace minidag {

/**
 * @brief 基于 PR #2126 DevideOpToDifferentStreamPass::Run 的最小路径覆盖流分配
 *
 * 将原 PR 的 Pass Run 函数逻辑提取为独立回调函数，
 * 可通过 DagStreamAllocator::Apply() 调用。
 */

// 扩展配置：继承 StreamAllocConfig，增加合并策略配置
struct MinPathCoverConfig : public StreamAllocConfig {
  DagMergeOptions merge_options;
};

// ===== 三种内置回调函数 =====

/**
 * @brief BalancedMinPathCover - 窗口负载均衡策略
 *
 * 使用 Strategy3（贪心 + 窗口负载方差最小化），
 * 适用于通用场景，追求负载均衡。
 *
 * @param graph DAG 图
 * @param config 流分配配置
 */
void BalancedMinPathCover(DAGGraph& graph, StreamAllocConfig& config);

/**
 * @brief MainStreamPriorityMinPathCover - 主流优先策略
 *
 * 使用 Strategy4（主流优先 + 并行冲突最小化），
 * 适用于有明确主流需求的场景。
 *
 * @param graph DAG 图
 * @param config 流分配配置
 */
void MainStreamPriorityMinPathCover(DAGGraph& graph, StreamAllocConfig& config);

/**
 * @brief ConfigurableMinPathCover - 自定义配置策略
 *
 * 使用 MinPathCoverConfig 提供完整配置，
 * 包括合并策略、物理流上限、评分权重等。
 *
 * @param graph DAG 图
 * @param config 扩展配置（包含 merge_options）
 */
void ConfigurableMinPathCover(DAGGraph& graph, MinPathCoverConfig& config);

}  // namespace minidag

#endif  // GE_GRAPH_BUILD_DAG_DAG_MIN_PATH_COVER_H_