# MiniDAG CustomPass 集成设计

**日期**: 2026-04-21
**版本**: v1.0
**状态**: 待审查

---

## 1. 概述

### 1.1 背景

MiniDAG核心层和Adapter层已完成实现，现在需要在GE框架中注册CustomPass，实现端到端闭环验证。

### 1.2 目标

- 实现一个独立的CustomPass文件，集成MiniDAG流分配能力
- 通过 `REGISTER_CUSTOM_PASS` 宏注册到GE框架
- 使用回调注入方式，预留算法扩展空间

### 1.3 验收标准

- Pass编译成功，链接到 libge_compiler.so
- Pass可被GE框架在 `kAfterAssignLogicStream` 阶段调用
- 流分配策略正确执行，stream ID成功刷新到GE节点

---

## 2. 文件结构

```
compiler/graph/build/stream/
├── dag_adapter.h/cc              # 已有：GE Graph双向转换
├── dag_stream_allocator_pass.cc  # 新增：CustomPass注册（无头文件）
```

**设计决策**：
- 不创建头文件：Pass通过宏在编译时注册，lambda回调直接在源文件定义
- 单文件职责：仅负责Pass注册和流分配策略实现

---

## 3. 源文件设计

### 3.1 dag_stream_allocator_pass.cc

```cpp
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
        return minidag::DAGAdapter::RefreshStreamIdsToGE(*dag, graph, context);
    })
    .Stage(ge::CustomPassStage::kAfterAssignLogicStream);
```

---

## 4. CMake配置

在 `compiler/CMakeLists.txt` 的 COMPILER_SRC_LIST 中添加：

```cmake
"graph/build/stream/dag_stream_allocator_pass.cc"
```

添加位置：在 `"graph/build/stream/dag_adapter.cc"` 行之后

---

## 5. 关键设计点

| 设计点 | 决策 | 理由 |
|-------|------|------|
| **文件结构** | 单源文件，无头文件 | Pass通过宏注册，无公共接口需求 |
| **流分配策略** | 命名空间内静态函数 + Apply回调注入 | 预留扩展空间，可替换策略 |
| **Pass名称** | `MiniDAGStreamPass` | 简洁命名，与MiniDAG模块对应 |
| **注册阶段** | `kAfterAssignLogicStream` | GE内置流分配完成后执行，可覆盖调整 |
| **流数量** | 固定2个（stream 1和stream 2） | MVP简化验证，后续可扩展 |

---

## 6. 执行流程

```
GE框架调用 MiniDAGStreamPass
         │
         ▼
┌─────────────────────────────────────┐
│ Step 1: DAGAdapter::FromGEGraph     │  ← GE Graph转换为MiniDAG
└─────────────────────────────────────┘
         │
         ▼
┌─────────────────────────────────────┐
│ Step 2: DagStreamAllocator::Apply   │  ← 注入BalancedStreamAllocation策略
│         BalancedStreamAllocation()  │  ← 负载均衡分配节点到stream 1/2
└─────────────────────────────────────┘
         │
         ▼
┌─────────────────────────────────────┐
│ Step 3: DAGAdapter::RefreshStreamIdsToGE │  ← 刷新stream ID到GE节点
└─────────────────────────────────────┘
         │
         ▼
    返回 ge::SUCCESS
```

---

## 7. 后续扩展

| 扩展方向 | 实现方式 |
|---------|---------|
| 更换流分配策略 | 替换 `BalancedStreamAllocation` 函数实现 |
| 可配置流数量 | 添加全局变量或通过 `GetOptionValue` 读取 |
| 成本感知分配 | 在策略函数中读取 `node->GetCost()` |

---

## 8. 验收清单

| 验收项 | 验证方式 |
|-------|---------|
| 文件创建正确 | 检查 `dag_stream_allocator_pass.cc` 存在 |
| CMake配置正确 | 检查 COMPILER_SRC_LIST 包含该文件 |
| 编译成功 | `ninja ge_compiler` 无错误 |
| Pass注册成功 | GE运行时日志显示Pass被调用 |
| 流分配生效 | 节点stream ID被正确设置 |