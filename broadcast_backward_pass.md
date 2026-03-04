# Broadcast 节点后移 Pass 介绍

## 概述

`broadcast_backward_pass.cpp` 实现了 Broadcast 节点后移优化，通过将 Broadcast 节点向后移动，减少算子计算成本，提升性能。

## 主要能力

### 1. 后移条件判断

Broadcast 节点后移需满足以下条件：

- **非 Store 节点**：下一节点不能是 Store 节点
- **非 View 类算子**：下一节点不能是以下类型
  - Transpose、Broadcast、Slice、Split、Concat、Gather
  - Sum、Mean、Max、Min、Prod、Any、All
- **单输出单引用**：下一节点必须是单输出且单引用
- **数据类型支持**：Broadcast 必须支持该数据类型
- **多输入场景**：需满足特定条件（详见下文）

### 2. 后移场景

#### 2.1 完全后移

当后续所有计算节点都满足后移条件时，将整个 Broadcast 链和计算节点链一起后移。

**原始结构**：
```
Load -> Broadcast -> Broadcast -> Compute1 -> Compute2 -> Store
```

**后移后结构**：
```
Load -> Compute1 -> Compute2 -> Broadcast -> Broadcast -> Store
```

#### 2.2 部分后移（多输入场景）

当遇到多输入节点时，检查各输入分支的 Broadcast 链是否存在公共子集：

- 如果各分支 Broadcast 链**完全一致**：删除其他分支的 Broadcast 节点
- 如果各分支 Broadcast 链**存在公共轴**：只后移公共轴对应的 Broadcast 节点

**公共轴判断**：通过比较各 Broadcast 节点的 `repeats`、`strides` 和 `axis` 属性，找出可后移的轴集合。

### 3. 核心处理步骤

#### 3.1 节点调序（ReorderBroadcasts）

断开原有边，重新连接：

1. 断开：前驱节点 → Broadcast 链首节点
2. 断开：Broadcast 链尾节点 → 计算链首节点
3. 断开：计算链尾节点 → 后继节点
4. 连接：前驱节点 → 计算链首节点
5. 连接：计算链尾节点 → Broadcast 链首节点
6. 连接：Broadcast 链尾节点 → 后继节点

#### 3.2 拓扑 ID 更新（UpdateTopoId）

保持节点间的相对拓扑顺序，按顺序重新分配拓扑 ID。

#### 3.3 属性更新

**计算节点属性更新**（UpdateComputeNodesAscTensorAttr）：
- `axis`：使用 Broadcast 前驱节点的 axis
- `repeats`：使用 Broadcast 前驱节点的 repeats
- `strides`：根据 repeats 重新计算（Slice 场景特殊处理）

**Broadcast 节点属性更新**（UpdateBroadcastNodesDataType）：
- `data_type`：使用计算链尾节点的数据类型（处理 Cast 场景）

#### 3.4 部分后移特殊处理（JudgePartBackward）

1. 找到各分支可后移的公共 Broadcast 轴集合
2. 删除各分支上对应的 Broadcast 节点
3. 在计算链尾节点后插入新的 Broadcast 节点
4. 更新相关节点的 outputTensor 属性（对应轴的 strides、repeats）
5. 递归处理后续可能的多输入节点

### 4. 限制条件

- **Cube 类型图**：不进行后移（第711-714行）
- **Scalar/UbScalar 输出**：暂不处理（第517-521行）
- **多引用 Broadcast**：当前不处理（第735行注释）

## 优化效果

通过后移 Broadcast 节点，可以：
- 减少广播操作的中间数据量
- 提前进行计算，可能减少后续广播的维度
- 提升整体计算效率
