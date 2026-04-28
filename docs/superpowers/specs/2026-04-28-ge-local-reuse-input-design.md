# GE Local 算子 ReuseInput 标记前移设计

## 简介

### 目的

本文档描述 GE Local 算子 ReuseInput 标记时机前移的设计方案。将 Bitcast、Flatten、Squeeze/Unsqueeze 系列等形状变换算子的 ReuseInput 标记逻辑从 `OpsKernelBuilderManager::CalcOpRunningParam`（Build 阶段）前移到 `GeLocalGraphOptimizer::OptimizeOriginalGraphJudgeInsert`（图优化阶段），使编译期内存复用规划更早完成，与 PhonyConcat/PhonySplit 的处理方式统一。

### 范围

**包括**：
- GE Local 引擎中所有通过 `CalcNodeOffsetByReuseInput` 设置 ReuseInput 的算子
- 算子类型：Bitcast、Flatten、FlattenV2、ExpandDims、ReFormat、Squeeze、Unsqueeze、SqueezeV2、UnsqueezeV2、SqueezeV3、UnsqueezeV3
- 仅影响静态 Shape 场景（`GetGraphUnknownFlag() == false`）

**不包括**：
- PhonyConcat/PhonySplit（已有逻辑不变）
- 其他引擎的 ReuseInput 设置
- 动态 Shape 场景（保持跳过行为）

---

## 总体概述

### 软件概述

#### 项目介绍

GE Local 引擎是 GE 图引擎内置的"零计算"引擎，负责承载不需要在 NPU 上执行实际计算的算子节点，包括数据入口、常量、控制流和形状变换算子等。其中形状变换算子（Bitcast、Flatten、Squeeze 等）不改变底层数据，只改变形状描述，通过 ReuseInput 标记实现零拷贝内存复用。

#### 产品环境介绍

GE Local 引擎作为 GE 编译器的内置组件，在图编译流程中参与以下阶段：
- **GeLocalGraphOptimizer**：图优化阶段，设置算子属性（NOTASK、ReuseInput 等）
- **GeLocalOpsKernelBuilder**：Build 阶段，计算运行参数和生成任务

当前 ReuseInput 标记在 Build 阶段的 `CalcOpRunningParam` 中设置，时机较晚。

### 软件功能

1. **GeLocalGraphOptimizer::OptimizeOriginalGraphJudgeInsert**：在图优化阶段为 GE Local 形状变换算子设置 ReuseInput 属性
2. **移除 CalcNodeOffsetByReuseInput**：从 OpsKernelBuilder 中移除已前移的逻辑

### 设计约束

- 仅对静态 Shape 图设置 ReuseInput（`GetGraphUnknownFlag() == false`）
- 动态 Shape 图跳过设置，保持原有行为
- 不改变 PhonyConcat/PhonySplit 的现有处理逻辑
- 遵循 GE 图优化阶段的调用时序约束

### 假设和依赖关系

- 假设 `OptimizeOriginalGraphJudgeInsert` 阶段 output_desc 的 shape/format/dtype 已完成初始化
- 依赖 `TensorUtils::SetReuseInput` 和 `TensorUtils::SetReuseInputIndex` 接口
- 依赖图优化阶段的执行顺序：PrepareDynShape → OptimizeOriginalGraph → OptimizeOriginalGraphJudgeInsert

---

## 特性需求分析&设计

### 整体介绍

将 GE Local 形状变换算子的 ReuseInput 标记逻辑从 Build 阶段前移到图优化阶段，使内存复用规划更早完成，提升编译流程的清晰度。

### 功能需求

#### 功能需求1：在 Graph Optimizer 中设置 ReuseInput

1. **介绍**

   在 `GeLocalGraphOptimizer::OptimizeOriginalGraphJudgeInsert` 阶段遍历图节点，识别需要设置 ReuseInput 的算子类型，为静态 Shape 图的输出张量设置 ReuseInput 标记。

2. **输入**

   - 输入来源：`ComputeGraph` 中的所有节点
   - 算子类型集合：{Bitcast, Flatten, FlattenV2, ExpandDims, ReFormat, Squeeze, Unsqueeze, SqueezeV2, UnsqueezeV2, SqueezeV3, UnsqueezeV3}

3. **处理**

   - 遍历图中所有节点
   - 判断节点类型是否在目标算子集合中
   - 判断图的 `GetGraphUnknownFlag()` 是否为 false（静态 Shape）
   - 获取节点的 output_desc（索引 0）
   - 调用 `TensorUtils::SetReuseInput(*output_desc, true)`
   - 调用 `TensorUtils::SetReuseInputIndex(*output_desc, 0)`
   - 记录日志

4. **输出**

   - 修改节点的 output_desc，设置 ReuseInput 相关属性
   - 日志输出：记录设置了 ReuseInput 的算子名称和类型

#### 功能需求2：移除 CalcNodeOffsetByReuseInput

1. **介绍**

   从 `GeLocalOpsKernelBuilder` 中移除已前移到 Graph Optimizer 的 ReuseInput 设置逻辑。

2. **处理**

   - 从 `calc_op_param_call` 映射表中移除相关算子的注册条目
   - 删除 `CalcNodeOffsetByReuseInput` 函数实现
   - 删除对应的头文件声明

### 非功能需求

#### 可维护性

- ReuseInput 设置逻辑集中在 GeLocalGraphOptimizer 中，与 PhonyConcat/PhonySplit 处理统一
- 算子类型集合使用 `std::set<std::string>` 定义，便于后续扩展

#### 可测试性

- 可通过 UT 验证静态 Shape 场景下 ReuseInput 属性正确设置
- 可通过 UT 验证动态 Shape 场景下不设置 ReuseInput
- 可通过 UT 验证 PhonyConcat/PhonySplit 逻辑不受影响

#### 可移植性

- 不涉及平台相关逻辑

#### 可靠性

- 对 output_desc 为空的场景进行空指针检查
- 对 inputs 为空的场景进行保护

#### 平台化要求

- 不涉及平台差异化

#### 特性交叉分析

| 场景 | 适用性 | 分析说明 |
|------|--------|----------|
| 静态 Shape | 适用 | 核心场景，ReuseInput 标记在 OptimizeOriginalGraphJudgeInsert 阶段设置 |
| 动态 Shape | 适用 | 通过 `GetGraphUnknownFlag()` 判断跳过，保持原有行为 |
| 动态 Shape 静态子图（图拆分） | 适用 | 静态子图走 v1 路径，Graph Optimizer 阶段同样会执行，不影响 |
| 离线场景（atc 编译） | 适用 | 编译流程一致，不影响 OM 产物结构 |
| 在线场景（框架适配） | 适用 | 不影响与 Adapter 的交互 |

### 性能

#### 模型编译时长

- 新增逻辑在 OptimizeOriginalGraphJudgeInsert 阶段遍历所有节点，增加 O(N) 开销（N 为节点数）
- 实际开销极小：仅做类型匹配和属性设置，无复杂计算
- 从 CalcOpRunningParam 中移除对应逻辑，Build 阶段开销减少
- 整体编译时长影响可忽略

#### OM大小和加载占用内存

- 不涉及 OM 结构变更
- 不涉及新增内存占用

#### 执行性能

- 不涉及运行时代码变更
- ReuseInput 标记在编译期设置，运行期行为不变

### 接口设计

#### 新增/修改接口描述

无新增/修改外部接口。

#### 接口检查项

| 检查项 | 子检查项 | 是否涉及 |
|--------|----------|----------|
| 接口说明 | 接口是否需要评审 | 否 |
| 接口说明 | 是否需要补充资料说明 | 否 |
| 接口兼容 | 接口行为兼容性 | 否（内部重构） |

### 软件设计

#### 关键数据结构

```cpp
static const std::set<std::string> kReuseInputOps = {
    "Bitcast", "Flatten", "FlattenV2", "ExpandDims", "ReFormat",
    "Squeeze", "Unsqueeze", "SqueezeV2", "UnsqueezeV2",
    "SqueezeV3", "UnsqueezeV3"
};
```

#### 关键技术/算法

无复杂算法，仅类型匹配和属性设置。

#### 流程设计

```
OptimizeOriginalGraphJudgeInsert(graph)
  ├── 遍历 graph.GetAllNodes()
  │   ├── if node->GetType() in kReuseInputOps
  │   │   ├── if !graph.GetGraphUnknownFlag()
  │   │   │   ├── output_desc = node->GetOpDesc()->MutableOutputDesc(0)
  │   │   │   ├── if output_desc != nullptr
  │   │   │   │   ├── TensorUtils::SetReuseInput(*output_desc, true)
  │   │   │   │   ├── TensorUtils::SetReuseInputIndex(*output_desc, 0)
  │   │   │   │   └── GELOGI(...)
  │   │   │   └── end if
  │   │   └── end if
  │   ├── if node->GetType() == PHONYCONCAT
  │   │   └── [现有逻辑不变]
  │   └── if node->GetType() == PHONYSPLIT
  │       └── [现有逻辑不变]
  └── return SUCCESS
```

#### 对子模块的修改

**compiler/engines/local_engine/engine/ge_local_graph_optimizer.cc**
- 在 `OptimizeOriginalGraphJudgeInsert` 中新增 ReuseInput 设置逻辑
- 新增 `#include` 头文件：`tensor_util.h`

**compiler/engines/local_engine/ops_kernel_store/ge_local_ops_kernel_calc_op_param.cc**
- 删除 `CalcNodeOffsetByReuseInput` 函数实现（第 361-374 行）

**compiler/engines/local_engine/ops_kernel_store/ge_local_ops_kernel_calc_op_param.h**
- 删除 `CalcNodeOffsetByReuseInput` 函数声明

**compiler/engines/local_engine/ops_kernel_store/ge_local_ops_kernel_builder.cc**
- 从 `calc_op_param_call` 映射表中移除 11 个算子的注册条目

#### 错误处理

##### 系统错误

- output_desc 为空：跳过设置，记录警告日志
- op_desc 为空：跳过设置

##### 接口错误

- 无新增接口错误码

### 安全检查

#### 编码军规

- 无动态内存分配
- 无多线程操作
- 无资源生命周期管理

#### 编码检查项

| 检查项 | 检查项说明 | 是否涉及 |
|--------|------------|----------|
| 是否涉及资源生命周期管理 | 不涉及 | 否 |
| 是否创建新线程 | 不涉及 | 否 |

### 兼容性检查

- 不涉及 OM 格式变更
- 不涉及接口变更
- 老 OM 在新版本下可正常执行
- 行为等价：仅标记时机前移，标记内容和运行期行为不变

### DT设计

#### 测试边界

- 测试入口：GeLocalGraphOptimizer::OptimizeOriginalGraphJudgeInsert
- 测试出口：验证 output_desc 的 ReuseInput 和 ReuseInputIndex 属性
- 打桩模块：无

#### 测试设计

| 测试类别 | 关键测试项 | 测试方法 | 用例类型 |
|----------|------------|----------|----------|
| 功能 | 静态 Shape 场景 ReuseInput 设置 | 构造静态 Shape 图，验证属性 | UT |
| 功能 | 动态 Shape 场景跳过设置 | 构造动态 Shape 图，验证未设置 | UT |
| 功能 | PhonyConcat/Split 不受影响 | 验证现有逻辑正常 | UT |
| 功能 | 多算子类型覆盖 | 覆盖所有 11 种算子类型 | UT |
| 兼容性 | 编译产物一致性 | 对比修改前后 OM 产物 | ST |

### 验收标准

1. 所有 11 种算子类型在静态 Shape 场景下 ReuseInput 属性正确设置
2. 动态 Shape 场景下不设置 ReuseInput
3. PhonyConcat/PhonySplit 逻辑不受影响
4. 相关 UT 用例通过
5. 编译产物与修改前行为一致
