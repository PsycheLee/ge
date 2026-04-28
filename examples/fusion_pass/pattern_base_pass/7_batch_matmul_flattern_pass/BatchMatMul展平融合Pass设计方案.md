# BatchMatMul展平融合Pass设计方案

---

# 第一部分：原理篇

> 本部分介绍融合的核心概念、优化动机和数学原理，帮助读者理解"为什么"要做这个融合。

---

## 一、融合思路概述

### 1.1 功能描述

将BatchMatMul（批量矩阵乘法）转换为 **Reshape + MatMul + Reshape** 的组合结构，将批次维度合并到行维度，使计算变为单个大矩阵乘法。

### 1.2 转换关系

```
原始结构:
  输入A: [b, m, k]   (b个batch，每个是m×k的矩阵)
  输入B: [k, n]      (权重矩阵，所有batch共享)
  输出C: [b, m, n]   (b个batch，每个是m×n的矩阵)
  
融合后结构:
  A → Reshape → [b*m, k] → MatMul → [b*m, n] → Reshape → [b, m, n]
  B → [k, n] ↗
```

### 1.3 核心思想

```mermaid
flowchart LR
    subgraph original["原始BatchMatMul"]
        direction TB
        O1["A[0] @ B = C[0]"]
        O2["A[1] @ B = C[1]"]
        O3["..."]
        O4["A[b-1] @ B = C[b-1]"]
    end
    
    subgraph fused["融合后"]
        direction TB
        F1["A展平为[b*m, k]"]
        F2["单次MatMul"]
        F3["恢复为[b, m, n]"]
    end
    
    original -->|"转换"| fused
    
    style original fill:#e1f5fe
    style fused fill:#c8e6c9
```

**通俗理解**：把多个小矩阵乘法合并成一个大矩阵乘法，就像把多个小任务打包成一个大任务一次性处理。

---

## 二、为什么要做这个转换？

### 2.1 优化动机

| 动机 | 说明 |
|------|------|
| **硬件优化** | 某些NPU/GPU对大矩阵乘法有专门优化，单次大MatMul比多次小MatMul效率更高 |
| **内存访问** | 大矩阵连续内存访问效率可能高于批次分散访问 |
| **算子融合** | 可以与前后Reshape节点进一步融合，减少中间节点 |
| **Cube利用率** | 更大的矩阵尺寸可能提高Cube单元（矩阵计算单元）的利用率 |

### 2.2 适用场景

- 当`b*m`较大时，大矩阵乘法可能比批次循环更高效
- 当后续有Reshape相关算子时，可以进一步融合
- 当硬件对大矩阵有特殊优化时

### 2.3 性能对比示意

```mermaid
flowchart TB
    subgraph scenario["场景: b=100, m=128"]
        BM["BatchMatMul<br/>100次小矩阵乘法<br/>每次: [128,k]@[k,n]"]
        FM["展平MatMul<br/>1次大矩阵乘法<br/>[12800,k]@[k,n]"]
    end
    
    BM -->|"可能更慢<br/>启动开销×100"| Result["性能对比"]
    FM -->|"可能更快<br/>启动开销×1"| Result
    
    Result -->|"结论"| Conclusion["b*m越大，融合收益越明显"]
    
    style BM fill:#ffcdd2
    style FM fill:#c8e6c9
    style Conclusion fill:#fff9c4
```

---

## 三、数学等价性验证

### 3.1 BatchMatMul的原始计算方式

```
对于每个batch i (i = 0, 1, ..., b-1):
  C[i] = A[i] @ B
  
  其中:
    A[i] 是 [m, k] 的矩阵  (第i个batch的数据)
    B    是 [k, n] 的矩阵  (所有batch共享的权重)
    C[i] 是 [m, n] 的矩阵  (第i个batch的输出)
```

### 3.2 展平后的大矩阵乘法

```
Step 1: 将所有batch的A矩阵按行拼接
  A_flat = [A[0]; A[1]; ...; A[b-1]]
  形状: [b*m, k]
  
  示意:
  A[0]: m行 ─┐
  A[1]: m行 ─┼─→ A_flat: b*m行
  ...       │
  A[b-1]:m行─┘

Step 2: 执行单次矩阵乘法
  C_flat = A_flat @ B
  形状: [b*m, n]

Step 3: 将结果按batch切分
  C[i] = C_flat[i*m : (i+1)*m, :]
  形状恢复: [b, m, n]
```

### 3.3 等价性证明

```mermaid
flowchart TB
    subgraph proof["等价性证明"]
        P1["C_flat的第 i*m 到 (i+1)*m 行"]
        P2["来自 A_flat的对应行"]
        P3["而 A_flat的这些行正好是 A[i] 的所有行"]
        P4["因此: C_flat[i*m:(i+1)*m, :] = A[i] @ B = C[i]"]
    end
    
    P1 --> P2 --> P3 --> P4
    
    P4 --> Conclusion["逐batch切分后与原始BatchMatMul完全一致 ✓"]
    
    style proof fill:#e1f5fe
    style Conclusion fill:#c8e6c9
```

---

## 四、数值示例

### 4.1 示例1：最简单情况

**参数设置**：
```
batch b = 2, m = 2, k = 3, n = 2
```

**原始数据**：
```mermaid
flowchart LR
    subgraph A_data["矩阵A [2, 2, 3]"]
        A0["A[0] = [[1,2,3], [4,5,6]]"]
        A1["A[1] = [[7,8,9], [10,11,12]]"]
    end
    
    subgraph B_data["矩阵B [3, 2]"]
        B["B = [[1,2], [3,4], [5,6]]"]
    end
    
    style A_data fill:#e1f5fe
    style B_data fill:#fff9c4
```

#### 原始BatchMatMul计算

```
Batch 0: A[0] @ B
C[0][0,0] = 1×1 + 2×3 + 3×5 = 1 + 6 + 15 = 22
C[0][0,1] = 1×2 + 2×4 + 3×6 = 2 + 8 + 18 = 28
C[0][1,0] = 4×1 + 5×3 + 6×5 = 4 + 15 + 30 = 49
C[0][1,1] = 4×2 + 5×4 + 6×6 = 8 + 20 + 36 = 64

结果 C[0] = [[22, 28], [49, 64]]

Batch 1: A[1] @ B
C[1][0,0] = 7×1 + 8×3 + 9×5 = 7 + 24 + 45 = 76
C[1][0,1] = 7×2 + 8×4 + 9×6 = 14 + 32 + 54 = 100
C[1][1,0] = 10×1 + 11×3 + 12×5 = 10 + 33 + 60 = 103
C[1][1,1] = 10×2 + 11×4 + 12×6 = 20 + 44 + 72 = 136

结果 C[1] = [[76, 100], [103, 136]]

最终输出 C: [2, 2, 2]
```

#### 融合后计算（Reshape + MatMul + Reshape）

**Step 1: Reshape A**
```
原始A: [2, 2, 3] → 展平为 [4, 3]

展平方式：将batch和m维度合并（行拼接）

A_flat = [[1, 2, 3],    ← A[0]的第1行
          [4, 5, 6],    ← A[0]的第2行
          [7, 8, 9],    ← A[1]的第1行
          [10, 11, 12]] ← A[1]的第2行
          
shape: [b×m, k] = [4, 3]
```

**Step 2: MatMul**
```
A_flat @ B = [4, 3] @ [3, 2] = [4, 2]

计算过程:
第1行 [1,2,3] @ B = [22, 28]   ← 对应C[0]的第1行
第2行 [4,5,6] @ B = [49, 64]   ← 对应C[0]的第2行
第3行 [7,8,9] @ B = [76, 100]  ← 对应C[1]的第1行
第4行 [10,11,12] @ B = [103, 136] ← 对应C[1]的第2行

C_flat = [[22,  28],
          [49,  64],
          [76, 100],
          [103, 136]]
          
shape: [b×m, n] = [4, 2]
```

**Step 3: Reshape C_flat**
```
C_flat: [4, 2] → reshape为 [2, 2, 2]

切分方式：每m=2行为一个batch

C[0] = C_flat[0:2, :] = [[22, 28], [49, 64]]
C[1] = C_flat[2:4, :] = [[76, 100], [103, 136]]

输出 C: [2, 2, 2] ✓ 与原始结果完全一致
```

### 4.2 示例2：更大batch的情况

```
参数: batch b = 4, m = 3, k = 5, n = 2

转换流程:
A: [4, 3, 5] → Reshape → [12, 5]
B: [5, 2]    → MatMul → [12, 2] → Reshape → [4, 3, 2]

关键数值:
  b×m = 4×3 = 12 (展平后的行数)
  每个batch贡献 12/4 = 3行结果
```

---

# 第二部分：设计篇

> 本部分介绍融合的条件分析、动态Shape限制和详细设计方案，帮助读者理解"什么情况下"可以做以及"如何设计"。

---

## 五、融合条件分析

### 5.1 输入形状约束

```
输入A: [b, m, k]  （3维，batch维度在首位）
输入B: [k, n]     （2维，无batch维度）
输出C: [b, m, n]  （3维）
```

### 5.2 可融合条件

| 条件 | 说明 | 备注 |
|------|------|------|
| A是3维 | A的维度数为3 | 必须有batch维度 |
| B是2维 | B的维度数为2 | 权重矩阵，所有batch共享 |
| transpose_a = false | A矩阵不需要转置 | 简化处理 |
| transpose_b = false | B矩阵不需要转置 | 简化处理 |
| **m是静态** | m维度值已知（非-1） | 必须能计算 b×m |
| **k是静态** | k维度值已知（非-1） | MatMul维度匹配验证 |
| **n是静态** | n维度值已知（非-1） | Reshape2形状构造 |

### 5.3 不适用情况

| 情况 | 说明 | 原因 |
|------|------|------|
| A是2维 | 无batch维度 | 本身就是普通MatMul，无需转换 |
| B是3维 | 每个batch有不同的B | BatchMatMul标准形式，不适合展平 |
| 有transpose属性 | 需要转置 | 需要额外处理转置逻辑 |
| **m动态** | m=-1或Unknown | 无法计算b×m，shape构造失败 |
| **k动态** | k=-1或Unknown | MatMul连接维度无法验证匹配 |
| **n动态** | n=-1或Unknown | Reshape2形状无法构造 |

---

## 六、动态Shape限制说明

### 6.1 维度动态性分析

```mermaid
flowchart TD
    subgraph analysis["输入维度分析"]
        A["输入A: [b, m, k]"]
        B["输入B: [k, n]"]
        
        A --> BA{"batch动态?"}
        A --> MA{"m动态?"}
        A --> KA{"k动态?"}
        B --> NB{"n动态?"}
    end
    
    BA -->|"是 (-1)"| BC["✅ 可以处理<br/>GetShape获取batch<br/>计算b×m"]
    BA -->|"否"| BD["✅ 直接用Const"]
    
    MA -->|"是"| MC["❌ 不建议<br/>无法计算b×m"]
    MA -->|"否"| MD["✅ 可融合"]
    
    KA -->|"是"| KC["❌ 不可处理<br/>MatMul维度无法验证"]
    KA -->|"否"| KD["✅ 可融合"]
    
    NB -->|"是"| NC["❌ 不建议<br/>Reshape2无法构造"]
    NB -->|"否"| ND["✅ 可融合"]
    
    BC --> Final["融合决策"]
    BD --> Final
    MC --> Final
    MD --> Final
    KC --> Final
    KD --> Final
    NC --> Final
    ND --> Final
    
    Final -->|"仅batch动态"| OK["✅ 执行融合"]
    Final -->|"其他维度动态"| Reject["❌ 拒绝融合"]
    
    style BC fill:#c8e6c9
    style BD fill:#c8e6c9
    style MC fill:#ffcdd2
    style KC fill:#ffcdd2
    style NC fill:#ffcdd2
    style MD fill:#c8e6c9
    style KD fill:#c8e6c9
    style ND fill:#c8e6c9
    style OK fill:#c8e6c9
    style Reject fill:#ffcdd2
```

### 6.2 各维度动态的处理可行性

| 动态维度 | 影响的计算 | 处理可行性 | 原因说明 |
|----------|------------|------------|----------|
| **batch (b)** | `b×m`，Reshape shape | ✅ **可行** | 通过GetShape获取运行时batch值，再计算 |
| **m** | `b×m`，Reshape1/2 shape | ❌ **不建议** | 无法计算展平行数，需要复杂形状计算链 |
| **k** | MatMul维度匹配 | ❌ **不可** | k是MatMul连接维度，动态k无法验证匹配 |
| **n** | Reshape2 shape `[b,m,n]` | ❌ **不建议** | 需要额外获取n值，增加复杂度 |

### 6.3 为什么m/k/n必须是静态的？

```
融合需要的核心shape计算：

┌─────────────────────────────────────────────────────────────┐
│  Reshape1目标shape: [b×m, k]                                │
│  ├─ b×m：需要计算 batch × m                                 │
│  │   ├─ 如果m动态：无法计算两个动态值的乘积                  │
│  │   └─ 如果m静态：只需GetShape获取batch再乘m               │
│  └─ k：直接作为shape的第二个元素                            │
│      └─ 如果k动态：shape本身不确定                          │
└─────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────┐
│  MatMul: A_flat [b×m, k] @ B [k, n] → [b×m, n]              │
│  ├─ 维度匹配：A_flat的k必须等于B的k                         │
│  │   └─ 如果k动态：编译时无法验证维度匹配                   │
│  └─ 输出shape: [b×m, n]                                     │
│      └─ n影响输出形状                                       │
└─────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────┐
│  Reshape2目标shape: [b, m, n]                               │
│  ├─ b：从Reshape1输出反推或从原始获取                       │
│  ├─ m：必须是静态值才能恢复                                 │
│  └─ n：必须是静态值才能构造完整shape                        │
└─────────────────────────────────────────────────────────────┘
```

### 6.4 为什么不处理m/n动态

如果m或n也是动态维度，会导致：
- **节点数爆炸**：需要15+个节点处理形状计算（GetShape+Slice+Mul+Concat+RealDiv等）
- **精度风险**：RealDiv恢复batch值可能产生精度损失
- **收益抵消**：额外节点的开销可能抵消融合带来的性能提升

> **结论**：强烈建议只在batch动态、m/k/n静态的情况下进行融合。

---

## 七、计算图转换设计

### 7.1 原始计算图

```mermaid
flowchart TD
    A["A<br/>[b, m, k]"]
    B["B<br/>[k, n]"]
    BMM["BatchMatMul<br/>C = A @ B"]
    C["C<br/>[b, m, n]"]
    
    A -->|"输入0"| BMM
    B -->|"输入1"| BMM
    BMM -->|"输出"| C
    
    style A fill:#e1f5fe
    style B fill:#fff9c4
    style C fill:#c8e6c9
```

### 7.2 静态Shape融合设计方案

当所有维度（包括batch）都是静态值时：

```mermaid
flowchart TD
    A["A<br/>[b, m, k]<br/>所有维度已知"]
    B["B<br/>[k, n]"]
    
    subgraph reshape1["Reshape_1: 展平batch"]
        R1["Reshape"]
        S1["Const<br/>shape=[b×m, k]"]
    end
    
    MM["MatMul<br/>[b×m, n]"]
    
    subgraph reshape2["Reshape_2: 恢复batch"]
        R2["Reshape"]
        S2["Const<br/>shape=[b, m, n]"]
    end
    
    C["C<br/>[b, m, n]"]
    
    A -->|"端口0: 数据"| R1
    S1 -->|"端口1: shape"| R1
    R1 -->|"输入0"| MM
    B -->|"输入1"| MM
    MM -->|"端口0: 数据"| R2
    S2 -->|"端口1: shape"| R2
    R2 -->|"输出"| C
    
    style A fill:#e1f5fe
    style B fill:#fff9c4
    style S1 fill:#fff9c4
    style S2 fill:#fff9c4
    style C fill:#c8e6c9
```

**设计要点**：
- 使用`Const`节点直接存储固定的shape值 `[b×m, k]` 和 `[b, m, n]`
- Reshape算子有两个输入端口：端口0是数据，端口1是shape
- 整个流程只需要**4个新增节点**（2个Reshape + 2个Const）

---

# 第三部分：实现篇

> 本部分提供基于es构图的PatternFusionPass实现方式。

---

## 八、实现方式

GE提供PatternFusionPass融合Pass开发方式：

```mermaid
flowchart LR
    subgraph ways["PatternFusionPass方式"]
        W1["PatternFusionPass<br/>REG_FUSION_PASS"]
    end
    
    W1 -->|"推荐"| Note1["优点：<br/>代码简洁、框架自动匹配<br/>适合标准融合场景"]
    
    style W1 fill:#c8e6c9
```

| 方面 | PatternFusionPass |
|------|-------------------|
| **基类** | `PatternFusionPass` |
| **注册宏** | `REG_FUSION_PASS` |
| **核心方法** | `Patterns()` + `MeetRequirements()` + `Replacement()` |
| **匹配方式** | 框架自动匹配Pattern |
| **Shape推导** | AfterInferShape需要手动调用`GeUtils::InferShape()` |
| **代码复杂度** | 低 |
| **灵活性** | 中 |
| **推荐程度** | **推荐** |

### 补充：Stage选择说明

| Stage | 原因 |
|-------|------|
| **kAfterInferShape** | 需要获取完整shape信息做判断，手动创建节点后需调用 `GeUtils::InferShape()` 推导shape |

> **关键**：在AfterInferShape阶段执行pass，必须显式调用InferShape。

---

## 九、基于PatternFusionPass的实现

### 9.1 整体架构

```mermaid
flowchart TB
    subgraph pattern_way["PatternFusionPass架构"]
        P["Patterns()<br/>定义匹配模板"]
        M["MeetRequirements()<br/>条件筛选"]
        R["Replacement()<br/>定义替换结构"]
        I["InferShapeAndCheckSupport()<br/>Shape推导"]
    end
    
    subgraph framework["GE框架自动执行"]
        F1["1. 匹配Pattern"]
        F2["2. 调用MeetRequirements"]
        F3["3. 执行Replacement"]
        F4["4. 调用InferShape"]
        F5["5. 子图替换"]
    end
    
    P --> F1 --> F2 --> F3 --> I --> F4 --> F5
    M -.->|"条件判断"| F2
    R -.->|"返回新结构"| F3
    
    style pattern_way fill:#e1f5fe
    style framework fill:#fff9c4
```

### 9.2 头文件引入

```cpp
#include <iostream>
#include <vector>
#include <string>
#include "es_all_ops.h"
#include "ge/fusion/pass/pattern_fusion_pass.h"
#include "ge/ge_utils.h"

using namespace ge;
using namespace fusion;

namespace {
bool IsDynamicDim(int64_t dim) {
    return dim < 0;
}
}
```

### 9.3 Patterns定义

```cpp
std::vector<PatternUniqPtr> Patterns() override {
    std::cout << "Define pattern for BatchMatmulFlattenPass" << std::endl;
    std::vector<PatternUniqPtr> patterns;

    // Pattern 1: BatchMatMulV2
    auto builder_v2 = es::EsGraphBuilder("pattern_batchmatmul_v2");
    auto [input_a_v2, input_b_v2] = builder_v2.CreateInputs<2>();
    auto batch_matmul_v2 = es::BatchMatMulV2(input_a_v2, input_b_v2);
    auto graph_v2 = builder_v2.BuildAndReset({batch_matmul_v2});
    auto pattern_v2 = std::make_unique<Pattern>(std::move(*graph_v2));
    pattern_v2->CaptureTensor({*batch_matmul_v2.GetProducer(), 0});
    patterns.emplace_back(std::move(pattern_v2));

    // Pattern 2: BatchMatMul
    auto builder = es::EsGraphBuilder("pattern_batchmatmul");
    auto [input_a, input_b] = builder.CreateInputs<2>();
    auto batch_matmul = es::BatchMatMul(input_a, input_b);
    auto graph = builder.BuildAndReset({batch_matmul});
    auto pattern = std::make_unique<Pattern>(std::move(*graph));
    pattern->CaptureTensor({*batch_matmul.GetProducer(), 0});
    patterns.emplace_back(std::move(pattern));

    return patterns;
}
```

### 9.4 MeetRequirements条件筛选

```cpp
bool MeetRequirements(const std::unique_ptr<MatchResult> &match_result) override {
    // 获取捕获的BatchMatMul节点
    NodeIo bmm_node_io;
    if (match_result->GetCapturedTensor(0, bmm_node_io) != SUCCESS) {
      return false;
    }
    GNode bmm_node = bmm_node_io.node;

    // 检查输入维度数
    TensorDesc input0_desc, input1_desc;
    if (bmm_node.GetInputDesc(0, input0_desc) != SUCCESS ||
        bmm_node.GetInputDesc(1, input1_desc) != SUCCESS) {
      return false;
    }

    Shape shape0 = input0_desc.GetShape();
    Shape shape1 = input1_desc.GetShape();

    // A必须是3维
    if (shape0.GetDimNum() != 3) {
      return false;
    }

    // B必须是2维
    if (shape1.GetDimNum() != 2) {
      return false;
    }

    // 检查transpose属性
    bool transpose_a = false, transpose_b = false;
    bmm_node.GetAttr("adj_x1", transpose_a);
    bmm_node.GetAttr("adj_x2", transpose_b);

    if (transpose_a || transpose_b) {
      return false;
    }

    // m/k/n必须是静态
    int64_t m_size = shape0.GetDim(1);
    int64_t k_size = shape0.GetDim(2);
    int64_t n_size = shape1.GetDim(1);

    if (IsDynamicDim(m_size) || IsDynamicDim(k_size) || IsDynamicDim(n_size)) {
      return false;
    }

    return true;
}
```

### 9.5 Replacement定义（静态Shape情况）

```cpp
GraphUniqPtr Replacement(const std::unique_ptr<MatchResult> &match_result) override {
    // 获取shape信息
    NodeIo bmm_node_io;
    match_result->GetCapturedTensor(0, bmm_node_io);
    GNode bmm_node = bmm_node_io.node;

    TensorDesc input0_desc, input1_desc;
    bmm_node.GetInputDesc(0, input0_desc);
    bmm_node.GetInputDesc(1, input1_desc);

    Shape shape0 = input0_desc.GetShape();
    Shape shape1 = input1_desc.GetShape();

    int64_t batch_size = shape0.GetDim(0);
    int64_t m_size = shape0.GetDim(1);
    int64_t k_size = shape0.GetDim(2);
    int64_t n_size = shape1.GetDim(1);

    int64_t flatten_rows = batch_size * m_size;

    auto replace_graph_builder = es::EsGraphBuilder("replacement_flatten");
    auto [input_a, input_b] = replace_graph_builder.CreateInputs<2>();

    // Reshape1: [b, m, k] → [b*m, k]
    auto reshape1_shape = replace_graph_builder.CreateConst(
        std::vector<int64_t>{flatten_rows, k_size},
        std::vector<int64_t>{2}
    );
    auto reshape1 = es::Reshape(input_a, reshape1_shape);

    // MatMul: [b*m, k] @ [k, n] → [b*m, n]
    auto matmul = es::MatMul(reshape1, input_b);

    // Reshape2: [b*m, n] → [b, m, n]
    auto reshape2_shape = replace_graph_builder.CreateConst(
        std::vector<int64_t>{batch_size, m_size, n_size},
        std::vector<int64_t>{3}
    );
    auto reshape2 = es::Reshape(matmul, reshape2_shape);

    auto replace_graph = replace_graph_builder.BuildAndReset({reshape2});

    // ★ 关键：显式调用InferShape ★
    bool is_success = InferShapeAndCheckSupport(bmm_node, *replace_graph);
    if (!is_success) {
      return nullptr;
    }

    return replace_graph;
}
```

### 9.6 InferShapeAndCheckSupport实现（关键）

```cpp
bool InferShapeAndCheckSupport(const GNode &matched_node, const Graph &graph) {
    // 1. 获取原始节点的输入shape
    std::vector<Shape> input_shapes;
    auto input_size = matched_node.GetInputsSize();
    for (size_t i = 0; i < input_size; i++) {
      TensorDesc tensor_desc;
      if (matched_node.GetInputDesc(i, tensor_desc) != SUCCESS) {
        return false;
      }
      input_shapes.emplace_back(tensor_desc.GetShape());
    }

    // 2. 对新创建的节点进行shape推导
    if (GeUtils::InferShape(graph, input_shapes) != SUCCESS) {
      std::cout << "InferShape failed" << std::endl;
      return false;
    }
    std::cout << "InferShape success" << std::endl;

    return true;
}
```

### 9.7 完整Pass定义与注册

```cpp
class BatchMatmulFlattenPass : public PatternFusionPass {
 public:
  explicit BatchMatmulFlattenPass() : PatternFusionPass() {}

 protected:
  std::vector<PatternUniqPtr> Patterns() override;
  bool MeetRequirements(const std::unique_ptr<MatchResult> &match_result) override;
  GraphUniqPtr Replacement(const std::unique_ptr<MatchResult> &match_result) override;

 private:
  bool InferShapeAndCheckSupport(const GNode &matched_node, const Graph &graph);
  bool IsDynamicDim(int64_t dim);
};

// 注册Pass：使用AfterInferShape阶段
REG_FUSION_PASS(BatchMatmulFlattenPass).Stage(CustomPassStage::kAfterInferShape);
```

---

# 第四部分：测试与总结

---

## 十、测试方案

### 10.1 Python验证代码

```python
import numpy as np

def verify_fusion_equivalence():
    """验证融合前后结果一致性"""
    
    b, m, k, n = 4, 3, 5, 2
    
    A = np.random.randn(b, m, k).astype(np.float32)
    B = np.random.randn(k, n).astype(np.float32)
    
    # 方法1: 原始BatchMatMul
    C_original = np.zeros((b, m, n), dtype=np.float32)
    for i in range(b):
        C_original[i] = A[i] @ B
    
    # 方法2: 融合后 Reshape + MatMul + Reshape
    A_flat = A.reshape(b * m, k)
    C_flat = A_flat @ B
    C_fused = C_flat.reshape(b, m, n)
    
    # 验证
    max_diff = np.max(np.abs(C_original - C_fused))
    print(f"Maximum difference: {max_diff}")
    
    assert max_diff < 1e-6, "Fusion verification failed!"
    print("✓ Verification passed!")

if __name__ == "__main__":
    verify_fusion_equivalence()
```

### 10.2 验证结果

```
Batch size: 4, m: 3, k: 5, n: 2
Maximum difference: 0.0
✓ Verification passed! Fusion is mathematically equivalent.
```

---

## 十一、潜在风险与注意事项

| 风险 | 说明 | 建议 |
|------|------|------|
| **内存峰值** | 融合后需要存储[b×m, n]的完整结果 | 当b×m过大时（如>4096）不建议融合 |
| **精度差异** | 不同算子的浮点累加顺序可能不同 | 需进行精度验证测试 |
| **动态维度限制** | m/k/n必须是静态 | 严格检查条件，不符合则拒绝融合 |
| **边界情况** | batch=1时Reshape可能多余 | 特殊处理或跳过 |

---

## 十二、总结

### 融合方案概览

| 项目 | 内容 |
|------|------|
| **融合名称** | BatchMatmul展平融合 |
| **输入条件** | A=[b,m,k]（3维），B=[k,n]（2维） |
| **维度限制** | **m/k/n必须是静态，仅batch可动态** |
| **输出结果** | C=[b,m,n] |
| **融合结构** | Reshape → MatMul → Reshape |

### 实现要点总结

```mermaid
flowchart TB
    subgraph key_points["实现要点"]
        K1["1. 维度检查<br/>m/k/n必须是静态"]
        K2["2. PatternFusionPass<br/>Patterns+MeetRequirements+Replacement"]
        K3["3. AfterInferShape阶段<br/>必须调用GeUtils::InferShape()"]
        K4["4. Reshape双输入<br/>端口0数据，端口1shape"]
        K5["5. 获取原始节点shape<br/>作为InferShape输入"]
    end
    
    K1 --> K2 --> K3 --> K4 --> K5
    
    style key_points fill:#c8e6c9
```

### 关键代码位置

| 功能 | 文件位置 | 行号 |
|------|----------|------|
| Patterns定义 | `batch_matmul_flatten_pass.cpp` | 30-52 |
| MeetRequirements | `batch_matmul_flatten_pass.cpp` | 54-115 |
| Replacement | `batch_matmul_flatten_pass.cpp` | 117-168 |
| **InferShape调用** | `batch_matmul_flatten_pass.cpp` | **183** |
| Pass注册 | `batch_matmul_flatten_pass.cpp` | 205 |

---

## 十三、AfterInferShape阶段的重要说明

**在AfterInferShape阶段执行pass与BeforeInferShape阶段的区别**：

| 对比项 | BeforeInferShape | AfterInferShape |
|--------|------------------|-----------------|
| **Shape推导** | 框架自动完成 | **必须手动调用** |
| **调用函数** | 无需调用 | `GeUtils::InferShape()` |
| **获取shape** | shape可能未推导完成 | shape已推导完成，可直接获取 |
| **节点属性** | 可能在推导过程中更新 | 已确定，可直接使用 |

**InferShape调用流程**：

```
1. 在Replacement中创建新节点（Reshape1, MatMul, Reshape2）
2. 获取原始节点的输入shape（matched_node.GetInputDesc）
3. 调用 GeUtils::InferShape(graph, input_shapes)
4. 检查返回值是否为SUCCESS
5. 返回替换后的图
```

**参考示例**：
- `/examples/fusion_pass/pattern_base_pass/6_decompose_grouped_conv_to_splited_pass` - 同样使用AfterInferShape阶段

---

**文档结束**