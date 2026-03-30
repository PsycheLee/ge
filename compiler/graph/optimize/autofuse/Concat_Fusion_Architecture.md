# Concat算子融合架构详解

## 目录
1. [架构概览](#架构概览)
2. [前端图融合阶段](#前端图融合阶段)
3. [后端代码生成阶段](#后端代码生成阶段)
4. [融合流程总结](#融合流程总结)
5. [关键设计思想](#关键设计思想)

---

## 架构概览

Concat算子的融合分为两个主要阶段：

1. **前端图融合阶段**（`./autofuse`目录）：处理原始GE图的优化和融合判断
2. **后端代码生成阶段**（其他目录）：处理融合后的AscGraph和Kernel代码生成

```
原始GE图
    ↓
[前端图融合阶段]
    ↓
优化后的GE图
    ↓
[后端代码生成阶段]
    ↓
最终Kernel代码
```

---

## 前端图融合阶段

### 1. 图优化Pass（`pattern_fusion/`）

#### 1.1 FlattenConcatPass

**文件位置：**
- `compiler/graph/optimize/`autofuse/autofuse/pattern_fusion/flatten_concat_pass.cpp`
- `compiler/graph/optimize/`autofuse/autofuse/pattern_fusion/flatten_concat_pass.h`

**功能：**
- 将多维concat展平为单维concat
- 简化concat结构，提高融合效率

**核心逻辑：**
```cpp
class FlattenConcatPass {
 public:
  graphStatus Run(const ComputeGraphPtr &graph) const;
  static graphStatus CanFlatten(const NodePtr &node, size_t concat_dim, size_t num_inputs);
  static graphStatus ResolveConcatDim(const NodePtr &concat_node, size_t &concat_dim);
};
```

**处理场景：**
- 识别连续的concat模式
- 将嵌套的concat节点展平
- 处理concat_dim参数

#### 1.2 ConcatSliceSimplificationPass

**文件位置：**
- `compiler/graph/optimize/`autofuse/autofuse/pattern_fusion/concat_slice_simplification_pass.cpp`
- `compiler/graph/optimize/`autofuse/autofuse/pattern_fusion/concat_slice_simplification_pass.h`

**功能：**
- 简化concat+slice模式
- 消除冗余的concat-slice操作

**核心逻辑：**
```cpp
class ConcatSliceSimplificationPass {
 public:
  graphStatus Run(const ComputeGraphPtr &graph, const GraphPasses &graph_passes, bool &changed);
 private:
  graphStatus HandleSlice(const NodePtr &node);
  static bool FindInput(const NodePtr &concat_node, size_t concat_dim, 
                       const std::vector<int64_t> &sizes,
                       std::vector<int64_t> &offsets, size_t &input_index);
  static NodePtr AddNewSliceNode(const ComputeGraphPtr &graph, const std::string &name,
                                const std::vector<int64_t> &offsets, 
                                const std::vector<int64_t> &sizes);
};
```

**处理场景：**
- 识别 `Slice(Concat(...))` 模式
- 直接从concat的输入中提取对应slice范围
- 避免不必要的concat操作

### 2. 融合策略判断（`can_fuse/strategy/`）

#### 2.1 ConcatFusionStrategy

**文件位置：**
- `compiler/graph/optimize/`autofuse/autofuse/can_fuse/strategy/concat_fusion_strategy.cpp`
- `compiler/graph/optimize/`autofuse/autofuse/can_fuse/strategy/concat_fusion_strategy.h`

**功能：**
- 定义concat的融合规则和限制
- 判断节点间是否可以融合

**核心接口：**
```cpp
class ConcatFusionStrategy : public FusionStrategy {
 public:
  // 检查两个节点是否可以融合
  bool CanFuse(const NodePtr &node1, const NodePtr &node2) override;

  // 检查两个节点是否可以循环合并
  bool CanMergeLoop(const NodePtr &node1, const NodePtr &node2) override;

  // 获取融合对的优先级
  FusionPriority GetFusionPairPriority(const NodePtr &node1, const NodePtr &node2) override;

  // 获取融合节点里原始节点最大个数限制
  uint64_t GetMaxFusionNodesSize(const NodePtr &node1, const NodePtr &node2) override;

  // 获取融合节点输入最大个数限制
  uint32_t GetMaxFusionNodeInputSize(const NodePtr &node1, const NodePtr &node2) override;

  // 检查node1和node2的循环轴是否相同
  bool CheckSameSchedAxis(const NodePtr &node1, const NodePtr &node2, 
                         const AxisPairSet &node1_map,
                         const AxisPairSet &node2_map, 
                         const NodeFuseInfo &node_fuse_info) override;
};
```

#### 2.2 融合规则详解

**禁止融合的情况：**

1. **Concat与Concat不能融合**
   - 不区分垂直融合还是水平融合
   ```cpp
   if (attr1->HasFuseType(loop::FuseType::kConcat) && 
       attr2->HasFuseType(loop::FuseType::kConcat)) {
     return false;
   }
   ```

2. **Concat与Reduce不能融合**
   - 不区分垂直融合还是水平融合
   ```cpp
   if ((attr1->HasFuseType(loop::FuseType::kConcat) && 
        attr2->HasFuseType(loop::FuseType::kReduction)) ||
       (attr1->HasFuseType(loop::FuseType::kReduction) && 
        attr2->HasFuseType(loop::FuseType::kConcat))) {
     return false;
   }
   ```

3. **Concat不支持循环合并**
   ```cpp
   if (attr_1->HasFuseType(loop::FuseType::kConcat) || 
       attr_2->HasFuseType(loop::FuseType::kConcat)) {
     return false;
   }
   ```

**支持融合的情况：**

1. **垂直融合（Concat -> Pointwise）**
   - 只支持后融合：Concat节点作为输入，融合到下游的Pointwise节点
   - 需要检查后端支持（`concat_alg != kConcatAlgTranspose`）
   - 后融合只支持来源于Concat输出

2. **水平融合（Split -> Concat）**
   - 支持Split与Concat的前融合
   - 需要检查Split是否链接到后融合节点

**融合限制：**

1. **调度轴检查**
   - 两个节点的调度轴个数必须相同
   ```cpp
   if (attr1->HasFuseType(loop::FuseType::kConcat) && 
       graph_attr1->axis.size() < graph_attr2->axis.size()) {
     return false;
   }
   ```

2. **融合优先级**
   - Concat融合具有HIGH优先级
   ```cpp
   if (attr->GetFuseType() == loop::FuseType::kConcat) {
     fusion_priority = FusionPriority::HIGH;
   }
   ```

3. **融合数量限制**
   - Concat与输入融合时不限制个数
   ```cpp
   if (attr->HasFuseType(loop::FuseType::kConcat)) {
     max_fusion_size = std::numeric_limits<uint64_t>::max();
     max_input_nums_after_fuse = std::numeric_limits<uint32_t>::max();
   }
   ```

---

## 后端代码生成阶段

### 1. Lowering阶段（`lowering/op_helper/`）

#### 1.1 LowerConcatHelper

**文件位置：**
- `compiler/graph/optimize/`autofuse/autofuse/lowering/op_helper/lower_concat_helper.cpp`
- `compiler/graph/optimize/`autofuse/autofuse/lowering/op_helper/lower_concat_helper.h`

**功能：**
- 处理融合后的concat节点的lifting优化
- 识别性能较差的concat场景并进行优化

**核心数据结构：**
```cpp
class LowerConcatHelper {
 public:
  explicit LowerConcatHelper(NodePtr fused_asc_backend_node);
  static graphStatus LiftingPoorPerfFusedAscBackendOps(const ComputeGraphPtr &graph);
  
 private:
  enum class ConcatCase : int32_t {
    kFirstDim = 0,     // 首维concat
    kAllAligned = 1,    // 所有输入对齐
    kOther = 2,         // 其他情况
    kNoLifting = 3,     // 不需要lifting
  };
  
  ComputeGraphPtr graph_;
  NodePtr fused_asc_backend_node_;
  NodePtr concat_asc_backend_node_;
  AscNodePtr concat_node_;
  std::vector<ge::Expression> output_shape_;
  std::vector<std::vector<ge::Expression>> input_shapes_;
  ConcatCase case_ = ConcatCase::kNoLifting;
  size_t concat_dim_ = 0;
  int64_t total_fused_dim_size_ = 0L;
  int64_t output_dim_size_ = -1L;
};
```

**性能优化策略：**

1. **识别concat节点**
   - 在FusedAscBackend中查找concat节点
   ```cpp
   bool FindConcatAscBackendNode();
   static AscNodePtr FindConcatNode(const AscGraph &asc_graph);
   ```

2. **分析concat情况**
   - 判断concat的维度和对齐情况
   ```cpp
   graphStatus ParseConcatNode();
   graphStatus ParseConcatCase();
   ```

3. **性能lifting**
   - 对性能较差的concat场景进行lifting拆分
   ```cpp
   graphStatus NeedLifting(bool &need_lifting);
   graphStatus UnfoldFusedAscBackend() const;
   ```

4. **避免融合**
   - 对于某些concat场景，避免融合以提升性能
   ```cpp
   bool CheckGraph() const;
   bool HasBackwardFusion() const;
   bool IsTile() const;
   ```

### 2. AscIR生成阶段（`ascir/generator/`）

#### 2.1 ConcatAscIrCodegenImpl

**文件位置：**
- `compiler/graph/optimize/`autofuse/ascir/generator/v1_ascir_codegen_impl.h`
- `compiler/graph/optimize/`autofuse/ascir/generator/ascir_builtin_ops.cpp`

**功能：**
- 生成concat的AscIR节点
- 计算concat所需的临时buffer大小

**核心实现：**
```cpp
class ConcatAscIrCodegenImpl : public AscIrCodegen {
 public:
  size_t CalcTmpBufSize(const NodeView &node) override {
    return CalcConcatTmpSize(node);
  }
  
  std::string GetApiName() const override {
    return "ConcatApiCall";
  }
  
  std::string GetOpType() const override {
    return "Concat";
  }
  
  std::vector<std::string> GetHeaders() const override {
    return {"concat.h"};
  }
};
```

**注册信息：**
```cpp
REG_ASC_IR(Concat)
    .CalcTmpBufSize("CalcConcatTmpSize")
    .ComputeType(ge::ComputeType::kComputeConcat)
    .Impl(v1_soc_versions, {
      ge::ascir::AscIrImplCreator<ge::ascir::ConcatAscIrAttImpl>(),
      ge::ascir::AscIrImplCreator<ge::ascir::ConcatAscIrCodegenImpl>()
    })
```

#### 2.2 ConcatAscIrAttImpl

**文件位置：**
- `compiler/graph/optimize/`autofuse/ascir/generator/v1_ascir_att_impl.h`

**功能：**
- concat的自动tiling实现
- 生成concat的调度信息

### 3. 代码生成阶段（`codegen/api_call/concat/`）

#### 3.1 ConcatApiCall

**文件位置：**
- `compiler/graph/optimize/`autofuse/codegen/api_call/concat/concat_api_call.cpp`
- `compiler/graph/optimize/`autofuse/codegen/api_call/concat/concat_api_call.h`

**功能：**
- 生成concat的AscendC API调用代码
- 根据不同场景选择最优实现路径

**核心数据结构：**
```cpp
class ConcatApiCall : public ApiCall {
 protected:
  struct ConcatTiling {
    uint32_t gcd = 1U;                              // 最大公约数
    uint32_t tmp_buf_size = 0U;                       // 临时buffer大小
    uint32_t dst_col_size = 0U;                      // 目标列大小
    uint32_t dst_row_num_unit = 0U;                   // 目标行数单元
    uint32_t max_repeat_times = 0U;                   // 最大重复次数
    uint32_t max_element_num = 0U;                   // 最大元素数
    uint32_t max_orig_row_num = 0U;                   // 最大原始行数
    uint32_t per_repeat_size = 0U;                    // 每次重复大小
    uint32_t first_copy_repeat_times = 0U;              // 首次复制重复次数
    uint32_t last_trans_repeat_times = 0U;              // 最后转换重复次数
    bool any_padded = false;                           // 是否有填充
    bool all_static = true;                             // 是否全部静态
    ge::TriBool all_inputs_shape_equal = ge::TriBool::kUnknown;  // 所有输入形状相等
    bool can_use_gather = false;                        // 是否可以使用gather优化
    ge::Expression dst_col_size_expr;                    // 目标列大小表达式
    ge::Expression dst_row_stride;                       // 目标行步长
    std::vector<ge::Expression> src_col_size_exprs;     // 源列大小表达式
    std::vector<ge::Expression> src_col_actual_size_exprs; // 源列实际大小表达式
    std::vector<ge::Expression> src_non_zero_strides;     // 源非零步长
    std::vector<ge::Expression> src_row_strides;          // 源行步长
    std::vector<ge::Expression> last_dim_size_exprs;     // 最后维度大小表达式
    std::vector<int64_t> src_col_sizes;                 // 源列大小
    std::vector<ge::Expression> dst_offsets;              // 目标偏移
    std::vector<uint32_t> src_loop_strides;              // 源循环步长
    std::vector<uint32_t> src_buffer_offsets;             // 源buffer偏移
    std::vector<bool> is_padded;                        // 是否填充
    std::vector<uint32_t> second_last_dim_dim_strides;     // 倒数第二维度步长
    std::vector<uint32_t> gather_mask_dim_sizes;         // gather掩码维度大小
    ge::Expression total_rows_expr;                       // 总行数表达式
    uint32_t data_type_size = 0;                       // 数据类型大小
  };
};
```

**代码生成策略：**

1. **Tiling计算**
   ```cpp
   Status CalcTiling(size_t concat_dim,
                   const std::vector<std::reference_wrapper<const Tensor>> &inputs,
                   ConcatTiling &tiling) const;
   ```

2. **优化路径选择**
   ```cpp
   static bool IsAllAligned(ConcatApiCall::ConcatTiling &tiling,
                          const std::vector<ge::Expression> &col_size_exprs);
   ```

3. **API调用生成**
   ```cpp
   Status Generate(const TPipe &tpipe, 
                const std::vector<ascir::AxisId> &current_axis,
                const std::vector<std::reference_wrapper<const Tensor>> &inputs,
                const std::vector<std::reference_wrapper<const Tensor>> &outputs,
                std::string &result) const override;
   ```

**实现路径：**

1. **全对齐路径（AllAligned）**
   - 所有输入都满足对齐要求
   - 最高效的实现路径
   ```cpp
   static Status GenerateForAllAligned(const vector<std::reference_wrapper<const Tensor>> &inputs,
                                  const Tensor &y,
                                  const ConcatApiCall::ConcatTiling &tiling,
                                  const Tiler &tiler,
                                  std::stringstream &ss);
   ```

2. **普通路径**
   - 处理任意对齐情况
   - 使用更通用的实现

---

## 融合流程总结

### 完整融合流程图

```
原始GE图
    ↓
┌─────────────────────────────────────────┐
│  Pattern Fusion (图优化Pass)        │
├─────────────────────────────────────────┤
│ 1. FlattenConcatPass                │
│    - 展平嵌套的concat节点           │
│    - 简化concat结构                │
│                                    │
│ 2. ConcatSliceSimplificationPass     │
│    - 识别Slice(Concat(...))模式     │
│    - 直接提取slice范围               │
│    - 消除冗余操作                  │
└─────────────────────────────────────────┘
    ↓
优化后的GE图
    ↓
┌─────────────────────────────────────────┐
│  Can Fuse Strategy (融合策略判断)    │
├─────────────────────────────────────────┤
│ 1. ConcatFusionStrategy::CanFuse    │
│    - 检查融合规则                  │
│    - 判断融合限制                  │
│                                    │
│ 2. 融合规则检查：                  │
│    ❌ Concat + Concat              │
│    ❌ Concat + Reduce              │
│    ❌ 循环合并                    │
│    ✅ Concat -> Pointwise (后融合)  │
│    ✅ Split -> Concat (前融合)      │
│                                    │
│ 3. 融合限制检查：                  │
│    - 调度轴一致性                 │
│    - 融合优先级(HIGH)             │
│    - 融合数量限制                  │
└─────────────────────────────────────────┘
    ↓
融合后的AscBackend节点
    ↓
┌─────────────────────────────────────────┐
│  Lowering (Lowering阶段)            │
├─────────────────────────────────────────┤
│ 1. LowerConcatHelper                │
│    - 识别concat节点                │
│    - 分析concat情况                │
│                                       │
│ 2. 性能分析：                      │
│    - kFirstDim: 首维concat        │
│    - kAllAligned: 全对齐           │
│    - kOther: 其他情况              │
│    - kNoLifting: 不需要lifting     │
│                                    │
│ 3. 性能优化：                      │
│    - 必要时进行lifting拆分         │
│    - 避免性能较差的融合           │
└─────────────────────────────────────────┘
    ↓
AscIR图
    ↓
┌─────────────────────────────────────────┐
│  AscIR Generation (AscIR生成阶段)    │
├─────────────────────────────────────────┤
│ 1. ConcatAscIrCodegenImpl          │
│    - 生成Concat AscIR节点          │
│    - 计算临时buffer大小            │
│    - 设置计算类型                  │
│                                    │
│ 2. ConcatAscIrAttImpl             │
│    - 自动tiling实现               │
│    - 生成调度信息                 │
└─────────────────────────────────────────┘
    ↓
优化后的AscIR图
    ↓
┌─────────────────────────────────────────┐
│  Code Generation (代码生成阶段)      │
├─────────────────────────────────────────┤
│ 1. ConcatApiCall                   │
│    - 计算tiling信息              │
│    - 选择优化路径                 │
│                                    │
│ 2. 代码生成路径：                  │
│    - IsAllAligned: 全对齐路径      │
│    - 普通路径                    │
│                                    │
│ 3. 生成AscendC API调用            │
└─────────────────────────────────────────┘
    ↓
最终Kernel代码
```

### 关键处理节点

| 阶段 | 文件 | 核心功能 |
|------|------|----------|
| 图优化 | `flatten_concat_pass.cpp` | 展平嵌套concat |
| 图优化 | `concat_slice_simplification_pass.cpp` | 简化concat+slice |
| 融合策略 | `concat_fusion_strategy.cpp` | 判断融合规则 |
| Lowering | `lower_concat_helper.cpp` | 性能优化和lifting |
| AscIR生成 | `v1_ascir_codegen_impl.h` | 生成AscIR节点 |
| 代码生成 | `concat_api_call.cpp` | 生成Kernel代码 |

---

## 关键设计思想

### 1. 保守融合策略

**设计理念：**
- concat有严格的融合限制，避免性能退化
- 只在明确能提升性能的场景下进行融合

**实现方式：**
```cpp
// 禁止的融合场景
- Concat + Concat
- Concat + Reduce
- 循环合并

// 支持的融合场景
- Concat -> Pointwise (后融合)
- Split -> Concat (前融合)
```

### 2. 性能导向

**设计理念：**
- 通过lifting机制避免性能较差的concat融合
- 动态分析concat场景并选择最优策略

**实现方式：**
```cpp
enum class ConcatCase {
  kFirstDim,     // 首维concat：最优场景
  kAllAligned,    // 全对齐：高效场景
  kOther,         // 其他情况：需要评估
  kNoLifting     // 不需要lifting：保持融合
};

// 性能不佳时自动lifting
if (need_lifting) {
  UnfoldFusedAscBackend();
}
```

### 3. 多路径优化

**设计理念：**
- 根据对齐情况选择不同的代码生成路径
- 针对不同场景进行专门优化

**实现方式：**
```cpp
struct ConcatTiling {
  bool all_static;                    // 静态形状优化
  bool can_use_gather;               // gather优化
  ge::TriBool all_inputs_shape_equal;  // 形状相等优化
  // ... 更多优化标志
};

// 优化路径选择
if (IsAllAligned(tiling, col_size_exprs)) {
  GenerateForAllAligned(...);  // 高效路径
} else {
  GenerateForOther(...);        // 通用路径
}
```

### 4. 临时buffer管理

**设计理念：**
- 精确计算和管理concat所需的临时存储
- 避免内存浪费和性能损失

**实现方式：**
```cpp
// 临时buffer大小计算
size_t CalcTmpBufSize(const NodeView &node) {
  return CalcConcatTmpSize(node);
}

// Tiling信息包含详细的buffer需求
struct ConcatTiling {
  uint32_t tmp_buf_size;              // 临时buffer大小
  std::vector<uint32_t> src_buffer_offsets;  // 源buffer偏移
  std::vector<ge::Expression> dst_offsets;     // 目标偏移
  // ...
};
```

### 5. 融合优先级管理

**设计理念：**
- concat融合具有较高优先级
- 在资源允许时优先进行concat融合

**实现方式：**
```cpp
FusionPriority GetFusionPairPriority(const NodePtr &node1, const NodePtr &node2) {
  if (attr->GetFuseType() == loop::FuseType::kConcat) {
    return FusionPriority::HIGH;  // 高优先级
  }
  return FusionPriority::DEFAULT;
}
```

---

## 附录：关键配置参数

### 融合配置

```cpp
// Concat算法配置
constexpr int32_t kConcatAlgTranspose = 0;  // 转置算法
constexpr int32_t kAlgScatter = 1;         // Scatter算法

// 性能配置
constexpr int64_t kAlignment = 32;           // 对齐边界
constexpr uint32_t kMaxInputNum = 63U;     // 最大输入数
```

### 后端配置

```cpp
// 后端规范
class BackendSpec {
  int concat_alg;  // concat算法选择
  // 0: kConcatAlgTransposeTranspose
  // 1: kConcatAlgScatter
};
```

---

## 总结

Concat算子的融合架构体现了以下设计原则：

1. **分层处理**：前端图优化、融合策略、后端代码生成各司其职
2. **性能优先**：通过lifting机制保证融合不降低性能
3. **灵活优化**：根据不同场景选择最优实现路径
4. **精确管理**：严格控制临时buffer和融合限制

这种架构确保了concat算子既能享受融合带来的性能提升，又能在性能不佳时自动降级处理，实现了性能和正确性的平衡。