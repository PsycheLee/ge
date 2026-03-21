# 性能公式子项分解与可读性提升设计方案

## 一、背景与目标

### 1.1 背景

当前 AUTOFUSE ATT 生成的性能公式表达式可读性较差，例如：

```cpp
double x1Local_Load_AIV_MTE2_perf_case1 = ((2 * R * nio_size / (((7.31 / (block_dim)) + 7.91))) + 27.01);
```

开发人员难以快速理解公式中各个子项的含义和贡献。

### 1.2 目标

提升性能公式在以下场景的可读性：
- **日志输出**：调试时快速定位性能瓶颈
- **生成代码**：tiling_func.cpp 中的性能公式注释

## 二、需求确认

| 需求项 | 决策 |
|-------|------|
| 目标场景 | 日志输出 + 生成代码 |
| 分解粒度 | 中等粒度，按语义子项分解（如 `base_cycles`、`head_cost`、`stride_penalty`）|
| 命名方式 | 在代码中显式定义子项名称 |
| 落地方式 | 渐进式改造，先改核心 API（Load/Store/Vector计算）|
| 输出格式 | 日志紧凑型，代码展开型 |
| 子项结构 | Map 灵活扩展（`std::map<std::string, Expr>`）|
| 零值处理 | 不显示为零的子项 |
| 公式显示 | 显示计算公式（如 `data_size / throughput = 172.2`）|

## 三、数据结构设计

### 3.1 扩展 PerfOutputInfo

**文件位置**：`compiler/graph/optimize/autofuse/att/gen_model_info/api_perf_register/api_perf.h`

```cpp
struct PerfOutputInfo {
  std::map<PipeType, Expr> pipe_res;
  TernaryOpMap ternary_ops;
  std::map<std::string, Expr> sub_items;  // 新增：子项存储
  vector<CacheLineConfig> *cache_line_config{nullptr};

  // 新增：添加子项（自动过滤零值）
  void AddSubItem(const std::string &name, const Expr &expr);

  // 新增：格式化输出方法
  std::string ToCompactString();   // 紧凑型，用于日志
  std::string ToExpandedString(const std::string &prefix);  // 展开型，用于代码注释
};
```

### 3.2 AddSubItem 实现

**文件位置**：`compiler/graph/optimize/autofuse/att/gen_model_info/api_perf_register/utils/api_perf_utils.cpp`

```cpp
void PerfOutputInfo::AddSubItem(const std::string &name, const Expr &expr) {
  // 静态常量且值为 0 时不添加
  if (expr.IsConstExpr()) {
    int32_t val = 0;
    expr.GetConstValue(val);
    if (val == 0) {
      return;
    }
  }
  sub_items[name] = expr;
}
```

## 四、子项命名规范

### 4.1 模型类型与子项对应表

| 模型类型 | 子项名称 | 含义 | 计算公式 |
|---------|---------|------|----------|
| **SimpleLinear** | `base_cost` | 基础开销 | k * data_size + b |
| **LoadStoreFunc** | `data_size` | 数据大小（字节）| dim_product * dtype_size |
| | `throughput` | 吞吐率 | a + b / block_dim |
| | `base_cycles` | 基础周期 | data_size / throughput |
| | `head_cost` | 启动开销 | h 参数 |
| | `align_penalty` | 对齐惩罚 | hl * (256 - (h + 512/t)) |
| **LoadStoreStrideFunc** | `block_count` | 块数量 | 前N-1维乘积 |
| | `stride_cost` | stride开销 | k * block_count * (stride % 256) |
| **LoadStoreStrideV2Func** | `block_count` | 块数量 | 按block_count_idx计算 |
| | `stride_used` | 实际stride | min(stride * dtype_size, upper) |
| | `stride_cost` | stride开销 | k * block_count * stride_used |
| **LoadStoreStrideV2WithPenaltyFunc** | `stride_cost` | 基础stride开销 | 同上 |
| | `stride_penalty` | 惩罚项 | penalty_coeff * block_count_idx * stride_used |
| **StoreFunc** | `blocklen` | 块长度 | dims[last] * dtype_size |
| | `block_count` | 块数量 | 前N-1维乘积 |
| | `block_cost` | 块开销 | (a * blocklen + b) * block_count |
| | `head_cost` | 启动开销 | h 参数 |

### 4.2 子项命名约定

- 使用 `snake_case` 命名风格
- 名称应具有语义化，能表达计算含义
- 常见后缀：
  - `_cost`：开销类
  - `_penalty`：惩罚项
  - `_cycles`：周期数
  - `_size`：大小
  - `_count`：数量

## 五、输出格式设计

### 5.1 代码注释（展开型）

**生成位置**：`tiling_code_gen_impl.cpp` 中的 `GenVariableAnnotation` 函数

**格式示例**：

```cpp
/*
 * Load_0_AIV_MTE2_perf:
 *   data_size = 2 * R * nio_size = 2048
 *   throughput = 15.90 / block_dim + 9.91 = 11.89
 *   base_cycles = data_size / throughput = 172.2
 *   head_cost = 27.01
 *   perf = base_cycles + head_cost = 199.21
 */
```

**Store 节点示例**：

```cpp
/*
 * Store_0_AIV_MTE3_perf:
 *   blocklen = 2 * R = 128
 *   block_count = nio_size = 16
 *   block_cost = (ak * block_dim + ab) * blocklen + (bk * block_dim + bb) = 156.8
 *   head_cost = 12.09
 *   perf = block_cost + head_cost = 168.89
 */
```

**带惩罚项示例**：

```cpp
/*
 * Load_1_AIV_MTE2_perf:
 *   block_count = 8
 *   stride_used = 64
 *   stride_cost = 0.07 * 8 * 64 = 35.84
 *   stride_penalty = 0.02 * 2 * 64 = 2.56
 *   perf = stride_cost + stride_penalty = 38.4
 */
```

### 5.2 日志输出（紧凑型）

**生成位置**：`pipe_perf_expr.cpp` 中的日志输出

**格式示例**：

```
[PERF] Load_0[Load]: AIV_MTE2 = (base_cycles=172.2 + head_cost=27.01) = 199.21
[PERF] Store_0[Store]: AIV_MTE3 = (block_cost=156.8 + head_cost=12.09) = 168.89
[PERF] Add_0[Add]: AIV_VEC = base_cost=42.78
```

**零值不显示**：

```
[PERF] Load_1[Load]: AIV_MTE2 = (base_cycles=172.2 + head_cost=27.01) = 199.21
// align_penalty=0 不显示
```

## 六、核心 API 改造计划

### 6.1 Phase 1：基础框架

| 文件 | 改动内容 |
|-----|---------|
| `api_perf.h` | 扩展 `PerfOutputInfo` 结构体，添加 `sub_items`、`AddSubItem`、格式化方法 |
| `api_perf_utils.h/cpp` | 实现 `AddSubItem`、`ToCompactString`、`ToExpandedString` |

### 6.2 Phase 2：核心 API 改造

**优先改造顺序**：

1. **LoadStoreFunc**（最常用）
   - 文件：`api_perf_utils.cpp`
   - 涉及 API：Load、Store、LoadSmallBlk、StoreLargeBlk

2. **SimpleLinear**（Vector 计算类）
   - 文件：`api_perf_utils.cpp`
   - 涉及 API：Add、Mul、Sub、Exp、Sqrt 等

3. **LoadStoreStrideFunc / LoadStoreStrideV2Func**
   - 文件：`api_perf_utils.cpp`
   - 涉及 API：LoadStride、StoreStride

4. **LoadStoreStrideV2WithPenaltyFunc**
   - 文件：`api_perf_utils.cpp`
   - 涉及 API：带惩罚的 stride 操作

5. **StoreFunc**
   - 文件：`api_perf_utils.cpp`
   - 涉及 API：StoreSmallBlk

### 6.3 Phase 3：输出集成

| 文件 | 改动内容 |
|-----|---------|
| `pipe_perf_expr.cpp` | 使用子项信息生成紧凑型日志输出 |
| `tiling_code_gen_impl.cpp` | 使用子项信息生成展开型代码注释 |
| `ternary_op.cpp` | 扩展 `DecomposeNamedVars` 支持子项格式化 |

## 七、实现细节

### 7.1 LoadStoreFunc 改造示例

**改造前**：

```cpp
ge::Status LoadStoreFunc(const std::map<std::string, float> &param_map,
                         const std::vector<Expr> &dims, const Expr &stride, Expr &res) {
  Expr h = CreateExpr(param_map.at("h"));
  Expr a = CreateExpr(param_map.at("a"));
  Expr b = CreateExpr(param_map.at("b"));
  Expr hl = CreateExpr(param_map.at("hl"));
  Expr data_type_size = CreateExpr(param_map.at("data_type_size"));
  Expr dim_product = accumulate(dims.begin(), dims.end(), CreateExpr(1), std::multiplies<>());
  Expr blockdim = CreateExpr("block_dim");
  Expr t = ge::sym::Add(a, ge::sym::Div(b, blockdim));
  Expr data_size = ge::sym::Mul(dim_product, data_type_size);
  auto cycles = ge::sym::Div(data_size, t);
  Expr penalty = hl * (CreateExpr(256) - (h + ge::sym::Div(CreateExpr(512), t)));
  res = ge::sym::Add(ge::sym::Add(cycles, h), penalty);
  return ge::SUCCESS;
}
```

**改造后**：

```cpp
ge::Status LoadStoreFunc(const std::map<std::string, float> &param_map,
                         const std::vector<Expr> &dims, const Expr &stride,
                         Expr &res, PerfOutputInfo &perf_info) {
  Expr h = CreateExpr(param_map.at("h"));
  Expr a = CreateExpr(param_map.at("a"));
  Expr b = CreateExpr(param_map.at("b"));
  Expr hl = CreateExpr(param_map.at("hl"));
  Expr data_type_size = CreateExpr(param_map.at("data_type_size"));
  Expr dim_product = accumulate(dims.begin(), dims.end(), CreateExpr(1), std::multiplies<>());
  Expr blockdim = CreateExpr("block_dim");

  // 子项计算
  Expr data_size = ge::sym::Mul(dim_product, data_type_size);
  perf_info.AddSubItem("data_size", data_size);

  Expr throughput = ge::sym::Add(a, ge::sym::Div(b, blockdim));
  perf_info.AddSubItem("throughput", throughput);

  Expr base_cycles = ge::sym::Div(data_size, throughput);
  perf_info.AddSubItem("base_cycles", base_cycles);

  perf_info.AddSubItem("head_cost", h);

  Expr penalty = hl * (CreateExpr(256) - (h + ge::sym::Div(CreateExpr(512), t)));
  perf_info.AddSubItem("align_penalty", penalty);

  res = ge::sym::Add(ge::sym::Add(base_cycles, h), penalty);
  return ge::SUCCESS;
}
```

### 7.2 格式化输出实现

**ToCompactString**：

```cpp
std::string PerfOutputInfo::ToCompactString() {
  std::string res;
  auto replace_vars = ConcursiveReplaceVars(ternary_ops);
  for (const auto &pair : pipe_res) {
    res += PipeType2Str.at(pair.first) + " = ";
    if (!sub_items.empty()) {
      std::vector<std::string> item_strs;
      for (const auto &item : sub_items) {
        item_strs.push_back(item.first + "=" + Str(item.second.Replace(replace_vars)));
      }
      res += "(" + Join(item_strs, " + ") + ")";
    } else {
      res += Str(pair.second.Replace(replace_vars));
    }
  }
  return res;
}
```

**ToExpandedString**：

```cpp
std::string PerfOutputInfo::ToExpandedString(const std::string &prefix) {
  std::string res;
  auto replace_vars = ConcursiveReplaceVars(ternary_ops);

  for (const auto &pair : pipe_res) {
    res += prefix + "_" + PipeType2Str.at(pair.first) + "_perf:\n";

    // 输出子项
    for (const auto &item : sub_items) {
      Expr replaced = item.second.Replace(replace_vars);
      res += " *   " + item.first + " = " + Str(item.second) + " = " + Str(replaced) + "\n";
    }

    // 输出最终公式
    if (!sub_items.empty()) {
      std::string formula;
      for (const auto &item : sub_items) {
        if (!formula.empty()) formula += " + ";
        formula += item.first;
      }
      res += " *   perf = " + formula + " = " + Str(pair.second.Replace(replace_vars)) + "\n";
    }
  }
  return res;
}
```

## 八、测试验证

### 8.1 单元测试

- 测试 `AddSubItem` 零值过滤
- 测试 `ToCompactString` 输出格式
- 测试 `ToExpandedString` 输出格式

### 8.2 集成测试

- 验证 Load/Store 节点性能公式输出
- 验证生成代码中的注释格式
- 验证日志输出格式

## 九、后续扩展

### 9.1 第二批 API 改造

- Cast、Compare 类 API
- Reduce 类 API（WholeReduce、BlockReduce）
- 特殊 API（Gather、Select、Sigmoid）

### 9.2 工具集成

- 子项信息可用于性能分析工具
- 支持导出为 JSON 格式供外部工具使用

## 十、风险与对策

| 风险 | 对策 |
|-----|------|
| 改造工作量大 | 渐进式改造，优先核心 API |
| 子项命名不统一 | 建立命名规范文档 |
| 性能开销 | 子项仅在调试模式下计算 |
| 向后兼容 | 保留原有接口，新增带 `PerfOutputInfo` 参数的重载 |

---

**文档版本**：v1.0
**创建日期**：2025-03-21
**作者**：Claude
