
# 算子符号化形状推导方案设计文档

## 1. 需求背景

### 1.1 技术背景

在深度学习编译器中，算子的形状推导是图优化、内存规划和算子调度的基础环节。传统的数值形状推导依赖于编译期已知的具体数值维度，在面对动态形状场景（如可变批次大小、动态序列长度、符号化维度参数）时存在显著局限性，无法准确推断输出形状。

### 1.2 覆盖算子范围

本方案覆盖以下核心算子的符号化形状推导：

| 算子类别 | 算子名称 | 应用场景 |
|----------|----------|----------|
| 注意力机制 | FlashAttentionScore | Flash注意力优化实现 |
| 注意力机制 | FusedInferAttentionScore | 融合推理注意力、Page Attention支持 |
| 归一化 | LayerNormV4 | 层归一化、动态归一化维度 |
| 索引操作 | Index | 多维索引、张量切片 |
| 逐元素操作 | Sin、MaskedFill、Ceil | 数学运算、条件填充、取整操作 |
| 卷积算子 | Conv2DV2 | 图像特征提取、CNN网络 |
| 张量运算 | Einsum | 爱因斯坦求和约定、灵活张量收缩 |

---

## 2. 通用设计原则

```
┌─────────────────────────────────────────────────────────────┐
│                    符号化推导流程                           │
├─────────────────────────────────────────────────────────────┤
│  1. 输入解析      →  获取输入张量的符号化形状               │
│  2. 属性校验      →  校验算子属性的合法性                   │
│  3. 维度映射      →  将逻辑维度映射到符号表达式             │
│  4. 公式计算      →  应用算子特定公式推导输出形状           │
│  5. 约束生成      →  生成符号约束条件                     │
│  6. 输出回写      →  将结果写入输出符号形状                 │
└─────────────────────────────────────────────────────────────┘
```

---

## 3. FlashAttentionScore 算子符号化推导方案

### 3.1 算子概述

**算子原型：**

```cpp
REG_OP(FlashAttentionScore)
    .INPUT(query, TensorType({DT_FLOAT8_E5M2, DT_FLOAT8_E4M3FN, DT_FLOAT16, DT_BF16, DT_FLOAT32}))
    .INPUT(key, TensorType({DT_FLOAT8_E5M2, DT_FLOAT8_E4M3FN, DT_FLOAT16, DT_BF16, DT_FLOAT32}))
    .INPUT(value, TensorType({DT_FLOAT8_E5M2, DT_FLOAT8_E4M3FN, DT_FLOAT16, DT_BF16, DT_FLOAT32}))
    .OPTIONAL_INPUT(real_shift, TensorType({DT_FLOAT16, DT_BF16, DT_FLOAT32}))
    .OPTIONAL_INPUT(drop_mask, TensorType({DT_UINT8}))
    .OPTIONAL_INPUT(padding_mask, TensorType({DT_FLOAT16, DT_BF16, DT_FLOAT32}))
    .OPTIONAL_INPUT(atten_mask, TensorType({DT_BOOL, DT_UINT8}))
    .OUTPUT(softmax_max, TensorType({DT_FLOAT32}))
    .OUTPUT(softmax_sum, TensorType({DT_FLOAT32}))
    .OUTPUT(softmax_out, TensorType({DT_FLOAT16, DT_BF16, DT_FLOAT32}))
    .OUTPUT(attention_out, TensorType({DT_FLOAT16, DT_BF16, DT_FLOAT32}))
    .ATTR(scale_value, Float, 1.0)
    .ATTR(head_num, Int, 1)
    .ATTR(input_layout, String, "BSH")
    .OP_END_FACTORY_REG(FlashAttentionScore)
```

| 属性 | 说明 |
|------|------|
| **算子功能** | 计算Flash注意力分数，支持多种输入布局格式和HIFLOAT8数据类型优化 |
| **输入** | `query`、`key`、`value`三个张量 |
| **输出** | `softmax_max`、`softmax_sum`、`softmax_out`、`attention_out`四个张量 |
| **关键属性** | `head_num`（注意力头数）、`input_layout`（输入布局格式） |
| **支持格式** | BSH、SBH、BSND、BNSD、TND |

**约束条件列表：**

| 约束类型 | 说明 |
|----------|------|
| 布局约束 | 输入布局必须是BSH、SBH、BSND、BNSD或TND |
| 头数约束 | head_num必须为非负整数 |

### 3.2 核心数据结构

```cpp
typedef struct {
  Expression shape_b;  // 批次维度
  Expression shape_s;  // 序列长度维度
  Expression shape_t;  // 时间步维度（TND布局）
} FlashAttentionDims;
```

### 3.3 核心推导逻辑

**Step 1: 输入解析**

获取query、key、value张量的符号化形状，以及`head_num`和`input_layout`属性。

**Step 2: 布局验证**

验证输入布局是否在支持列表中（BSH、SBH、BSND、BNSD、TND）。

**Step 3: 维度计算**

根据输入布局计算逻辑维度：

| 布局 | 维度映射 |
|------|----------|
| BSH | shape_b = query[0], shape_s = query[1] |
| SBH | shape_s = query[0], shape_b = query[1] |
| BSND | shape_b = query[0], shape_s = query[1] |
| BNSD | shape_b = query[0], shape_s = query[2] |
| TND | shape_t = query[0] |

**Step 4: 输出形状设置**

FlashAttentionScore有四个输出，分别进行形状设置：

**(1) softmax_max 输出形状**

存储softmax计算过程中的最大值，形状为：

| 输入类型/布局 | 形状 |
|---------------|------|
| HIFLOAT8输入 | `[B, head_num, S, 1]` |
| TND布局 | `[T, head_num, 8]` |
| BSH/SBH/BSND/BNSD布局 | `[B, head_num, S, 8]` |

**(2) softmax_sum 输出形状**

存储softmax归一化因子的累加和，形状与softmax_max相同：

| 输入类型/布局 | 形状 |
|---------------|------|
| HIFLOAT8输入 | `[B, head_num, S, 1]` |
| TND布局 | `[T, head_num, 8]` |
| BSH/SBH/BSND/BNSD布局 | `[B, head_num, S, 8]` |

**(3) softmax_out 输出形状**

存储softmax的输出结果，用于后续计算。形状固定为：
- `[0, 0, 0, 0]`（占位符，实际形状根据上下文动态确定）

**(4) attention_out 输出形状**

注意力输出张量，形状初始化为query形状，然后根据布局调整最后一个维度：

| 布局 | 输出维度调整 |
|------|--------------|
| BSND/BNSD | 使用value的最后一个维度 |
| TND | 使用value的最后一个维度 |
| BSH/SBH | 计算 `d2 * n1` 作为输出深度 |

### 3.4 示例说明

**输入:**
- `query_shape = (2, 32, 8, 64)`
- `key_shape = (2, 48, 8, 64)`
- `value_shape = (2, 48, 8, 128)`
- `input_layout = "BSND"`
- `head_num = 8`

**输出:**
- `softmax_max_shape = (2, 8, 32, 8)`
- `softmax_sum_shape = (2, 8, 32, 8)`
- `softmax_out_shape = (0, 0, 0, 0)`
- `attention_out_shape = (2, 32, 8, 128)`

---

## 4. FusedInferAttentionScore 算子符号化推导方案

### 6.1 算子概述

**算子原型：**

```cpp
REG_OP(FusedInferAttentionScore)
    .INPUT(query, TensorType({DT_INT8, DT_FLOAT16, DT_BF16, DT_HIFLOAT8, DT_FLOAT8_E5M2, DT_FLOAT8_E4M3FN}))
    .DYNAMIC_INPUT(key, TensorType({DT_INT8, DT_FLOAT16, DT_BF16, DT_HIFLOAT8, DT_FLOAT8_E5M2, DT_FLOAT8_E4M3FN, DT_FLOAT4_E2M1, DT_FLOAT4_E1M2, DT_INT4}))
    .DYNAMIC_INPUT(value, TensorType({DT_INT8, DT_FLOAT16, DT_BF16, DT_HIFLOAT8, DT_FLOAT8_E5M2, DT_FLOAT8_E4M3FN, DT_FLOAT4_E2M1, DT_FLOAT4_E2M1, DT_INT4}))
    .OPTIONAL_INPUT(pse_shift, TensorType({DT_FLOAT16, DT_BF16}))
    .OPTIONAL_INPUT(atten_mask, TensorType({DT_FLOAT16, DT_BOOL, DT_UINT8, DT_INT8}))
    .OPTIONAL_INPUT(actual_seq_lengths, TensorType({DT_INT64}))
    .OPTIONAL_INPUT(actual_seq_lengths_kv, TensorType({DT_INT64}))
    .OUTPUT(attention_out, TensorType({DT_INT8, DT_FLOAT16, DT_BF16, DT_HIFLOAT8, DT_FLOAT8_E5M2, DT_FLOAT8_E4M3FN}))
    .OUTPUT(softmax_lse, TensorType({DT_FLOAT}))
    .ATTR(numHeads, Int, 1)
    .ATTR(numKeyValueHeads, Int, 1)
    .ATTR(input_layout, String, "BSH")
    .ATTR(softmaxLseFlag, Bool, false)
    .OP_END_FACTORY_REG(FusedInferAttentionScore)
```

| 属性 | 说明 |
|------|------|
| **算子功能** | 计算融合推理注意力分数，支持多种输入输出布局格式，支持Page Attention优化 |
| **输入** | `query`、`key`、`value`等张量，支持动态输入 |
| **输出** | `attention_out`（注意力输出）、`softmax_lse`（softmax对数和）两个张量 |
| **关键属性** | `numHeads`、`numKeyValueHeads`、`input_layout`、`softmaxLseFlag` |
| **支持格式** | BSH、BSND、BNSD、TND、NTD、NSD、BNSD_BSND等多种组合 |

**约束条件列表：**

| 约束类型 | 说明 |
|----------|------|
| 头数约束 | numHeads不能为0 |
| KV头数约束 | numKeyValueHeads为0时等于numHeads |
| 布局约束 | 输入布局必须是支持的布局格式之一 |

### 6.2 核心数据结构

```cpp
typedef struct {
  Expression shape_b;   // 批次维度
  Expression shape_s1;  // query序列长度
  Expression shape_n1;  // query头数
  Expression shape_d1;  // query深度
  Expression shape_t;   // 时间步维度
} FusedInferAttentionDims;
```

### 6.3 核心推导逻辑

**Step 1: 输入解析**

获取query、key、value张量形状，区分Page Attention和非Page Attention场景。

**Step 2: 布局映射**

根据`input_layout`确定query布局和output布局，支持多种布局组合映射：

| input_layout | query_layout | attention_out_layout |
|--------------|--------------|----------------------|
| BSH | BSH | BSH |
| BSND | BSND | BSND |
| BNSD | BNSD | BNSD |
| TND | TND | TND |
| NTD | NTD | NTD |
| BNSD_BSND | BNSD | BSND |
| BSH_BNSD | BSH | BNSD |
| BSND_BSND | BSND | BSND |
| NTD_TND | NTD | TND |
| BSH_NBSD | BSH | NBSD |
| BSND_NBSD | BSND | NBSD |
| BNSD_NBSD | BNSD | NBSD |
| TND_NTD | TND | NTD |
| NSD | NSD | NSD |

**Step 3: 维度计算**

根据query布局计算逻辑维度：

| 布局类型 | 布局 | shape_b | shape_s1 | shape_n1 | shape_d1 | shape_t |
|----------|------|---------|----------|----------|----------|---------|
| 3D布局 | BSH | query[0] | query[1] | numHeads | query[2]/numHeads | - |
| 4D布局 | BSND | query[0] | query[1] | query[2] | query[3] | - |
| 4D布局 | BNSD | query[0] | query[2] | query[1] | query[3] | - |
| 3D布局 | NSD | 1 | query[1] | query[0] | query[2] | - |
| 3D布局 | TND | - | - | query[1] | query[2] | query[0] |
| 3D布局 | NTD | - | - | query[0] | query[2] | query[1] |

**Step 4: Value深度计算**

Value深度（`valueD`）是注意力输出的最后一个维度，根据是否启用Page Attention以及value张量的维度数采用不同的计算方式：

**(1) Page Attention 场景**

当启用Page Attention时（通过检查`block_table`输入是否存在判断），根据value张量的维度数计算：

| value维度数 | 计算方式 | 说明 |
|-------------|----------|------|
| 3D | `valueD = value[2] / numKeyValueHeads` | 3D布局如BSH，最后一维包含头数信息 |
| 4D | `valueD = value[3]` | 4D布局如BSND/BNSD，最后一维即为深度 |
| 5D | `valueD = value[2] * value[4]` | 5D布局特殊处理，合并特定维度 |

**(2) 非Page Attention 场景**

当未启用Page Attention时，要求value张量维度数必须与query张量维度数相等，然后根据query布局计算：

| query布局 | value维度数 | 计算方式 |
|-----------|-------------|----------|
| BSH | 3D | `valueD = value[2] / numKeyValueHeads` |
| BSND | 4D | `valueD = value[3]` |
| BNSD | 4D | `valueD = value[3]` |
| TND | 3D | `valueD = value[2]` |
| NTD | 3D | `valueD = value[2]` |
| NSD | 3D | `valueD = value[2]` |

**Step 5: 输出形状设置**

FusedInferAttentionScore有两个输出，分别进行形状设置：

**(1) attention_out 输出形状**

注意力输出张量，根据输出布局类型推导：

| 输出布局 | 形状结构 |
|----------|----------|
| BSH | `[B, S, numHeads * valueD]` |
| BSND | `[B, S, N, valueD]` |
| BNSD | `[B, N, S, valueD]` |
| NBSD | `[N, B, S, valueD]` |
| TND | `[T, N, valueD]` |
| NTD | `[N, T, valueD]` |
| NSD | `[N, S, valueD]` |

**(2) softmax_lse 输出形状**

softmax对数和输出，根据`softmaxLseFlag`决定是否输出：

| 布局类型 | 形状结构 |
|----------|----------|
| TND/NTD | `[T, N, 1]` |
| BSH/BSND/BNSD/NBSD/NSD | `[B, N, S, 1]` |

### 6.4 示例说明

**输入:**
- `query_shape = (2, 32, 8, 64)`
- `value_shape = (2, 48, 8, 128)`
- `input_layout = "BSND"`
- `numHeads = 8`
- `softmaxLseFlag = true`

**输出:**
- `attention_out_shape = (2, 32, 8, 128)`
- `softmax_lse_shape = (2, 8, 32, 1)`

---

## 5. LayerNormV4 算子符号化推导方案

### 7.1 算子概述

**算子原型：**

```cpp
REG_OP(LayerNormV4)
    .INPUT(x, "T1")
    .INPUT(normalized_shape, "T2")
    .OPTIONAL_INPUT(gamma, "T3")
    .OPTIONAL_INPUT(beta, "T4")
    .OUTPUT(y, "T5")
    .OUTPUT(mean, "T6")
    .OUTPUT(rstd, "T7")
    .OP_END_FACTORY_REG(LayerNormV4)
```

| 属性 | 说明 |
|------|------|
| **算子功能** | 计算层归一化，支持动态归一化维度 |
| **输入** | `x`（输入张量）、`norm_shape`（归一化维度标识） |
| **输出** | `y`（归一化输出）、`mean`（均值）、`rstd`（标准差倒数）三个张量 |
| **核心特性** | 根据norm_shape动态确定归一化维度范围 |

**约束条件列表：**

| 约束类型 | 说明 |
|----------|------|
| 维度约束 | norm_shape长度必须小于等于输入张量维度数 |

### 7.2 核心推导逻辑

**Step 1: 输入解析**

获取输入张量x的形状和norm_shape张量的值。

**Step 2: 归一化轴计算**

计算归一化起始轴：`begin_norm_axis = x_dim_num - norm_shape_len`

**Step 3: 输出形状设置**

LayerNormV4有三个输出，分别进行形状设置：

**(1) y 输出形状**

归一化后的输出张量，形状与输入x完全相同：
- `y_shape = x_shape`

**(2) mean 输出形状**

归一化过程中计算的均值，对输入x在归一化维度上进行reduce操作，非归一化维度保持不变，归一化维度设为1：
- 假设输入形状为 `[d0, d1, ..., dn-1]`
- 归一化维度范围：`[begin_norm_axis, n-1]`
- mean形状：非归一化维度保持原值，归一化维度设为1

**(3) rstd 输出形状**

归一化过程中计算的标准差倒数，形状与mean相同：
- `rstd_shape = mean_shape`

### 7.3 示例说明

**输入:**
- `x_shape = (2, 3, 4, 5)`
- `norm_shape = [4, 5]`（表示最后两个维度进行归一化）

**输出:**
- `y_shape = (2, 3, 4, 5)`
- `mean_shape = (2, 3, 1, 1)`
- `rstd_shape = (2, 3, 1, 1)`

---

## 6. Index 算子符号化推导方案

### 8.1 算子概述

**算子原型：**

```cpp
REG_OP(Index)
    .INPUT(x, TensorType::BasicType())
    .INPUT(indexed_sizes, TensorType({DT_INT64}))
    .INPUT(indexed_strides, TensorType({DT_INT64}))
    .DYNAMIC_INPUT(indices, TensorType({DT_INT64, DT_INT32}))
    .OUTPUT(y, TensorType::BasicType())
    .OP_END_FACTORY_REG(Index)
```

| 属性 | 说明 |
|------|------|
| **算子功能** | 根据索引从输入张量中提取元素，支持多维索引和广播 |
| **输入** | `x`（输入张量）、`sizes`（索引维度标识）、`strides`（步长）、`indices`（索引张量列表） |
| **输出** | `y`（输出张量） |
| **核心特性** | 支持索引维度连续和不连续两种情况 |

**约束条件列表：**

| 约束类型 | 说明 |
|----------|------|
| sizes约束 | sizes必须包含常量值 |
| 索引约束 | 索引维度必须有效 |

### 8.2 核心推导逻辑

**Step 1: 输入解析**

获取输入x的形状和sizes张量的值（sizes中值为1表示对应维度需要索引）。

**Step 2: 索引张量收集**

遍历 `sizes` 属性数组，根据值为1的位置确定需要索引的维度，并从输入中收集对应的索引张量形状：

| 输入位置 | 说明 |
|----------|------|
| 输入0 | x（待索引的输入张量） |
| 输入1 | sizes（索引维度标识） |
| 输入2 | strides（步长，可选） |
| 输入3及以后 | indices（索引张量序列） |

**收集逻辑：**

1. **遍历 sizes 数组**：逐个检查每个维度是否需要索引（sizes[i] == 1）
2. **按顺序获取索引张量**：索引张量从第3个输入开始，与 sizes 中值为1的位置一一对应
3. **边界检查**：如果 sizes 索引超出输入张量维度范围，发出警告并停止收集
4. **常量检查**：sizes 必须为常量值，否则不支持符号化推导

**示例：**

假设 `x_shape = (2, 3, 4, 5)`，`sizes = (1, 0, 1, 0)`：
- sizes[0] = 1 → 需要索引，收集第3个输入作为第1维索引
- sizes[1] = 0 → 不需要索引，跳过
- sizes[2] = 1 → 需要索引，收集第4个输入作为第2维索引
- sizes[3] = 0 → 不需要索引，跳过

最终 `indices_shape_list` 包含第3和第4个输入的形状。

**Step 3: 无索引情况处理**

若无索引张量，输出形状等于输入形状。

**Step 4: 广播形状计算**

计算所有索引张量的广播统一形状。

**Step 5: 输出形状计算**

根据索引维度是否连续采用不同策略：

| 情况 | 处理策略 |
|------|----------|
| 索引不连续 | 先添加广播形状，然后添加非索引维度 |
| 索引连续 | 在第一个索引维度位置插入广播形状，跳过所有连续索引维度 |

### 8.3 示例说明

**示例1: 索引维度连续**

**输入:**
- `x_shape = (6, 5, 4, 3)`（4维输入张量）
- `sizes = [1, 1, 0, 0]`（前两个维度需要索引）
- `indices_shape1 = (2, 3)`（第一个索引张量）
- `indices_shape2 = (3,)`（第二个索引张量）

**推导:**
1. 广播计算：`indices_shape1 = (2, 3)` 和 `indices_shape2 = (3,)` 广播后得到 `(2, 3)`
2. 维度替换：用广播形状 `(2, 3)` 替换连续的索引维度（第0维和第1维）
3. 保留非索引维度：第2维 `4` 和第3维 `3` 保持不变

**输出:**
- `y_shape = (2, 3, 4, 3)`

**示例2: 索引维度不连续**

**输入:**
- `x_shape = (6, 5, 4, 3)`（4维输入张量）
- `sizes = [1, 0, 1, 0]`（第0维和第2维度需要索引）
- `indices_shape1 = (2,)`（第一个索引张量）
- `indices_shape2 = (2, 4)`（第二个索引张量）

**推导:**
1. 广播计算：`indices_shape1 = (2,)` 和 `indices_shape2 = (2, 4)` 广播后得到 `(2, 4)`
2. 维度组合：先添加广播形状 `(2, 4)`，再添加非索引维度

**输出:**
- `y_shape = (2, 4, 5, 3)`

---

## 7. Elementwise 类算子符号化推导方案

### 8.1 公共特性概述

Elementwise 类算子是指逐元素操作算子，其输出形状与输入形状相同。这类算子共享统一的符号化推导方法 `InferShape4ElementWise`。

### 8.2 Sin 算子

**算子原型：**

```cpp
REG_OP(Sin)
    .INPUT(x, TensorType::UnaryDataType())
    .OUTPUT(y, TensorType::UnaryDataType())
    .OP_END_FACTORY_REG(Sin)
```

| 属性 | 说明 |
|------|------|
| **算子功能** | 计算输入张量的正弦值 |
| **输入** | 单个张量 x |
| **输出** | 单个张量 y，形状与输入相同 |
| **数学公式** | `y = sin(x)` |

### 8.4 MaskedFill 算子

**算子原型：**

```cpp
REG_OP(MaskedFill)
    .INPUT(x, TensorType({DT_FLOAT, DT_BF16, DT_FLOAT16, DT_INT8, DT_INT32, DT_INT64, DT_BOOL}))
    .INPUT(mask, TensorType({DT_BOOL}))
    .INPUT(value, TensorType({DT_FLOAT, DT_BF16, DT_FLOAT16, DT_INT8, DT_INT32, DT_INT64, DT_BOOL}))
    .OUTPUT(y, TensorType({DT_FLOAT, DT_BF16, DT_FLOAT16, DT_INT8, DT_INT32, DT_INT64, DT_BOOL}))
    .OP_END_FACTORY_REG(MaskedFill)
```

| 属性 | 说明 |
|------|------|
| **算子功能** | 根据掩码对张量进行填充 |
| **输入** | `input`（输入张量）、`mask`（掩码张量）、`value`（填充值） |
| **输出** | 单个张量 y，形状与 input 相同 |
| **运算逻辑** | 当 mask 中对应位置为 True 时，用 value 填充；否则保持原值 |

### 9.5 Ceil 算子

**算子原型：**

```cpp
REG_OP(Ceil)
    .INPUT(x, TensorType({FloatingDataType, DT_BF16}))
    .OUTPUT(y, TensorType({FloatingDataType, DT_BF16}))
    .OP_END_FACTORY_REG(Ceil)
```

| 属性 | 说明 |
|------|------|
| **算子功能** | 计算输入张量的上取整值 |
| **输入** | 单个张量 x |
| **输出** | 单个张量 y，形状与输入相同 |
| **数学公式** | `y = ceil(x)`，即大于等于 x 的最小整数 |

### 7.6 示例说明

以 Sin 算子为例：

**输入:**
- `x_shape = (2, 3, 4)`

**输出:**
- `y_shape = (2, 3, 4)` （形状与输入完全相同）

---

## 8. Conv2DV2 算子符号化推导方案

### 8.1 算子概述

**算子原型：**

```cpp
REG_OP(Conv2DV2)
    .INPUT(x, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16, DT_HIFLOAT8}))
    .INPUT(filter, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16, DT_HIFLOAT8}))
    .OPTIONAL_INPUT(bias, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .OPTIONAL_INPUT(offset_w, TensorType({DT_INT8}))
    .OUTPUT(y, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16, DT_HIFLOAT8}))
    .ATTR(strides, ListInt, {1, 1, 1, 1})
    .ATTR(pads, ListInt, {0, 0, 0, 0})
    .ATTR(dilations, ListInt, {1, 1, 1, 1})
    .ATTR(groups, Int, 1)
    .ATTR(pad_mode, String, "EXPLICIT")
    .OP_END_FACTORY_REG(Conv2DV2)
```

| 属性 | 说明 |
|------|------|
| **算子功能** | 二维卷积操作，支持分组卷积、膨胀卷积、多种padding模式 |
| **输入** | `x`（输入特征图）、`filter`（卷积核）、可选`bias`/`offset_w` |
| **输出** | `y`（卷积结果张量） |
| **关键属性** | `strides`、`dilations`、`groups`、`pad_mode`、`pads` |
| **支持格式** | 输入：NCHW、NHWC；卷积核：NCHW、NHWC、HWCN |

**约束条件列表：**

| 约束类型 | 约束表达式 | 说明 |
|----------|------------|------|
| Stride约束 | `strh > 0, strw > 0` | 步长必须为正 |
| Dilation约束 | `dilh > 0, dilw > 0` | 膨胀率必须为正 |
| Groups约束 | `groups > 0` | 分组数必须为正 |
| 分组通道约束 | `oc % groups == 0` | 输出通道必须能被groups整除 |
| Conv2DV2约束 | `ic == kc * groups` | 输入通道必须等于卷积核通道×groups |
| 几何合法性 | `ih_pad >= 0, iw_pad >= 0` | padding后的有效区域必须非负 |

### 8.2 数据结构定义

```cpp
struct Conv2DInputShapes {
  Expression in;   // 批处理维度
  Expression ic;   // 输入通道数
  Expression ih;   // 输入高度
  Expression iw;   // 输入宽度
};

struct Conv2DAttrs {
  Expression strh; // 高度方向步长
  Expression strw; // 宽度方向步长
  Expression dilh; // 高度方向膨胀率
  Expression dilw; // 宽度方向膨胀率
  Expression padt; // 顶部padding
  Expression padb; // 底部padding
  Expression padl; // 左侧padding
  Expression padr; // 右侧padding
};
```

### 8.3 核心推导逻辑

**Step 1: 输入维度解析**

```cpp
// 根据输入格式(NCHW/NHWC)解析逻辑维度
GE_ASSERT_GRAPH_SUCCESS(GetConv2DXShapeDim(context, x_shapes));
GE_ASSERT_GRAPH_SUCCESS(GetConv2DWShapeDim(context, w_shapes));
```

**Step 2: Groups 语义处理**

| 场景 | 处理逻辑 |
|------|----------|
| `groups == 1` 且 `ic/kc != 0` | 隐式推导有效groups: `ex_groups = ic / kc` |
| `groups > 1` | 直接使用指定groups |
| **Conv2DV2额外约束** | `ic == kc * effective_groups` |

**Step 3: Padding 模式处理**

| Padding模式 | 处理策略 |
|-------------|----------|
| `EXPLICIT`/`SPECIFIC` | 使用显式指定的pads |
| `SAME_UPPER`/`SAME_LOWER` | 自动计算padding使输出尺寸等于输入 |
| `SAME`（Legacy） | 兼容历史行为的SAME模式 |
| `VALID` | 不进行padding |

**Step 4: 标准卷积公式**

```
out_height = floor((ih + padt + padb - dilh * (kh - 1) - 1) / strh) + 1
out_width  = floor((iw + padl + padr - dilw * (kw - 1) - 1) / strw) + 1
```

**Step 5: Zero Tensor 处理**

当输入特征图或卷积核的关键维度为0时，进入zero tensor路径：
- 标记输出为zero tensor
- 跳过几何合法性检查
- 执行一致性校验

**Step 6: 输出形状设置**

Conv2DV2有一个输出`y`，形状设置如下：

**y 输出形状**

卷积结果张量，形状为：

| 输入格式 | 输出形状结构 |
|----------|--------------|
| NCHW | `[N, oc, out_height, out_width]` |
| NHWC | `[N, out_height, out_width, oc]` |

其中：
- `out_height = floor((ih + padt + padb - dilh * (kh - 1) - 1) / strh) + 1`
- `out_width = floor((iw + padl + padr - dilw * (kw - 1) - 1) / strw) + 1`
- `oc` 为输出通道数，由卷积核形状决定

### 8.4 示例说明

**输入:**
- `x_shape = (N, C, H, W)` = `(2, 3, 28, 28)`
- `filter_shape = (OC, KC, KH, KW)` = `(16, 3, 3, 3)`
- `strides = [1, 1, 1, 1]`
- `pad_mode = "SAME"`

**推导过程:**
1. 解析输入维度：`in=2, ic=3, ih=28, iw=28`
2. 解析卷积核维度：`oc=16, kc=3, kh=3, kw=3`
3. 处理groups：`groups=1`，推导有效groups=1
4. 计算padding：SAME模式下`padt=1, padb=1, padl=1, padr=1`
5. 应用卷积公式：
   - `oh = floor((28 + 1 + 1 - 1*(3-1) - 1) / 1) + 1 = 28`
   - `ow = floor((28 + 1 + 1 - 1*(3-1) - 1) / 1) + 1 = 28`

**输出:**
- `y_shape = (2, 16, 28, 28)`

---

## 9. Einsum 算子符号化推导方案

### 9.1 算子概述

**算子原型：**

```cpp
REG_OP(Einsum)
    .DYNAMIC_INPUT(x, TensorType({DT_FLOAT16, DT_FLOAT, DT_INT32}))
    .OUTPUT(y, TensorType({DT_FLOAT16, DT_FLOAT, DT_INT32}))
    .REQUIRED_ATTR(equation, String)
    .REQUIRED_ATTR(N, Int)
    .OP_END_FACTORY_REG(Einsum)
```

| 属性 | 说明 |
|------|------|
| **算子功能** | 实现爱因斯坦求和约定，根据equation表达式对输入张量进行收缩运算 |
| **输入** | 多个张量（最多2个） |
| **输出** | 单个张量，形状由equation决定 |
| **关键属性** | `equation`（爱因斯坦求和表达式）、`N`（输入数量） |
| **核心特性** | 支持省略号`...`表示任意数量维度 |

**约束条件列表：**

| 约束类型 | 说明 |
|----------|------|
| 输入数量约束 | 最多支持2个输入张量 |
| Equation合法性 | 表达式格式必须正确 |
| 标签合法性 | 输出标签不能包含输入中未出现的新标签 |
| N匹配约束 | attr N必须与实际输入数量一致 |
| Ellipsis一致性 | 所有输入的省略号维度必须兼容 |

### 9.2 核心数据结构

```cpp
std::map<char, Expression> label_map;      // 标签到维度表达式的映射
std::vector<std::vector<Expression>> ellipsis_inputs;  // 省略号维度集合
```

### 9.3 核心推导逻辑

**Step 1: 属性解析与校验**

```cpp
const auto *equation_ptr = attrs->GetAttrPointer<char>(kEquationIdxEinsum);
const auto *n_ptr = attrs->GetAttrPointer<int64_t>(kNIdxEinsum);
GE_ASSERT_TRUE(input_num <= kInputNumLimitEinsum);  // 最多支持2个输入
GE_ASSERT_TRUE(static_cast<size_t>(*n_ptr) == input_num);  // N与输入数量一致
```

**Step 2: Equation 解析**

```cpp
// equation格式: "input1,input2->output"
// 例如: "ab,bc->ac", "...ab,...bc->...ac"
TrimWhitespace(equation);
CheckEquation(equation, input_num, input_equation_parts, output_equation);
```

**Step 3: 输入标签映射**

| 输入类型 | 处理策略 |
|----------|----------|
| 含省略号 | `MapInputWithEllipsis()` - 分离省略号维度和标签维度 |
| 不含省略号 | `MapInputWithoutEllipsis()` - 直接映射标签到维度 |

**Step 4: Ellipsis 合并**

对所有输入的省略号维度进行合并，确保维度一致性。

**Step 5: 输出形状设置**

Einsum有一个输出`y`，形状根据equation表达式拼装：

**y 输出形状**

根据输出equation中的标签顺序和省略号部分拼装输出形状：

| 情况 | 处理方式 |
|------|----------|
| 含省略号 | 先添加省略号维度，再按标签顺序添加非省略号维度 |
| 不含省略号 | 直接按标签顺序添加所有维度 |

```cpp
if (HasEllipsis(output_equation)) {
    AppendOutputWithEllipsis(output_shape, output_equation, label_map, ellipsis_output);
} else {
    AppendOutputWithoutEllipsis(output_shape, output_equation, label_map);
}
```

### 9.4 示例说明

**示例1: 矩阵乘法**

**输入:**
- `equation = "ab,bc->ac"`
- `input0_shape = (2, 3)`
- `input1_shape = (3, 4)`

**推导过程:**
1. 解析equation：输入`ab`和`bc`，输出`ac`
2. 映射标签：`a=2, b=3, c=4`
3. 输出拼装：按`ac`顺序输出

**输出:**
- `output_shape = (2, 4)`

**示例2: 带省略号的批量矩阵乘法**

**输入:**
- `equation = "...ab,...bc->...ac"`
- `input0_shape = (5, 2, 3)`
- `input1_shape = (5, 3, 4)`

**推导过程:**
1. 解析equation：省略号部分`...`，标签`ab`和`bc`
2. 分离省略号维度：`[5]`
3. 映射标签：`a=2, b=3, c=4`
4. 合并省略号并拼装输出

**输出:**
- `output_shape = (5, 2, 4)`

---

## 10. 测试用例汇总

### 10.1 FlashAttentionScore 算子测试用例

| 测试用例编号 | 测试项 | 测试用例标题 | 重要级别 | 预置条件 | 输入 | 预期结果 |
|--------------|--------|--------------|----------|----------|------|----------|
| TC-FlashAttn-001 | BSH布局 | BSH格式标准注意力 | 高 | input_layout=BSH | query/key/value_shape=(2, 32, 64), head_num=8 | softmax_shape=(2, 8, 32, 8), attention_out_shape=(2, 32, 64) |
| TC-FlashAttn-002 | BSH布局head_num=0 | BSH格式head_num为0 | 中 | input_layout=BSH, head_num=0 | query/key/value_shape=(2, 32, 64) | softmax_shape=(2, 0, 32, 8), attention_out_shape=(2, 32, 0) |
| TC-FlashAttn-003 | SBH布局 | SBH格式注意力 | 中 | input_layout=SBH | query/key/value_shape=(32, 2, 64), head_num=8 | softmax_shape=(2, 8, 32, 8), attention_out_shape=(32, 2, 64) |
| TC-FlashAttn-004 | BSND布局 | BSND格式多头注意力 | 高 | input_layout=BSND | query_shape=(2, 32, 8, 64), key/value_shape=(2, 32, 8, 10) | softmax_shape=(2, 8, 32, 8), attention_out_shape=(2, 32, 8, 10) |
| TC-FlashAttn-005 | BNSD布局 | BNSD格式注意力 | 中 | input_layout=BNSD | query_shape=(2, 8, 32, 64), key/value_shape=(2, 8, 32, 10) | softmax_shape=(2, 8, 32, 8), attention_out_shape=(2, 8, 32, 10) |
| TC-FlashAttn-006 | TND布局 | TND格式Transformer注意力 | 中 | input_layout=TND | query_shape=(32, 8, 64), key/value_shape=(32, 8, 10) | softmax_shape=(32, 8, 8), attention_out_shape=(32, 8, 10) |
| TC-FlashAttn-007 | HIFLOAT8输入 | BSH格式HIFLOAT8数据类型 | 中 | input_layout=BSH, dtype=HIFLOAT8 | query/key/value_shape=(2, 32, 64), head_num=8 | softmax_shape=(2, 8, 32, 1), attention_out_shape=(2, 32, 64) |
| TC-FlashAttn-008 | 无效布局异常 | 无效input_layout异常 | 中 | input_layout=INVALID_LAYOUT | query/key/value_shape=(2, 32, 64), head_num=8 | 返回GRAPH_FAILED |

### 10.2 FusedInferAttentionScore 算子测试用例

| 测试用例编号 | 测试项 | 测试用例标题 | 重要级别 | 预置条件 | 输入 | 预期结果 |
|--------------|--------|--------------|----------|----------|------|----------|
| TC-FusedAttn-001 | BSH布局 | BSH格式标准注意力 | 高 | input_layout=BSH | query/key/value_shape=(batch, seq_len, hidden), num_heads=8 | attention_out_shape=(batch, seq_len, hidden), softmax_lse_shape=(batch, 8, seq_len, 1) |
| TC-FusedAttn-002 | BSND布局 | BSND格式多头注意力 | 高 | input_layout=BSND | query/key_shape=(batch, seq_len, num_heads, head_dim), value_shape=(batch, seq_len, num_heads, head_dim_v), num_heads=8 | attention_out_shape=(batch, seq_len, num_heads, head_dim_v), softmax_lse_shape=(batch, num_heads, seq_len, 1) |
| TC-FusedAttn-003 | BNSD布局 | BNSD格式注意力 | 高 | input_layout=BNSD | query/key_shape=(batch, num_heads, seq_len, head_dim), value_shape=(batch, num_heads, seq_len, head_dim_v), num_heads=8 | attention_out_shape=(batch, num_heads, seq_len, head_dim_v), softmax_lse_shape=(batch, num_heads, seq_len, 1) |
| TC-FusedAttn-004 | TND布局 | TND格式注意力 | 中 | input_layout=TND | query/key_shape=(seq_len, num_heads, head_dim), value_shape=(seq_len, num_heads, head_dim_v), num_heads=8 | attention_out_shape=(seq_len, num_heads, head_dim_v), softmax_lse_shape=(seq_len, num_heads, 1) |
| TC-FusedAttn-005 | NTD布局 | NTD格式注意力 | 中 | input_layout=NTD | query/key_shape=(num_heads, seq_len, head_dim), value_shape=(num_heads, seq_len, head_dim_v), num_heads=8 | attention_out_shape=(num_heads, seq_len, head_dim_v), softmax_lse_shape=(num_heads, seq_len, 1) |
| TC-FusedAttn-006 | NSD布局 | NSD格式注意力 | 中 | input_layout=NSD | query/key_shape=(num_heads, seq_len, head_dim), value_shape=(num_heads, seq_len, head_dim_v), num_heads=8 | attention_out_shape=(num_heads, seq_len, head_dim_v), softmax_lse_shape=(num_heads, seq_len, 1) |
| TC-FusedAttn-007 | GQA模式 | Grouped Query Attention | 高 | num_key_value_heads < num_heads | query/key/value_shape=(batch, seq_len, hidden), num_heads=8, num_key_value_heads=2 | attention_out_shape=(batch, seq_len, 4*hidden), softmax_lse_shape=(batch, 8, seq_len, 1) |
| TC-FusedAttn-008 | 禁用SoftmaxLse | 禁用softmax_lse输出 | 中 | softmax_lse_flag=false | query/key/value_shape=(batch, seq_len, hidden), num_heads=8 | attention_out_shape=(batch, seq_len, hidden), softmax_lse_shape=(0) |
| TC-FusedAttn-009 | PageAttention | Page Attention优化模式 | 高 | block_table输入存在 | query/key/value_shape=(batch, seq_len, hidden), num_heads=8 | attention_out_shape=(batch, seq_len, hidden), softmax_lse_shape=(0) |
| TC-FusedAttn-010 | 混合布局BNSD-BSND | BNSD与BSND混合布局 | 中 | input_layout=BNSD_BSND | query/key_shape=(batch, num_heads, seq_len, head_dim), value_shape=(batch, seq_len, num_heads, head_dim_v), num_heads=8 | attention_out_shape=(batch, seq_len, num_heads, head_dim_v), softmax_lse_shape=(batch, num_heads, seq_len, 1) |
| TC-FusedAttn-011 | 混合布局BSH-BNSD | BSH与BNSD混合布局 | 中 | input_layout=BSH_BNSD | query/key/value_shape=(batch, seq_len, hidden), num_heads=8 | attention_out_shape=(batch, 8, seq_len, hidden/8), softmax_lse_shape=(batch, 8, seq_len, 1) |
| TC-FusedAttn-012 | 混合布局NTD-TND | NTD与TND混合布局 | 中 | input_layout=NTD_TND | query/key_shape=(num_heads, seq_len, head_dim), value_shape=(seq_len, num_heads, head_dim_v), num_heads=8 | attention_out_shape=(seq_len, num_heads, head_dim_v), softmax_lse_shape=(seq_len, num_heads, 1) |
| TC-FusedAttn-013 | 混合布局BSH-NBSD | BSH与NBSD混合布局 | 中 | input_layout=BSH_NBSD | query/key/value_shape=(batch, seq_len, hidden), num_heads=8 | attention_out_shape=(8, batch, seq_len, hidden/8), softmax_lse_shape=(batch, 8, seq_len, 1) |
| TC-FusedAttn-014 | 混合布局BSND-NBSD | BSND与NBSD混合布局 | 中 | input_layout=BSND_NBSD | query/key_shape=(batch, seq_len, num_heads, head_dim), value_shape=(num_heads, batch, seq_len, head_dim_v), num_heads=8 | attention_out_shape=(num_heads, batch, seq_len, head_dim_v), softmax_lse_shape=(batch, num_heads, seq_len, 1) |
| TC-FusedAttn-015 | 无效布局异常 | 无效input_layout异常 | 中 | input_layout=INVALID_LAYOUT | query/key/value_shape=(batch, seq_len, hidden), num_heads=8 | 返回异常 |
| TC-FusedAttn-016 | 查询维度不匹配 | query形状维度与布局不匹配 | 中 | input_layout=BSH, query_shape维度=2 | query_shape=(batch, seq_len), key/value_shape=(batch, seq_len, hidden), num_heads=8 | 返回异常 |
| TC-FusedAttn-017 | 零head数异常 | num_heads=0 | 中 | num_heads=0 | query/key/value_shape=(batch, seq_len, hidden), num_heads=0 | 返回异常 |
| TC-FusedAttn-018 | 值维度不匹配 | value形状维度与query不匹配 | 中 | query_shape维度≠value_shape维度 | query_shape=(batch, seq_len, hidden), value_shape=(batch, seq_len), num_heads=8 | 返回异常 |
| TC-FusedAttn-019 | PageAttention维度异常 | Page Attention中value维度无效 | 中 | PageAttention, value维度无效 | query/key_shape=(batch, seq_len, hidden), value_shape异常, block_table存在 | 返回异常 |

### 10.3 LayerNormV4 算子测试用例

| 测试用例编号 | 测试项 | 测试用例标题 | 重要级别 | 预置条件 | 输入 | 预期结果 |
|--------------|--------|--------------|----------|----------|------|----------|
| TC-LayerNormV4-001 | 标准归一化 | norm_shape为一维张量 | 高 | norm_shape指定最后两维 | x_shape=(2, 4, 6), norm_shape=[4, 6] | y_shape=(2, 4, 6), mean_shape=(2, 1, 1), rstd_shape=(2, 1, 1) |
| TC-LayerNormV4-002 | norm_shape越界异常 | norm_shape长度超过输入维度 | 中 | norm_shape长度 > input_dim_num | x_shape=(2, 4, 6), norm_shape=[2, 4, 6, 2]（长度为4） | 返回PARAM_INVALID |
| TC-LayerNormV4-003 | norm_shape为空异常 | norm_shape为nullptr | 中 | norm_shape未设置 | x_shape=(2, 4, 6), norm_shape=nullptr | 返回UNSUPPORTED |

### 10.3 Index 算子测试用例

| 测试用例编号 | 测试项 | 测试用例标题 | 重要级别 | 预置条件 | 输入 | 预期结果 |
|--------------|--------|--------------|----------|----------|------|----------|
| TC-Index-001 | 无索引 | 无索引张量输出形状不变 | 高 | sizes全为0 | x_shape=(2, 3, 4, 5, 6, 7), sizes=[0, 0, 0, 0, 0, 0] | y_shape=(2, 3, 4, 5, 6, 7) |
| TC-Index-002 | 不连续索引+广播 | 不连续维度索引且需广播 | 高 | sizes指定不连续维度 | x_shape=(2, 3, 4, 5, 6, 7), sizes=[1, 0, 1, 0, 1, 0], indices_shape=[(6,1), (1,7), (6,7)] | y_shape=(6, 7, 3, 5, 7) |
| TC-Index-003 | 连续索引 | 连续维度索引无需广播 | 高 | sizes指定连续维度 | x_shape=(2, 3, 4, 5, 6, 7), sizes=[0, 1, 1, 1, 0, 0], indices_shape=[(6,1), (1,7), (6,7)] | y_shape=(2, 6, 7, 6, 7) |

### 10.4 Elementwise 类算子测试用例

| 测试用例编号 | 测试项 | 测试用例标题 | 重要级别 | 预置条件 | 输入 | 预期结果 |
|--------------|--------|--------------|----------|----------|------|----------|
| TC-Elementwise-001 | Sin运算 | 正弦函数计算 | 高 | Sin算子 | x_shape=(2, 3, 4) | y_shape=(2, 3, 4) |
| TC-Elementwise-002 | MaskedFill运算 | 掩码填充 | 高 | MaskedFill算子 | x_shape=(2, 3, 4), mask_shape=(2, 3, 4), value_shape=(1,) | y_shape=(2, 3, 4) |
| TC-Elementwise-003 | Ceil运算 | 上取整计算 | 高 | Ceil算子 | x_shape=(2, 3, 4) | y_shape=(2, 3, 4) |

### 10.5 Conv2DV2 算子测试用例

| 测试用例编号 | 测试项 | 测试用例标题 | 重要级别 | 预置条件 | 输入 | 预期结果 |
|--------------|--------|--------------|----------|----------|------|----------|
| TC-Conv2DV2-001 | SPECIFIC模式 | SPECIFIC填充模式 | 高 | pad_mode=SPECIFIC | x_shape=(3, 28, 28, 3), filter_shape=(3, 3, 3, 16), strides=(1,1,1,1), pads=(0,0,0,0) | 形状推导成功 |
| TC-Conv2DV2-002 | SAME_LOWER模式 | SAME_LOWER填充模式 | 高 | pad_mode=SAME_LOWER | x_shape=(3, 28, 28, 3), filter_shape=(3, 3, 3, 16), strides=(1,1,1,1) | 形状推导成功 |
| TC-Conv2DV2-003 | 无效模式异常 | 无效pad_mode异常 | 中 | pad_mode=AABB（无效） | x_shape=(3, 28, 28, 3), filter_shape=(3, 3, 3, 16) | 返回PARAM_INVALID |

### 10.6 Einsum 算子测试用例

| 测试用例编号 | 测试项 | 测试用例标题 | 重要级别 | 预置条件 | 输入 | 预期结果 |
|--------------|--------|--------------|----------|----------|------|----------|
| TC-Einsum-001 | 矩阵乘法 | 标准矩阵乘法ab,bc->ac | 高 | 两个2D张量输入 | equation="ab,bc->ac", input0_shape=(2,3), input1_shape=(3,4) | y_shape=(2,4) |
| TC-Einsum-002 | 省略号批量乘法 | 带省略号的批量矩阵乘法 | 高 | 输入张量含批量维度 | equation="...ab,...bc->...ac", input0_shape=(2,3,4), input1_shape=(2,4,5) | y_shape=(2,3,5) |
| TC-Einsum-003 | 输出标签异常 | 输出标签包含未出现标签 | 中 | equation输出部分含新标签 | equation="ab,bc->ad", input0_shape=(2,3), input1_shape=(3,4) | 返回PARAM_INVALID |
| TC-Einsum-004 | 省略号缺失异常 | 输入含省略号输出缺失 | 中 | 输入有省略号输出无 | equation="...ab,...bc->ac", input0_shape=(2,3,4), input1_shape=(2,4,5) | 返回PARAM_INVALID |
| TC-Einsum-005 | 维度不匹配异常 | 收缩维度大小不匹配 | 中 | 相同标签维度不一致 | equation="ab,bc->ac", input0_shape=(2,3), input1_shape=(6,4) | 返回PARAM_INVALID |
| TC-Einsum-006 | N不匹配异常 | attr N与实际输入数不一致 | 中 | N=1但实际输入2个 | equation="ab,bc->ac", N=1, input0_shape=(2,3), input1_shape=(3,4) | 返回PARAM_INVALID |