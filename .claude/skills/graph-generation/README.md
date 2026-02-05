# graph-generation

生成 share_graph 构图函数。

## 功能

- 生成内层 ASC graph builder 函数（CreateXXXAscGraph）
- 生成外层 fused graph wrapper 函数（XXXFusedGraph）
- 在 share_graph.h 中添加函数声明
- 在 share_graph.cc 中添加函数实现
- 支持一元、二元、操作链和标量广播模式

## 使用方法

```bash
/graph-generation <operations> <inputs> <dtype> <case_name> [options]
```

### 参数

| 参数 | 类型 | 必需 | 说明 |
|------|------|------|------|
| `operations` | list | 是 | 操作序列（逗号分隔） |
| `inputs` | int | 是 | 输入数量（1 或 2） |
| `dtype` | enum | 是 | 数据类型 |
| `case_name` | string | 是 | 用例名（小写+下划线） |

### 选项

| 选项 | 说明 | 默认值 |
|------|------|--------|
| `--scalars VALS` | 标量值（逗号分隔） | - |
| `--dims N` | 维度数量 | 3 |
| `--version V` | 版本（v1/v2） | v2 |

### 示例

```bash
# 简单一元操作
/graph-generation Sqrt 1 DT_FLOAT sqrt_float

# 简单二元操作
/graph-generation Add 2 DT_FLOAT add_float

# 操作链
/graph-generation Add,Abs 2 DT_FLOAT add_abs_float

# 标量广播
/graph-generation Add 1 DT_FLOAT add_scalar_float --scalars 1.0

# 多个标量
/graph-generation Mul 1 DT_INT8 mul_scalar_int8 --scalars 2.0,3.0

# 自定义维度
/graph-generation Sqrt 1 DT_FLOAT sqrt_4d --dims 4
```

## 工作流程

### 准备阶段

1. **解析输入**
   - 验证 operations 是否支持
   - 确定操作类型（一元/二元/链式/标量广播）
   - 生成函数名：`{CaseName}FusedGraph` 和 `Create{CaseName}AscGraph`

2. **检查函数名冲突**
   - 使用 Grep 在 share_graph_impl 中搜索
   - 如冲突，添加 `_1`, `_2` 等后缀

### 生成阶段

1. **生成内层函数** (CreateXXXAscGraph)
   - 使用模板 `reference/templates/asc_graph_template.md`
   - 根据 operations 生成操作链代码
   - 处理 scalars（如果有）

2. **生成外层函数** (XXXFusedGraph)
   - 使用模板 `reference/templates/fused_graph_template.md`
   - 创建 data 节点、AscGraph 节点、NetOutput 节点
   - 连接边

3. **添加到文件**
   - 在 share_graph_h 中添加函数声明
   - 在 share_graph_impl 中添加函数实现

### 大文件处理

share_graph_impl 是超大文件（7000+行），必须遵守：
- 使用 Grep 查找，不使用无限制 Read
- 必要时使用 offset/limit 精确读取
- 使用 Edit 精确匹配插入

## 操作模式

### 一元操作

```
data(x) → Load → Sqrt → Store → output
```

### 二元操作

```
data(x1) → Load ──┐
                   → Add → Store → output
data(x2) → Load ──┘
```

### 操作链

```
data(x1) → Load ──┐
                   → Add → Abs → Store → output
data(x2) → Load ──┘
```

### 标量广播

```
data(x) → Load ──┐
                 → Add → Store → output
scalar(1.0) ─────┘
```

## 输出

### share_graph.h

```cpp
ge::ComputeGraphPtr {FunctionName}FusedGraph(size_t dims_size);
```

### share_graph.cc

- 内层函数：~30-40 行
- 外层函数：~20-30 行
- 总计：~50-70 行

## 依赖文件

- `../shared_resources/path.json` - 路径配置
- `../shared_resources/dtype.md` - 数据类型定义
- `../shared_resources/graph_pattern_summary.md` - 图模式总结
- `reference/templates/asc_graph_template.md` - 内层函数模板
- `reference/templates/fused_graph_template.md` - 外层函数模板