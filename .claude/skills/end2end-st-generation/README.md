# end2end-st-generation

生成端到端系统测试（ST）用例文件。

## 功能

- 创建测试目录结构
- 生成 CMakeLists.txt、backend generator、expect kernel 文件
- 可选生成构图函数
- 处理期望值计算
- 更新父目录 CMakeLists.txt

## 使用方法

```bash
/end2end-st-generation <case_name> <dtype> [inputs] [operations] [options]
```

### 模式

**模式 1: 完整生成（构图函数 + 测试文件）**
```bash
/end2end-st-generation add_abs_float DT_FLOAT 2 Add,Abs
```

**模式 2: 仅生成测试文件（构图函数已存在）**
```bash
/end2end-st-generation add_abs_float DT_FLOAT --no-graph
```

### 参数

| 参数 | 类型 | 必需 | 说明 |
|------|------|------|------|
| `case_name` | string | 是 | 用例名（小写+下划线） |
| `dtype` | enum | 是 | 数据类型 |
| `inputs` | int | 模式1 | 输入数量（1 或 2） |
| `operations` | list | 模式1 | 操作列表（逗号分隔） |
| `graph_function` | string | 模式2 | 已存在的构图函数名 |

### 选项

| 选项 | 说明 | 默认值 |
|------|------|--------|
| `--no-graph` | 跳过构图函数生成 | - |
| `--dims N` | 维度数量 | 3 |
| `--version V` | 版本（v1/v2） | v2 |

### 示例

```bash
# 完整生成
/end2end-st-generation add_abs_float DT_FLOAT 2 Add,Abs

# 仅测试文件
/end2end-st-generation add_abs_float DT_FLOAT --no-graph

# 自定义维度
/end2end-st-generation sqrt_int8 DT_INT8 1 Sqrt --dims 4

# 指定版本
/end2end-st-generation add_bf16 DT_BF16 2 Add --version v1
```

## 工作流程

### 如果 `--no-graph` 未设置

1. 调用 `/graph-generation` 生成构图函数
2. 等待构图函数完成

### 固定流程

1. **创建目录** - `{backend_e2e_dir}/{case_name}_test/`
2. **生成 CMakeLists.txt** - 使用模板 `reference/templates/CMakeLists_template.md`
3. **生成 backend generator** - 使用模板 `reference/templates/backend_generator_template.md`
4. **生成 expect kernel** - 使用模板 `reference/templates/expect_kernel_template.md`
5. **确认期望值计算** - 询问用户计算方式
6. **更新父 CMakeLists** - 添加 `add_subdirectory({case_name}_test)`
7. **添加到 Git** - `git add` 所有新文件

## 输出结构

```
{backend_e2e_dir}/{case_name}_test/
├── CMakeLists.txt
├── {case_name}_backend_generator.cpp
└── test_e2e_{case_name}_expect_kernel.cpp
```

### 期望值计算

Skill 根据 operations 自动推断计算方式：

```yaml
operations: ["Add", "Abs"]
# → 期望值: std::abs(input1 + input2)

operations: ["Sqrt"]
# → 期望值: std::sqrt(input)
```

用户可以：
1. 确认自动推断的计算方式
2. 从标准库函数中选择
3. 提供自定义计算公式

## 依赖文件

- `../shared_resources/path.json` - 路径配置
- `../shared_resources/dtype.md` - 数据类型定义
- `reference/templates/CMakeLists_template.md` - CMakeLists 模板
- `reference/templates/backend_generator_template.md` - Backend Generator 模板
- `reference/templates/expect_kernel_template.md` - Expect Kernel 模板

## 相关文档
- [graph-generation skill](../graph-generation/README.md) - 构图函数生成