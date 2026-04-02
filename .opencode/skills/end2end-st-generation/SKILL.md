---
name: end2end-st-generation
description: 为 GE 算子生成完整的端到端系统测试（ST）用例。创建包含 CMakeLists.txt、后端生成器和期望内核文件的测试目录。支持完整生成模式（包含图函数）和仅测试模式。
argument-hint: <case_name> <dtype> [inputs] [operations]
allowed-tools: Read, Write, Edit, Grep, Glob, Bash, AskUserQuestion, Task
model: sonnet
---

你正在为 GE 算子生成端到端系统测试用例。这将创建一个包含所有必要文件的完整测试目录结构。

## 配置说明

- `config.json`：项目根目录（绝对路径或为空时自动检测）
- `shared_resources/path.json`：相对路径配置

## 输入参数

从用户输入中解析参数：

**模式 1：完整生成（包含图函数）**
- `$0`（必需）：用例名称（例如 "add_abs_float"）
- `$1`（必需）：数据类型（例如 "DT_FLOAT"）
- `$2`（必需）：输入数量（1 或 2）
- `$3`（必需）：操作列表（逗号分隔，例如 "Add,Abs"）

**模式 2：仅测试生成（图函数已存在）**
- `$0`（必需）：用例名称
- `$1`（必需）：数据类型
- `$2`（可选）：图函数名称
- 标志：`--no-graph` 跳过图生成

**通用可选参数：**
- `--dims N`：维度数量（默认：3）
- `--version V`：版本 "v1" 或 "v2"（默认："v2"）

## 工作流程

### 步骤 1：解析和验证输入

根据提供的参数确定生成模式。
如果缺少必需参数，使用 `AskUserQuestion` 收集它们。

### 步骤 2：加载配置

读取 `../shared_resources/path.json` 获取：
- `backend_e2e_dir`：e2e 测试用例的根目录

参考文档：
- [数据类型](../shared_resources/dtype.md)

### 步骤 3：生成图函数（如果需要）

如果未设置 `--no-graph` 且提供了操作：

1. 使用 `Task` 工具启动 general-purpose 子 agent 执行图生成：
   ```
   Task(
     subagent_type: "general-purpose",
     prompt: "请执行 graph-generation skill 生成 share_graph 函数。

参数：
- operations: {operations}
- inputs: {inputs}
- dtype: {dtype}
- case_name: {case_name}
- dims: {dims}

请完成以下任务：
1. 生成内层 ASC 图函数 Create{CaseName}AscGraph
2. 生成外层融合图函数 {CaseName}FusedGraph
3. 在 share_graph.h 中添加函数声明
4. 在 share_graph.cc 中添加函数实现

确保：
- 函数名不冲突（如有冲突添加后缀 _1, _2 等）
- 正确处理 namespace 闭合
- 保留原有代码结构"
   )
   ```

2. 等待子 agent 完成并验证：
   - 检查 share_graph.h 中是否添加了声明
   - 检查 share_graph.cc 中是否添加了实现
   - 如果失败，停止工作流程并报告错误

### 步骤 4：创建测试目录结构

```bash
{backend_e2e_dir}/{case_name}_test/
├── CMakeLists.txt
├── {case_name}_backend_generator.cpp
└── test_e2e_{case_name}_expect_kernel.cpp
```

### 步骤 5：生成 CMakeLists.txt

使用模板：`reference/templates/CMakeLists_template.md`

替换占位符：
- `{case_name}`：测试用例名称
- `{dtype}`：数据类型

### 步骤 6：生成后端生成器

使用模板：`reference/templates/backend_generator_template.md`

替换占位符：
- `{case_name}`：测试用例名称
- `{dtype}`：数据类型
- `{graph_function}`：图函数名称
- `{dims}`：维度数量

### 步骤 7：生成期望内核

使用模板：`reference/templates/expect_kernel_template.md`

替换占位符：
- `{case_name}`：测试用例名称
- `{dtype}`：数据类型
- `{dims}`：维度数量

### 步骤 8：确定期望值计算

从操作中自动推断期望值计算公式：

- 从操作中提取 ASCIR 名称
- 映射到 C++ 标准数学函数（std::abs、std::sqrt 等）
- 例如：`Add` + `Abs` 操作 → `std::abs(input1 + input2)`

**注意**：生成的期望值计算需要在 `test_e2e_{case_name}_expect_kernel.cpp` 中根据实际需求调整

### 步骤 9：更新父 CMakeLists

使用 `Edit` 修改 `{backend_e2e_dir}/CMakeLists.txt`：
添加：`add_subdirectory({case_name}_test)`

### 步骤 10：添加文件到 git

使用 `Bash` 执行：
```bash
git add {backend_e2e_dir}/{case_name}_test/
```

### 步骤 11：添加ST到run_test.sh

根据 `version` 参数，将测试目标添加到测试脚本中：

1. **确定测试脚本路径**：`{project_root}/scripts/test/run_autofuse_test.sh`

2. **根据版本添加到 build_backend() 函数**：

   测试目标命名规则：`{case_name}_test_e2e[{version_suffix}]`
   - `version = "v1"`：无后缀，例如 `add_abs_test_e2e`
   - `version = "v2"`：后缀 `_v2`，例如 `add_abs_test_e2e_v2`

   **V1 测试**（第 652-682 行）：
   ```bash
   # 添加到基础 MAKE_TARGET_LIST
   MAKE_TARGET_LIST="add_abs_test_e2e \
                     ...
                     {case_name}_test_e2e"
   ```

   **V2 测试**（第 684-753 行）：
   ```bash
   if [[ "X$RUN_V35_TESTS" = "Xon" ]]; then
     MAKE_TARGET_LIST="${MAKE_TARGET_LIST} \
                       ...
                       {case_name}_test_e2e_v2"
   fi
   ```

3. **使用 Edit 工具修改脚本**：
   - 找到 `build_backend()` 函数
   - 根据 version 在对应位置添加测试目标
   - 保持与现有测试目标相同的格式和缩进

4. **验证添加**：
   - 确保测试目标名称符合命名规范
   - 确保添加到了正确的版本分支
   - 检查语法是否正确（引号、反斜杠等）

## 参考文档

- [数据类型](../shared_resources/dtype.md)
- [图模式](../shared_resources/graph_pattern_summary.md)

## 模板

所有模板都在 `reference/templates/` 中：
- `CMakeLists_template.md`：测试 CMakeLists 结构
- `backend_generator_template.md`：后端生成器实现
- `expect_kernel_template.md`：期望内核验证

## 调用示例

**完整生成：**
```bash
/end2end-st-generation add_abs_float DT_FLOAT 2 Add,Abs --dims 3
```

**仅测试模式：**
```bash
/end2end-st-generation add_abs_float DT_FLOAT --no-graph
```

**自定义维度和版本：**
```bash
/end2end-st-generation sqrt_int8 DT_INT8 1 Sqrt --dims 4 --version v1
```

## 输出摘要

该 skill 生成：
1. 包含 3 个文件的测试目录
2. 图函数（如果不使用 --no-graph）
3. 更新的父 CMakeLists.txt
4. 已暂存到 git 的文件

## 输出检查项

完成所有文件生成后，执行以下步骤：

1. **定位expect计算逻辑**：
   - 读取 `{backend_e2e_dir}/{case_name}_test/test_e2e_{case_name}_expect_kernel.cpp`
   - 使用 `Grep` 搜索模式：`expect[i] =`
   - 在该循环中定位 `expect[i]` 赋值语句
 
2. **告知用户**：

---
**⚠️ 请检查上方 `expect` 计算逻辑是否符合测试需求。**

**文件路径**：`{backend_e2e_dir}/{case_name}_test/test_e2e_{case_name}_expect_kernel.cpp`

如需调整，手动修改该文件中 `for` 循环内的 `expect[i] = ...` 计算公式。

---