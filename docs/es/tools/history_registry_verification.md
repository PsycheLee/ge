# 历史原型库功能验证指南

本文档指导如何对历史原型库相关功能进行验证，包括：

1. **历史原型库生成模式**：通过 `add_es_library`（`GE_ES_EXTRACT_HISTORY=ON`）或 `gen_esb --extract_history` 生成 JSON 结构化数据
2. **代码生成模式（含历史原型库）**：通过 `add_es_library`（`GE_ES_HISTORY_REGISTRY` 指定历史原型库路径）生成带历史兼容重载信息的 C++ API
3. **端到端打通**：先生成历史原型数据，再用历史数据驱动代码生成
4. **正常代码生成验证**:无历史原型库，兜底行为
5. **验证历史变化触发重载**:验证当历史版本原型与当前版本原型存在差异时，代码生成模式能正确生成多版本重载接口
---

## 1. 环境准备

### 1.1 前置依赖

- 已安装 CANN toolkit 包及 ops 包，配置环境变量：
  ```bash
  source ${ASCEND_HOME_PATH}/set_env.sh
  ```

## 2. 模式一：历史原型库生成模式验证

### 2.1 功能说明

历史原型库生成模式（`--extract_history`）从已安装的算子原型库（`.so`）中提取 IR 原型，并输出以下结构化 JSON 文件：

```
<output_dir>/
├── index.json                          # 版本索引
└── registry/
    └── <release_version>/
        ├── metadata.json               # 版本元信息
        └── operators.json              # 算子原型数据
```

### 2.2 通过 generate_es_package 函数验证

#### 引入函数

通过 `find_package` 加载：

```cmake
list(APPEND CMAKE_MODULE_PATH "${ASCEND_HOME_PATH}/include/ge/cmake")
find_package(GenerateEsPackage REQUIRED)
```
**生成历史原型库模式用例**：
```
set(GE_ES_EXTRACT_HISTORY ON)
set(GE_ES_RELEASE_VERSION "8.0.RC1")

add_es_library(
        ES_LINKABLE_AND_ALL_TARGET es_history_test
        OPP_PROTO_TARGET  opgraph_history
        OUTPUT_PATH       ${CMAKE_BINARY_DIR}/output
)
```

**预期产物**（位于 `${CMAKE_BINARY_DIR}/output/`）：

```
${CMAKE_BINARY_DIR}/output/
├── index.json                              # 版本索引（历史原型库）
├── registry/
│   └── 8.0.RC1/
│       ├── metadata.json                   # 版本元信息
│       └── operators.json                  # 算子原型数据
├── include/
│   └── es_history_test/
│       ├── es_history_test_ops.h           # C++ 聚合头文件
│       └── es_history_test_ops_c.h         # C 聚合头文件
└── lib64/
    └── libes_history_test.so               # ES 动态库
```

**验证内容**：

```bash
# 检查文件存在
ls build/output/index.json
ls build/output/registry/8.0.RC1/metadata.json
ls build/output/registry/8.0.RC1/operators.json

# 检查 index.json 格式
cat build/output/index.json
# 预期输出（示例）：
# {"releases":[{"release_date":"2026-xx-xx","release_version":"8.0.RC1"}],"version":"1.0.0"}

# 检查 metadata.json
cat build/output/registry/8.0.RC1/metadata.json
# 预期包含：{"release_version":"8.0.RC1", ...}

检查 operators.json 包含算子数据
```


## 3. 模式二：代码生成模式（含历史原型库）验证

### 3.1 功能说明

在代码生成模式中设置 `GE_ES_HISTORY_REGISTRY`，`add_es_library` 会向 gen_esb 传入 `--history_registry`，gen_esb 读取历史原型数据并生成带历史兼容重载信息的 C++ API 代码。

### 3.2 前置条件

历史原型库数据随 ops 包安装，以math为例默认位于：

```
${ASCEND_HOME_PATH}/include/es/math_history_registry/
├── index.json
└── registry/
    └── <release_version>/
        ├── metadata.json
        └── operators.json
```

### 3.3 通过 generate_es_package 函数验证

在 CMakeLists.txt 中硬编码 `GE_ES_HISTORY_REGISTRY` 和 `GE_ES_RELEASE_VERSION`（均为可选，有历史原型库数据时设置），不设置 `GE_ES_EXTRACT_HISTORY`，即为代码生成模式。

> **注意**：`GE_ES_EXTRACT_HISTORY` 与 `GE_ES_HISTORY_REGISTRY` 不能同时启用，二者对应不同模式。

**CMakeLists.txt 关键配置**：

```cmake
set(GE_ES_HISTORY_REGISTRY "${ASCEND_HOME_PATH}/include/es/math_history_registry/")
set(GE_ES_RELEASE_VERSION "8.0.RC1")

add_es_library(
        ES_LINKABLE_AND_ALL_TARGET es_history_test
        OPP_PROTO_TARGET  opgraph_history
        OUTPUT_PATH       ${CMAKE_BINARY_DIR}/output
)
```

**预期产物**（位于 `${CMAKE_BINARY_DIR}/output`）：

```
${CMAKE_BINARY_DIR}/output
├── include/
│   └── es_history_test/
│       ├── es_history_test_ops.h
│       └── es_<OpName>.h ...
└── lib64/
    └── libes_history_test.so
```

**验证内容**：

```bash
# 确认头文件中包含历史版本相关的重载签名
grep -r "8.0.RC1\|history\|overload" ${CMAKE_BINARY_DIR}/output/include/ | head -10
```

---

## 4. 端到端打通验证

### 4.1 流程说明

根据设计文档，商发构建时的完整流程如下：

```
Step 1（代码生成模式）：
  消费已有历史原型库（前序版本归档的 JSON 数据）
  → 生成带历史兼容重载签名的 C++ ES API

Step 2（完整商发模式，打通验证）：
  同时执行：
    - 消费已有历史原型库 → 生成带重载的 C++ ES API（同 Step 1）
    - 提取当前版本原型 → 归档为下一个版本使用的历史原型数据
  即：GE_ES_HISTORY_REGISTRY + GE_ES_EXTRACT_HISTORY=ON + GE_ES_RELEASE_VERSION 同时生效
```


### 4.2 操作步骤

**Step 1：先验证代码生成模式（使用 ops 包中现有历史数据）**

CMakeLists.txt 配置：

```cmake
set(GE_ES_HISTORY_REGISTRY "${ASCEND_HOME_PATH}/include/es/math_history_registry")
set(GE_ES_RELEASE_VERSION "8.0.RC1")

add_es_library(
        ES_LINKABLE_AND_ALL_TARGET es_history_test
        OPP_PROTO_TARGET  opgraph_history
        OUTPUT_PATH       ${CMAKE_BINARY_DIR}/output
)
```


**Step 2：完整商发模式（代码生成 + 同时归档历史原型，打通验证）**

CMakeLists.txt 配置（在 Step 1 基础上追加 `GE_ES_EXTRACT_HISTORY=ON`）：

```cmake
set(GE_ES_HISTORY_REGISTRY "${ASCEND_HOME_PATH}/include/es/math_history_registry")
set(GE_ES_RELEASE_VERSION "8.0.RC1")

add_es_library(
        ES_LINKABLE_AND_ALL_TARGET es_history_test
        OPP_PROTO_TARGET  opgraph_history
        OUTPUT_PATH       ${CMAKE_BINARY_DIR}/output
)

set(GE_ES_EXTRACT_HISTORY ON)   # 同时归档当前版本历史数据

add_es_library(
        ES_LINKABLE_AND_ALL_TARGET es_history_test
        OPP_PROTO_TARGET  opgraph_history
        OUTPUT_PATH       ${CMAKE_BINARY_DIR}/output
)
```


### 4.3 预期结果

| 阶段 | 预期产物 | 说明 |
|------|---------|------|
| Step 1 | `${CMAKE_BINARY_DIR}/output/include/es_history_test/es_history_test_ops.h` | C++ API，含历史兼容重载签名 |
| Step 1 | `${CMAKE_BINARY_DIR}/output/lib64/libes_history_test.so` | 动态库 |
| Step 2 | 同 Step 1 的 C++ 产物 | 同时生成，含重载 |
| Step 2 | `${CMAKE_BINARY_DIR}/output/index.json` | 当前版本历史原型版本索引 |
| Step 2 | `${CMAKE_BINARY_DIR}/output/registry/8.0.RC1/metadata.json` | 当前版本元信息 |
| Step 2 | `${CMAKE_BINARY_DIR}/output/registry/8.0.RC1/operators.json` | 当前版本算子原型数据 |

---

## 5. 正常代码生成验证（无历史原型库，兜底行为）

### 5.1 功能说明

当工程组未定义任何历史原型库相关的 cmake 变量（`GE_ES_EXTRACT_HISTORY`、`GE_ES_HISTORY_REGISTRY`、`GE_ES_RELEASE_VERSION` 均未设置）时，`generate_es_package` 函数应兜底为**标准代码生成行为**：直接从当前原型 `.so` 生成 C++ ES API，不生成历史 JSON 数据，不涉及历史重载。
gen_esb 不会因变量缺失而报错退出。

### 5.2 通过 generate_es_package 函数验证

```cmake
# set(GE_ES_EXTRACT_HISTORY ON)       ← 注释状态
# set(GE_ES_RELEASE_VERSION "8.0.RC1") ← 注释状态

add_es_library(
        ES_LINKABLE_AND_ALL_TARGET es_history_test
        OPP_PROTO_TARGET  opgraph_history
        OUTPUT_PATH       ${CMAKE_BINARY_DIR}/output
)
```
**预期产物**：仅有标准 ES 库产物，无 JSON 文件：

```
${CMAKE_BINARY_DIR}/output/
├── include/
│   └── es_history_test/
│       ├── es_history_test_ops.h       # C++ 聚合头文件（当前版本签名，无历史重载）
│       └── es_history_test_ops_c.h
└── lib64/
    └── libes_history_test.so
```

## 6. 验证历史变化触发重载

### 6.1 目标

验证当历史版本原型与当前版本原型存在差异（例如新增了可选输入或可选属性）时，代码生成模式（`GE_ES_HISTORY_REGISTRY`）能正确生成多版本重载接口。

### 6.2 方案 ：旧版 opp 包 + 当前 opp 包（还原真实场景）

**原理**：使用一个较早版本的 opp 包（与当前算子原型存在差异，如果没有老版本opp包，可以手动给算子原型增加一个可选参数）提取历史 JSON，再用当前 opp 包的原型 `.so` 做代码生成，真实复现商发版本间的算子变更触发重载的场景。

**步骤**：

**Step 1：用旧版 opp 包提取历史原型 JSON**

切换到旧版 opp 包环境`source ${OLD_ASCEND_HOME}/set_env.sh`：

```cmake
set(GE_ES_EXTRACT_HISTORY ON)
set(GE_ES_RELEASE_VERSION "8.0.0")  # 旧版本号

add_es_library(
        ES_LINKABLE_AND_ALL_TARGET es_history_test
        OPP_PROTO_TARGET  opgraph_history
        OUTPUT_PATH       ${CMAKE_BINARY_DIR}/output
)
```
产物：${CMAKE_BINARY_DIR}/output/registry/8.0.0/operators.json 等 JSON 文件

**Step 2：切换回当前 opp 包，以旧版 JSON 为历史原型库做代码生成**

恢复当前 opp 包环境`source ${ASCEND_HOME_PATH}/set_env.sh`，在 `CMakeLists.txt` 中改为代码生成模式并指定历史原型库：
```cmake
set(GE_ES_HISTORY_REGISTRY "/tmp/old_history")
set(GE_ES_RELEASE_VERSION "9.0.RC1")  # 当前版本

add_es_library(
        ES_LINKABLE_AND_ALL_TARGET es_history_test
        OPP_PROTO_TARGET  opgraph_history
        OUTPUT_PATH       ${CMAKE_BINARY_DIR}/output
)
```
**Step 3：确认重载签名已生成**

```bash
grep -r "8.0.0\|history\|overload" ${CMAKE_BINARY_DIR}/output/include/es_history_test/*.h | head -10
# 在两个版本间有差异的算子头文件中应出现多版本重载签名
```

**适用场景**：适合在联调环境中验证跨版本真实演进的重载生成效果，与实际商发流程最接近。