# 历史原型库功能验证指南

本文档指导如何对历史原型库相关功能进行验证，包括：

- [x] **历史原型库生成模式**：通过 `add_es_library`（`GE_ES_EXTRACT_HISTORY=ON`）生成 JSON 结构化数据
- [x] **代码生成模式（含历史原型库）**：通过 `add_es_library`（`GE_ES_HISTORY_REGISTRY` 指定历史原型库路径）生成带历史兼容重载信息的 C++ API
- [x] **端到端打通**：基线验证 → 代码生成含重载 → 完整商发模式，并验证向前兼容性
- [x] **验证历史变化触发重载**：验证当历史版本原型与当前版本原型存在差异时，代码生成模式能正确生成多版本重载接口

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

> **注意**：仅设置 `GE_ES_HISTORY_REGISTRY`（不设置 `GE_ES_EXTRACT_HISTORY`）为纯代码生成模式；同时设置两者则进入完整商发模式（参见第 4 节），函数内部自动处理，调用方无需额外操作。


```cmake
set(GE_ES_HISTORY_REGISTRY "$ENV{ASCEND_HOME_PATH}/include/es/math_history_registry/")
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

商发构建时的完整流程如下：

```
Step 1（代码生成模式）：
  消费已有历史原型库（前序版本归档的 JSON 数据）
  → 生成带历史兼容重载签名的 C++ ES API

Step 2（完整商发模式）：
  同时设置 GE_ES_HISTORY_REGISTRY + GE_ES_EXTRACT_HISTORY=ON + GE_ES_RELEASE_VERSION，
  单次 add_es_library 调用即可，函数内部自动串行执行两次 gen_esb：
    - gen_esb 调用1（代码生成）：消费已有历史原型库 → 生成带重载的 C++ ES API
    - gen_esb 调用2（归档&合并）：提取当前版本原型 + 合并已有历史 JSON → 完整历史原型库
```

> **设计理念**：调用 `add_es_library` 的地方（ops 组件）无需感知内部是一次还是两次 gen_esb 调用，
> 完整商发模式完全由工程层通过 CMake 变量控制，由函数内部自动完成两步操作。


### 4.2 操作步骤

**Step 0：基线验证（不启用历史变量，确认标准生成无重载）**

不设置任何历史原型库相关变量，运行代码生成，确认 cmake 函数兜底行为正常、产物无重载签名，且不报错退出。
```cmake
# GE_ES_EXTRACT_HISTORY、GE_ES_HISTORY_REGISTRY、GE_ES_RELEASE_VERSION 均不设置

add_es_library(
        ES_LINKABLE_AND_ALL_TARGET es_history_test
        OPP_PROTO_TARGET  opgraph_history
        OUTPUT_PATH       ${CMAKE_BINARY_DIR}/output
)
```

---

**Step 1：验证代码生成模式（使用 ops 包中现有历史数据，生成含重载的 C++ API）**

CMakeLists.txt 配置（仅设置 `GE_ES_HISTORY_REGISTRY`，不设置 `GE_ES_EXTRACT_HISTORY`）：

```cmake
set(GE_ES_HISTORY_REGISTRY "${ASCEND_HOME_PATH}/include/es/math_history_registry")
set(GE_ES_RELEASE_VERSION "8.0.RC1")

add_es_library(
        ES_LINKABLE_AND_ALL_TARGET es_history_test
        OPP_PROTO_TARGET  opgraph_history
        OUTPUT_PATH       ${CMAKE_BINARY_DIR}/output
)
```

---

**Step 2：完整商发模式（单次调用，函数内部自动完成代码生成 + 归档&合并）**

CMakeLists.txt 配置（在 Step 1 基础上同时追加 `GE_ES_EXTRACT_HISTORY=ON`、`GE_ES_HISTORY_VERSION` 及归档元信息）：

```cmake
# 同时设置 GE_ES_HISTORY_REGISTRY + GE_ES_EXTRACT_HISTORY = 完整商发模式
# add_es_library 内部自动串行执行两次 gen_esb，调用方无需额外处理：
#   gen_esb 调用1（代码生成）：以 GE_ES_HISTORY_VERSION 在历史库查找旧版本快照 → 对比当前原型 → 生成带重载 C++ API
#   gen_esb 调用2（归档&合并）：先复制旧历史库到 OUTPUT_PATH，再追加 GE_ES_RELEASE_VERSION 当前版本原型
set(GE_ES_HISTORY_REGISTRY "${ASCEND_HOME_PATH}/include/es/math_history_registry")
set(GE_ES_EXTRACT_HISTORY  ON)
set(GE_ES_HISTORY_VERSION  "8.0.RC1")    # 历史库中已有的旧版本号（供代码生成步骤查找快照）
set(GE_ES_RELEASE_VERSION  "8.0.RC2")    # 当前要归档的新版本号（供归档步骤写入）
set(GE_ES_RELEASE_DATE     "2026-02-28") # 可选
set(GE_ES_BRANCH_NAME      "master")     # 可选

add_es_library(
        ES_LINKABLE_AND_ALL_TARGET es_history_test
        OPP_PROTO_TARGET  opgraph_history
        OUTPUT_PATH       ${CMAKE_BINARY_DIR}/output
)
```


### 4.3 预期结果

| 阶段 | 预期产物 | 说明 |
|------|---------|------|
| Step 0 | 无 `index.json` 等 JSON 文件 | 兜底行为：无历史变量时不生成历史数据 |
| Step 0 | `${CMAKE_BINARY_DIR}/output/include/es_history_test/es_history_test_ops.h`（无重载签名） | 标准代码生成，作为对照基线 |
| Step 1 | `${CMAKE_BINARY_DIR}/output/include/es_history_test/es_history_test_ops.h`（含重载签名） | C++ API，含历史兼容重载 |
| Step 1 | `${CMAKE_BINARY_DIR}/output/lib64/libes_history_test.so` | 动态库 |
| Step 2 | 同 Step 1 的 C++ 产物 | 单次调用自动生成，含重载 |
| Step 2 | `${CMAKE_BINARY_DIR}/output/index.json` | 含旧版本（`GE_ES_HISTORY_VERSION`）+ 当前版本（`GE_ES_RELEASE_VERSION`）两条记录 |
| Step 2 | `${CMAKE_BINARY_DIR}/output/registry/<GE_ES_HISTORY_VERSION>/` | 旧版本算子原型数据（从 `GE_ES_HISTORY_REGISTRY` 复制保留） |
| Step 2 | `${CMAKE_BINARY_DIR}/output/registry/<GE_ES_RELEASE_VERSION>/metadata.json` | 当前版本元信息（新归档） |
| Step 2 | `${CMAKE_BINARY_DIR}/output/registry/<GE_ES_RELEASE_VERSION>/operators.json` | 当前版本算子原型数据（新归档） |

**历史原型库合并结果验证**（验证 Step 2 输出的历史原型库包含全部版本）：

> **合并机制说明**：完整商发模式下，`add_es_library` 内部先将 `GE_ES_HISTORY_REGISTRY` 整体**复制**到 `OUTPUT_PATH`（保留已有的全部历史版本），再调用 `gen_esb --extract_history` 向 `OUTPUT_PATH` **追加**当前版本原型，最终 `OUTPUT_PATH` 成为包含所有历史版本 + 当前版本的完整历史原型库。

```bash
# 1. 验证 index.json 同时包含旧版本（GE_ES_HISTORY_VERSION）和当前版本（GE_ES_RELEASE_VERSION）两条记录
cat ${CMAKE_BINARY_DIR}/output/index.json
# 预期（示例）：
# {
#   "version": "1.0.0",
#   "releases": [
#     {"release_date": "2025-xx-xx", "release_version": "8.0.RC1"},   ← 旧版本（从 GE_ES_HISTORY_REGISTRY 复制）
#     {"release_date": "2026-02-28", "release_version": "8.0.RC2"}    ← 当前版本（gen_esb 追加）
#   ]
# }

# 2. 验证旧版本目录已从 GE_ES_HISTORY_REGISTRY 保留
ls ${CMAKE_BINARY_DIR}/output/registry/8.0.RC1/
# 预期包含：metadata.json  operators.json

# 3. 验证当前版本目录已由 gen_esb 追加
ls ${CMAKE_BINARY_DIR}/output/registry/8.0.RC2/
# 预期包含：metadata.json  operators.json

# 4. 验证 registry/ 下同时存在两个版本目录（若 GE_ES_HISTORY_REGISTRY 含更多历史版本，这里也会全部保留）
ls ${CMAKE_BINARY_DIR}/output/registry/
# 预期输出包含 8.0.RC1/  8.0.RC2/

# 5. 验证当前版本元信息写入正确
cat ${CMAKE_BINARY_DIR}/output/registry/8.0.RC2/metadata.json
# 预期包含：{"release_version": "8.0.RC2", ...}
```

**向前兼容性验证**（验证重载机制的核心价值）：

Step 1/Step 2 生成的 `libes_history_test.so` 同时包含历史签名（v1，不含新增可选入参）和当前签名（v2，含新增可选入参），验证两种调用方式均可正常编译并执行：

```bash
# 1. 确认头文件中同一算子存在多个重载版本
#    （v1 为旧签名，v2 为含新增可选入参的新签名）
grep -A3 "FORCE_INLINE" ${CMAKE_BINARY_DIR}/output/include/es_history_test/es_<目标算子名>.h | head -20

# 2. 用旧版调用方式（不传可选入参）编译验证——模拟旧代码不修改直接链接新 so
# 3. 用新版调用方式（传入新增的可选入参）编译验证
```

---

## 5. 验证历史变化触发重载

### 5.1 目标

验证当历史版本原型与当前版本原型存在差异（例如新增了可选输入或可选属性）时，代码生成模式（`GE_ES_HISTORY_REGISTRY`）能正确生成多版本重载接口。

### 5.2 方案：旧版 opp 包 + 当前 opp 包（还原真实场景）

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

在两个版本间有差异的算子头文件中应出现多版本重载签名


**适用场景**：适合在联调环境中验证跨版本真实演进的重载生成效果，与实际商发流程最接近。

### 5.3 方案：手动修改历史原型 JSON（无旧版 opp 包时的快速验证）

**原理**：先用当前 opp 包正常提取历史原型 JSON，再手动删除某个算子的部分可选输入，模拟"历史版本该算子尚未包含这些输入"的状态，最后以修改后的 JSON 为历史数据做代码生成，验证重载是否正确产生。

**Step 1：提取当前版本算子原型作为历史基线**

使用 历史原型库生成模式结果生成真实的历史 JSON：

产物：`${CMAKE_BINARY_DIR}/output/registry/8.0.RC1/operators.json`，包含当前 opp 包所有算子的完整原型（以 AGLU 为例，有 5 个 input）。

**Step 2：新建旧版本目录，手动构造差异数据**

将 Step 1 产物目录下的 `8.0.RC1/` 复制为 `8.0.0/`，作为模拟的旧版本目录，**保留 `8.0.RC1/` 不动**：

编辑 `${CMAKE_BINARY_DIR}/output/registry/8.0.0/metadata.json`，将版本号改为 `8.0.0`：

编辑 `${CMAKE_BINARY_DIR}/output/registry/8.0.0/operators.json`，将 AGLU 的 inputs 从 5 个缩减为 3 个，删去 `weight2` 和 `bias2`（模拟旧版本尚未引入这两个可选输入）：

```json
// 修改前（8.0.RC1，真实当前版本，5 个 input）
{
  "op_type": "AGLU",
  "inputs": [
    {"name": "x",       "type": "INPUT"},
    {"name": "weight1", "type": "INPUT"},
    {"name": "bias1",   "type": "OPTIONAL_INPUT"},
    {"name": "weight2", "type": "OPTIONAL_INPUT"},
    {"name": "bias2",   "type": "OPTIONAL_INPUT"}
  ],
  ...
}

// 修改后（8.0.0，模拟旧版本，只有 3 个 input）
{
  "op_type": "AGLU",
  "inputs": [
    {"name": "x",       "type": "INPUT"},
    {"name": "weight1", "type": "INPUT"},
    {"name": "bias1",   "type": "OPTIONAL_INPUT"}
  ],
  ...
}
```

此时目录结构为：

```
history/build/output/
├── index.json                         ← 引用 8.0.0（旧版本）
└── registry/
    ├── 8.0.0/                         ← 手动构造的旧版本数据
    │   ├── metadata.json              ← {"release_version": "8.0.0"}
    │   └── operators.json             ← AGLU 只有 3 个 input
    └── 8.0.RC1/                       ← 真实当前版本数据（保留，不使用）
        ├── metadata.json
        └── operators.json             ← AGLU 有 5 个 input
```

**Step 3：以修改后的历史数据执行代码生成**

使用 `GE_ES_HISTORY_REGISTRY` 指向历史原型库的路径：
调用 `generate_es_package` 的代码生成模式，生成重载版本。

**Step 4：验证重载签名已生成**

```bash
# 确认 AGLU 生成了 2 个重载（v1 = 旧 3-input 签名，v2 = 当前 5-input 签名）
grep -c "^inline EsTensorHolder AGLU" output/include/es_history_test/es_AGLU.h
# 预期输出: 2

# 查看两个重载签名
grep "^inline EsTensorHolder AGLU" output/include/es_history_test/es_AGLU.h
# v1（向前兼容）: AGLU(x, weight1, bias1, activate_func, ...)
# v2（当前完整）: AGLU(x, weight1, bias1, weight2, bias2, activate_func, ...)
```

**适用场景**：在没有旧版 opp 包的开发环境中，通过手动构造历史差异快速验证重载生成逻辑，已在本仓库完成验证（见 `examples/es/history-2/`）。