# SRS: Memcpy Task 适配 OM2

## 1. 概述

### 1.1 背景

GE Runtime 存在两套执行框架：

| 架构 | 说明 |
|------|------|
| **V1** | GE 原有的运行时架构，支持在线推理场景，使用 `MemcpyAsyncTaskInfo` 和 `MemcpyAddrAsyncTaskInfo` 执行内存拷贝算子 |
| **OM2** | GE 新的离线推理执行框架，提供更轻量、更高效的离线模型执行能力 |

随着 OM2 离线推理场景的推进，需要支持包含内存拷贝算子的模型在 OM2 框架上运行。

### 1.2 目标

将 V1 架构中的 Memcpy Task 执行能力（解析、初始化、分发）适配到 OM2 运行时架构，使 OM2 能够支持包含内存拷贝算子的离线模型正常执行。

### 1.3 需求范围

- 离线场景下的静态图模型
- 模型中包含 Memcpy 算子（MemcpyAsync、MemcpyAddrAsync）的情况
- 使用 OM2 离线推理引擎加载和执行模型

---

## 2. V1 Memcpy Task 分析

### 2.1 核心业务流程

V1 存在两种 Memcpy Task：

| Task 类型 | 核心流程 |
|----------|----------|
| `MemcpyAsyncTaskInfo` | `ParseTaskRunParam → Init → Distribute` |
| `MemcpyAddrAsyncTaskInfo` | `ParseTaskRunParam → Init → Distribute` |

### 2.2 MemcpyAsyncTaskInfo 解析

#### ParseTaskRunParam

解析 TaskDef，获取 src/dst 地址和内存类型。

| 步骤 | 调用 | 说明 |
|------|------|------|
| 1 | `ModelUtils::GetRtAddress` | 获取 src 地址 |
| 2 | `ModelUtils::GetRtAddress` | 获取 dst 地址 |
| 3 | - | 填充 `parsed_input_addrs`/`parsed_output_addrs` |
| 4 | `rtGetTsMemType` | 获取 args 内存类型 |

#### Init

初始化 Task，设置 Stream，处理零拷贝。

| 步骤 | 调用 | 说明 |
|------|------|------|
| 1 | `SetStream` | 设置 Stream |
| 2 | `SetIoAddrs` | 设置 IO 地址 |
| 3 | `args_io_addrs_updater_.Init` | 初始化地址更新器 |
| 4 | `SetZeroCopyAddr` | 设置零拷贝地址（可选） |

#### Distribute

分发执行内存拷贝。

| 步骤 | 调用 | 说明 |
|------|------|------|
| 1 | `rtMemcpyAsyncWithCfg` | 封装 `rtGeneralCtrl` 执行拷贝 |

### 2.3 MemcpyAddrAsyncTaskInfo 解析

#### ParseTaskRunParam

解析 TaskDef 和 args_format。

| 步骤 | 调用 | 说明 |
|------|------|------|
| 1 | `ArgsFormatDesc::FromString` | 解析 args_format 字符串 |
| 2 | `format_.GetArgsSize` | 获取 args 大小 |
| 3 | `rtGetTsMemType` | 获取 args 内存类型 |
| 4 | `ModelUtils::GetRtAddress` | 获取 src/dst 地址 |

#### Init

初始化 Task，处理对齐。

| 步骤 | 调用 | 说明 |
|------|------|------|
| 1 | `SetStream` | 设置 Stream |
| 2 | - | 计算对齐偏移 `align_offset` |
| 3 | - | 计算 IO 偏移 `aligned_io_offset_` |
| 4 | `HandleZeroCopy` | 处理零拷贝 |
| 5 | `args_io_addrs_updater_.Init` | 初始化地址更新器 |

#### Distribute

分发执行内存拷贝。

| 步骤 | 调用 | 说明 |
|------|------|------|
| 1 | `rtMemcpyAsyncPtr` | 设备侧指针拷贝 |
| 2 | `aclrtMemcpy` | Host 到 Device 拷贝（如需要） |

### 2.4 关键数据结构

#### MemcpyAsyncMemInfo

```cpp
struct MemcpyAsyncMemInfo {
    void *dst;       // 目标地址
    uint64_t destMax; // 目标最大尺寸
    void *src;       // 源地址
    uint64_t cnt;    // 拷贝长度
};
```

#### ArgsFormatDesc

```cpp
struct ArgDesc {
    AddrType addr_type;    // 地址类型（INPUT_INSTANCE, OUTPUT_INSTANCE, CUSTOM_VALUE）
    int32_t ir_idx;      // 输入/输出索引
    bool folded;
    uint8_t reserved[8];     // 保留字段
};
```

### 2.5 核心依赖项

| 接口 | 来源 | 用途 |
|------|------|------|
| `ModelUtils::GetRtAddress` | model_util | 获取src、dst 地址 |
| `ArgsFormatDesc` | args_format_desc | 解析 args 格式 |
| `args_io_addrs_updater` | model_manager | 更新 args 中的地址 |

---

## 3. OM2 适配方案

### 3.1 适配挑战

| 适配项 | 问题 | 解决方案 |
|--------|------|----------|
| args_format 解析 | 依赖 `ArgsFormatDesc` | 在编译时预先解析，运行时直接使用 |
| args 地址计算 | 依赖运行时的内存分配 | 编译时计算相对偏移，运行时加上 base 地址 |
| GetRtAddress 地址获取 | var_manager组件依赖 | 离线场景下可通过固定值来规避 |

### 3.2 设计思路

OM2 参照 V1 的 `MemcpyAsyncTaskInfo` 和 `MemcpyAddrAsyncTaskInfo` 实现 `memcpy_async_task_code_builder` 和 `memcpy_addr_async_task_code_builder`。

`memcpy_async_task_code_builder` codegen 结构：
1. 获取 src、dst 地址和内存信息
2. 获取 task_info 信息
3. 生成 memcpy async 辅助函数
4. 生成 memcpy async Distribute 代码

`memcpy_addr_async_task_code_builder` codegen 结构：
1. 解析 args_format 获取输入/输出字段
2. 计算 args_size 和对齐偏移
3. 生成 memcpy 执行代码

### 3.3 具体实现

OM2 分别实现 `memcpy_async_task_code_builder` 和 `memcpy_addr_async_task_code_builder`，分别对应 V1 的 `MemcpyAsyncTaskInfo` 和 `MemcpyAddrAsyncTaskInfo`。

#### 3.3.1 memcpy_async_task_code_builder

##### 接口定义

```cpp
class MemcpyAsyncTaskCodeBuilder : public TaskCodeBuilder {
public:
    Status Contribute(TaskSemanticContributeContext &context) override;
    Status RenderDistribution(std::vector<BodyItem> &items) override;
    Status RenderDistHelper(std::vector<DeclNode *> &items) override;
    int64_t ParseOpIndex(const domi::TaskDef &task_def) override;
};
```

##### 实现逻辑

1. 通过 GetRtAddress 获取 src 、dst 地址
2. 通过 task_def 获取 dst_max, count, kind
3. 判断 src、dst 是否是 io，如果是 io，则组装 args（ src + dst ）
4. RenderDistHelper 提供下发 task 的辅助函数
5. RenderDistribution 渲染

#### 3.3.2 memcpy_addr_async_task_code_builder

##### 接口定义

```cpp
class MemcpyAddrAsyncTaskCodeBuilder : public TaskCodeBuilder {
public:
    Status Contribute(TaskSemanticContributeContext &context) override;
    Status RenderDistribution(std::vector<BodyItem> &items) override;
    Status RenderDistHelper(std::vector<DeclNode *> &items) override;
    int64_t ParseOpIndex(const domi::TaskDef &task_def) override;
};
```

##### 实现逻辑

1. 获取并解析 args_format
2. 解析 task_def , 获取 dst_max, count, kind
3. 通过 GetRtAddress 获取 src 、dst 地址
4. 根据 args_format 组装 args
4. RenderDistHelper 提供下发 task 的辅助函数
5. RenderDistribution 渲染

---

## 4. 文件清单

### 4.1 新增文件

#### memcpy_async_task_code_builder

| 文件路径 | 说明 |
|---------|------|
| `base/common/om2/codegen/task_code_builder/memcpy/memcpy_async_task_code_builder.h` | MemcpyAsync TaskCodeBuilder 头文件 |
| `base/common/om2/codegen/task_code_builder/memcpy/memcpy_async_task_code_builder.cc` | MemcpyAsync TaskCodeBuilder 实现 |

#### memcpy_addr_async_task_code_builder

| 文件路径 | 说明 |
|---------|------|
| `base/common/om2/codegen/task_code_builder/memcpy/memcpy_addr_async_task_code_builder.h` | MemcpyAddrAsync TaskCodeBuilder 头文件 |
| `base/common/om2/codegen/task_code_builder/memcpy/memcpy_addr_async_task_code_builder.cc` | MemcpyAddrAsync TaskCodeBuilder 实现 |

---

### 4.2 OM2 新增依赖

无