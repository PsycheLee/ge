# OM2外置权重加载执行设计

## 1. 概述

本文档描述 OM2 支持外置权重时，在 ATC 选项处理、OM2 打包与 codegen、以及 executor 当前接口适配这三部分需要补充的设计。

当前方案分为三层：

- **ATC 侧**：放开 `external_weight` 相关校验，使外置权重配置能够进入 OM2 打包流程；
- **打包 + codegen 侧**：补充 const 粒度的描述信息，并将 codegen 生成接口从“内部申请资源”改为“外部传入资源”；
- **executor 侧**：定义 ACL 向 `om2_model_executor` 透传外置权重相关加载参数的接口形态。

本阶段文档重点是把这三层的职责边界和接口变化描述清楚。其中加载阶段如何消费这些信息，后续再单独展开。

### 1.1 术语说明：const 元信息

本文档中的“const 元信息”是指针对每一个 const 节点单独记录的一组描述信息。它本身不是权重数据，也不是设备地址，而是后续打包、加载、地址映射都要依赖的描述数据。

在本方案中，const 元信息至少包含以下字段：

```json
"const_0": {
  "index": 0,
  "external": "INTERNAL",
  "offset": 0,
  "size": 1024,
  "file_name": "constant_0"
}
```

字段含义如下：

| 字段 | 含义 |
|------|------|
| index | const 在 codegen 侧分配的索引，用于和 `constants[index]` 对齐 |
| external | 权重组织方式，取值为 `INTERNAL` / `INDIVIDUAL` / `COMBINED` |
| offset | 当权重来自内嵌权重块或 combined 外置文件时，对应的偏移 |
| size | 当前 const 对应权重数据大小 |
| file_name | 当前 const 对应的权重文件名；内嵌场景也保留该字段，便于统一处理 |

const 元信息的职责是“描述 const 应该如何被定位和获取”，不是“保存 const 数据本体”。

## 2. ATC 侧设计

### 2.1 `external_weight` 选项处理

当前 ATC 对 `external_weight` 选项存在校验逻辑。为支持 OM2 外置权重，需要放开该校验，使 OM2 打包流程能够继续向下执行。

本次方案已明确需要支持：

- `external_weight=0`
- `external_weight=2`

其中：

- `0` 表示不使用 individual 外置权重文件；
- `2` 表示使用 combined 外置权重文件。

对于 `external_weight=1`，即 individual 外置权重文件模式，当前仍标记为待决策项，后续根据需求范围决定是否纳入本次方案。

---

## 3. 打包与 Codegen 侧设计

运行时加载设计之外，OM2 外置权重还依赖编译打包和 codegen 侧补充若干前置能力。本节仅描述这些能力的职责边界和接口改造方向，不展开加载阶段如何消费这些信息。

### 3.1 权重 json 信息补充

当前 `SaveConstants` 阶段写入的 json 内容较少，仅包含整体 `weight_size` 信息，无法描述 const 节点级别的权重组织方式。OM2 支持外置权重后，需要在权重 json 中增加 const 粒度的描述信息，用于描述每个 const 节点对应的权重组织形式。

这些信息不在 `SaveCodegenArtifacts` 中直接写入 json，而是由 codegen 侧生成一份结构化描述数据，经 `SaveCodegenArtifacts` 返回后，在 `SaveConstants` 中统一写入当前权重 json。

职责划分如下：

- `ProgramGenerator::GenConstInputs` 负责生成 const 粒度的描述数据；
- `Om2PackageHelper::SaveCodegenArtifacts` 负责调用 codegen，并返回该描述数据；
- `Om2PackageHelper::SaveConstants` 负责将这些信息写入当前保存的权重 json 文件。

### 3.2 当前 C 接口现状

当前 codegen 生成的模型创建接口为：

```cpp
aclError Om2ModelCreate(
    om2::Om2ModelHandle *model_handle,
    const char **bin_files,
    const void **bin_data,
    size_t *bin_size,
    int bin_num,
    void *host_weight_mem_ptr,
    uint64_t *session_id);
```

对应运行时加载侧的函数指针定义为：

```cpp
using CreateFunc = ge::graphStatus (*)(
    Om2ModelHandle *,
    const char **,
    const void **,
    size_t *,
    int,
    void *,
    uint64_t *);
```

当前接口语义如下：

- `bin_files / bin_data / bin_size / bin_num`：编译生成的 kernel 二进制信息；
- `host_weight_mem_ptr`：内嵌权重在 host 侧的起始地址；
- `session_id`：运行时会话信息。

在当前实现中，codegen 生成的 `Om2Model` 内部会：

- 在 `InitResources` 中自行申请 `total_dev_mem_ptr_`；
- 自行申请 `total_weight_mem_ptr_`；
- 将 `host_weight_mem_ptr` 指向的内嵌权重整体拷贝到 `total_weight_mem_ptr_`；
- 后续在 `Load` 中通过 `GET_ADDR(total_weight_mem_ptr_, offset)` 获取 const 地址。

这一套机制的前提是：

- 工作内存由模型内部申请并维护；
- 权重内存由模型内部申请并维护；
- const 地址通过“单块权重基址 + offset”推导得到。

### 3.3 C 接口改造方向

为支持外置权重，`Om2ModelCreate` 的接口语义需要从“传入内嵌 host 权重，由模型内部完成设备侧资源申请和权重下沉”，调整为“由外部准备好设备资源，模型仅消费这些资源”。

改造后的核心变化有两点：

1. const 权重地址不再通过单块 `host_weight_mem_ptr` 表示，而是改为由外部传入 `void **constants`：
   - 数组中的每一项表示一个 const 对应的 device 地址；
   - `constants[index]` 与 const 节点索引一一对应；
   - 模型内部不再负责 const 权重的 H2D 拷贝。

2. work memory 不再由模型内部申请，而是增加一个外部传入的 device 指针：
   - 用于替代当前内部维护的 `total_dev_mem_ptr_`；
   - codegen 生成代码中的 workspace、输入输出中间地址都基于这块外部传入的内存计算；
   - 该内存生命周期由外部管理，而非 `Om2Model` 内部管理。

目标接口可表达为类似如下形式：

```cpp
aclError Om2ModelCreate(
    om2::Om2ModelHandle *model_handle,
    const char **bin_files,
    const void **bin_data,
    size_t *bin_size,
    int bin_num,
    void **constants,
    void *work_mem,
    uint64_t *session_id);
```

这里的重点不是最终参数名是否完全固定，而是语义需要固定为：

- `constants`：外部提供的 const device 地址数组；
- `work_mem`：外部提供的工作内存 device 地址；
- `Om2Model` 不再拥有这两类内存的申请与释放职责。

### 3.4 对 codegen 生成逻辑的影响

上述接口语义变化后，codegen 生成代码需要同步调整：

- `Om2Model` 成员变量中不再以 `host_weight_mem_ptr_` 表示权重输入；
- `total_dev_mem_ptr_` 不再在 `InitResources` 中内部申请，而是保存外部传入的 work memory 地址；
- `total_weight_mem_ptr_` 不再由模型内部申请和维护；
- `ReleaseResources` 中不再释放外部传入的 work memory 和 const memory；
- `GenConstInputs` 生成 const 地址的方式，从 `GET_ADDR(total_weight_mem_ptr_, offset)` 改为 `constants[index]`；
- index 分配规则与 `const_xx` 的编号保持一致，即 `const_0` 对应 `constants[0]`，`const_1` 对应 `constants[1]`。

这样改造后，OM2 codegen 侧对外暴露的是“资源消费接口”，而不再隐含“资源申请 + 权重下沉”的内部行为。

### 3.5 Codegen / 打包阶段对 DavinciModel FileConst 流程的承接

下表描述哪些对标 DavinciModel 的 FileConst 流程需要前移到 OM2 的 codegen / 打包阶段处理。迁移原则是：凡是依赖图信息、且可以在编译时确定的流程，都在该阶段完成，并最终体现在 json 或 codegen 输出代码中。

| OM2 codegen / 打包流程 | 对标 DavinciModel 流程 | 模式适用 | 在 OM2 中的具体处理 | 与 json 的关系 |
|---|---|---|---|---|
| const 识别与遍历 | `PreProcessFileConstants` 遍历图，`ProcessFileConstantNode` 识别 `FILECONSTANT` 节点 | `INTERNAL / COMBINED / INDIVIDUAL` | 在 codegen 阶段遍历图中所有 const 输入，建立需要进入外置权重处理的 const 集合 | json 入口流程 |
| const 去重 | `ProcessFileConstantNode` 中对每个 FileConstant 建立唯一处理对象的静态语义 | `INTERNAL / COMBINED / INDIVIDUAL` | 对重复 const 做统一识别，避免后续重复生成 const 槽位 | 决定 json 中唯一 const 集合 |
| const index 分配 | DavinciModel 最终每个 FileConstant 对应稳定处理单元的语义 | `INTERNAL / COMBINED / INDIVIDUAL` | 为每个唯一 const 分配稳定 `index`，并保证与生成代码中的 `constants[index]` 一致 | 生成 `index` |
| 获取 offset | `ProcessFileConstantNode` 通过 `GetFilePath` 获取 `offset` | `INTERNAL / COMBINED / INDIVIDUAL` | 在 codegen 阶段提取 const 的静态偏移信息 | 生成 `offset` |
| 获取 size | `ProcessFileConstantNode`、`GetUserDeviceMemForFileConstant` 中获取 tensor size 的语义 | `INTERNAL / COMBINED / INDIVIDUAL` | 在 codegen 阶段计算 const 对应字节数 | 生成 `size` |
| 获取 file_name | 编译期 `SetFileConstantPath`、`ChangeFilePathAttr` 最终保留文件名的语义 | `COMBINED / INDIVIDUAL`，`INTERNAL` 可选保留 | 在打包阶段根据最终落盘文件确定 `file_name`；不在 json 中保存绝对路径 | 生成 `file_name` |
| 判定 `external` | `ProcessFileConstantNode` 中通过最终文件分布判断 `combined / individual` 的语义 | `INTERNAL / COMBINED / INDIVIDUAL` | 对标 DavinciModel 的判定语义，在 codegen / 打包阶段根据最终文件组织结果生成 `INTERNAL / COMBINED / INDIVIDUAL` | 生成 `external` |
| 生成 const json | 老 OM 编译期将 `location / offset / length` 固化到图属性的语义 | `INTERNAL / COMBINED / INDIVIDUAL` | 将 `index / external / file_name / offset / size` 固化到 json 中 | 最终产出 json |
| 生成 `constants[index]` 消费代码 | DavinciModel 最终把 FileConstant 转成可用地址的结果语义 | `INTERNAL / COMBINED / INDIVIDUAL` | codegen 侧不再生成 `GET_ADDR(total_weight_mem_ptr_, offset)`，而是直接生成 `constants[index]` 的访问方式 | 消费与 json 同源的 `index` 语义 |

### 3.6 Executor 阶段对 DavinciModel FileConst 流程的承接

下表描述哪些对标 DavinciModel 的 FileConst 流程保留在 OM2 executor 阶段处理。保留原则是：凡是依赖加载时输入、外部文件、用户传入地址、动态申请内存的流程，都由 executor 处理。

| OM2 executor 流程 | 对标 DavinciModel 流程 | 模式适用 | 在 OM2 中的具体处理 | 与 json 的关系 |
|---|---|---|---|---|
| 权重目录恢复与绝对路径拼接 | `SetExternalPath`、`FileConstantUtils::GetExternalWeightDir`、`FileConstantUtils::SetExternalPath` | `COMBINED / INDIVIDUAL` | 根据 `weight_path` 或 `om2` 路径恢复外置权重目录，再与 `file_name` 拼接得到最终文件路径 | 消费 `file_name` |
| 读取外部权重文件 | `AllocateCombinedWeightMemory`、`ReadExternalWeightFromFile`、`CopyOneWeightFromFileWithFilehandler` | `COMBINED / INDIVIDUAL` | 按 json 中描述的文件名、偏移、大小读取文件内容 | 消费 `file_name / offset / size` |
| 用户传入地址处理 | `GetUserDeviceMemForFileConstant`，以及 `HandleCombinedWeights`、`HandleIndividualWeights` 中 user mem 分支 | `COMBINED / INDIVIDUAL` | 校验用户通过 ACL 传入的地址和大小，必要时按 `offset` 做地址偏移 | 消费 `file_name / offset / size / index` |
| 动态申请内存 | `HandleCombinedWeights`、`HandleIndividualWeights` | `COMBINED / INDIVIDUAL` | 在用户未提供可用地址时，由 executor 负责申请 device 内存 | 消费 `external / size` |
| combined 整体加载与共享 | `HandleCombinedWeights`、`MapNodeAddressesToCombinedWeight` | `COMBINED` | 对 combined 文件只做一次加载，再将同一文件中的不同 const 映射到各自 `index` | 消费 `external / file_name / offset / size / index` |
| individual 逐 const 加载 | `HandleIndividualWeights` | `INDIVIDUAL` | 按 const 粒度分别加载外部文件或使用用户传入地址 | 消费 `external / file_name / size / index` |
| 运行时去重与复用 | `VarManager` 相关语义，以及 `MapNodeAddressesToCombinedWeight` 的复用结果语义 | 重点是 `INDIVIDUAL`，`COMBINED` 也适用 | 避免重复读文件、重复申请内存，并将复用结果反映到最终 `constants[]` | 消费 `file_name / offset / size / index` |
| 组装 `constants[]` | `fileconstant_addr_mapping` 最终形成可用地址的语义 | `INTERNAL / COMBINED / INDIVIDUAL` | 将内置权重、外置权重、用户地址和运行时申请地址统一组装成 `constants[index]` | 消费全部字段 |
| 调用 C 接口创建模型 | DavinciModel 完成 FileConstant 地址落地后的后续执行语义 | `INTERNAL / COMBINED / INDIVIDUAL` | 将 `constants[]` 和 `work_mem` 传入 `Om2ModelCreate`，其余 const 使用逻辑在 codegen 生成代码中完成 | 使用由 json 驱动生成的 `constants[]` |

---

## 4. Executor 当前涉及部分

### 4.1 核心数据结构：Om2ModelLoadArg

OM2 模型加载参数，完全对齐 `ge_executor.h::ModelLoadArg`。

```cpp
struct Om2ModelLoadArg {
  void *dev_ptr = nullptr;
  size_t mem_size = 0U;
  void *weight_ptr = nullptr;
  size_t weight_size = 0U;
  RtSession *rt_session = nullptr;
  std::vector<ge::FileConstantMem> file_constant_mems;
  bool need_clear_dfx_cache = false;
};
```

**字段说明：**

| 字段 | 类型 | 用途 | 备注 |
|------|------|------|------|
| dev_ptr | void* | 工作内存起始地址 | 模型运行时的中间数据内存 |
| mem_size | size_t | 工作内存大小 | 字节数 |
| weight_ptr | void* | 内嵌权重内存地址 | 当权重内嵌于 OM2 包时使用 |
| weight_size | size_t | 内嵌权重大小 | 字节数 |
| rt_session | RtSession* | 运行时会话 | 管理运行时资源 |
| file_constant_mems | std::vector<ge::FileConstantMem> | 外置权重数组 | 用户预分配的权重内存映射 |
| need_clear_dfx_cache | bool | 是否清理 DFX 缓存 | 调试和分析相关 |

其中 `FileConstantMem` 来自 `ge_types.h`：
```cpp
struct FileConstantMem {
  std::string file_name;     // 权重文件名（如 "constant_0"）
  const void *device_mem;    // 用户预分配的设备内存地址
  size_t mem_size;           // 内存大小（bytes）
};
```

---

### 4.2 函数签名修改

#### 4.2.1 LoadOm2ExecutorFromData

**原签名：**
```cpp
std::unique_ptr<Om2ModelExecutor> LoadOm2ExecutorFromData(
    ge::ModelData &model_data,
    ge::graphStatus &error_code);
```

**新签名：**
```cpp
std::unique_ptr<Om2ModelExecutor> LoadOm2ExecutorFromData(
    ge::ModelData &model_data,
    const Om2ModelLoadArg &load_arg,
    ge::graphStatus &error_code);
```

**参数说明：**
- `model_data`：模型数据（OM2 包）
- `load_arg`：加载参数，由 ACL 层构造，包含工作内存、权重内存、外置权重映射等
- `error_code`：错误码输出参数

---

### 4.3 与 ge_executor.h::ModelLoadArg 的对应关系

| ge_executor.h::ModelLoadArg | Om2ModelLoadArg | 说明 |
|-----|-----|------|
| std::vector<FileConstantMem> file_constant_mems | const Om2FileConstantMem *file_constant_mems + size_t file_constant_mems_count | POD 化，避免 so 边界的 STL 兼容问题；FileConstantMem 中的 std::string file_name 改为 const char* |
| void *dev_ptr, size_t mem_size | 直接保留 | 工作内存配置 |
| void *weight_ptr, size_t weight_size | 直接保留 | 权重内存配置 |
| gert::RtSession *rt_session | 直接保留 | 运行时会话 |
| bool need_clear_dfx_cache | 直接保留 | 调试配置 |

---

### 4.4 调用流程（高层）

```
ACL API (aclmdlLoadFromFileWithMem / aclmdlLoadFromMemWithMem)
  ↓
ACL 层组装 Om2ModelLoadArg
  ├─ dev_ptr/mem_size ← 用户通过内存管理接口提供
  ├─ weight_ptr/weight_size ← 用户预分配或为 nullptr
  ├─ rt_session ← 当前会话
  ├─ file_constant_mems ← aclmdlSetExternalWeightAddress 记录的外置权重
  └─ file_constant_mems_count ← 调用次数
  ↓
LoadOm2ExecutorFromData(model_data, load_arg, error_code)
  ↓
Om2ModelExecutor::Load(model_data, load_arg)
  ├─ 解析 OM2 archive（constant_* 文件）
  ├─ 如果 file_constant_mems 非空 → 使用外置权重
  ├─ 否则 → 使用内嵌权重或 weight_ptr
  └─ 调用编译生成的 create_func 初始化模型
```

---

### 4.5 位置定义

文件路径：`inc/framework/runtime/om2_model_executor.h`

两个结构体定义在 `namespace gert` 内，紧邻 `Om2ModelExecutor` 类定义。

---

## 5. 下一步

1. **om2_model_executor.cc 内部处理**：`Om2ModelExecutor::Load` 接收 `load_arg` 后如何处理外置权重
2. **地址映射机制**：如何将 file_name 映射到实际的 device_mem
3. **与 create_func 的交互**：是否直接透传 load_arg，还是在 executor 层处理
