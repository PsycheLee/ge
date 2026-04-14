# OM2外置权重加载执行设计

## 1. 概述

本文档描述 OM2 支持外置权重时，在 ATC、OM2 打包与 codegen、以及 executor 三部分需要补充的设计。本文重点聚焦打包与 codegen 侧，目标是将老 OM 在 FileConst 场景下编译期可确定的静态语义前移到 OM2 打包产物中，并让 codegen 生成代码统一按 `constants[index]` 消费 const 地址。

当前整体职责划分如下：

- `ATC`：放开 `external_weight` 相关校验，使外置权重配置能够进入 OM2 打包流程；
- `OM2 打包 + codegen`：生成 const 粒度元信息，并将 codegen 接口从“内部申请资源”改为“外部传入资源”；
- `executor`：消费打包阶段固化的元信息，完成路径恢复、权重加载、用户地址处理和 `constants[]` 组装。

### 1.1 术语说明：const 元信息

本文档中的“const 元信息”是指针对每一个 const 单独记录的一组描述信息。它本身不是权重数据，也不是设备地址，而是后续打包、加载和地址映射都要依赖的静态描述数据。

在本方案中，`constants.json` 中 consts 条目的组织形式，分两种大的场景，具体如下：

1. 内置权重场景：
```json
{
  "weight_size": 381634,
  "consts": {
      "const_0": {
          "op_name": "",
          "file_name": "",
          "index": 0,
          "external": "INTERNAL",
          "offset": 0,
          "size": 1024
       }
   }
}
```
2.外置权重场景：

```json
{
  "consts": {
      "const_0": {
          "op_name": "fc1_weight",
          "file_name": "constant_0",
          "index": 0,
          "external": "COMBINED",
          "offset": 0,
          "size": 1024
       }
   }
}
```

字段含义如下：

| 字段 | 含义 |
|------|------|
| weight_size | 权重文件大小，不使用外置权重时有效|
| file_name | 当前 const 对应的统一文件名；外置场景下 executor 用它查用户传入内存并恢复真实文件路径，内嵌场景下对应打包出的逻辑文件名，内置权重时为空 |
| index | 当前 codegen const index，用于和 `constants[index]` 对齐 |
| external | 权重组织方式，取值为 `INTERNAL` / `INDIVIDUAL` / `COMBINED` |
| offset | 当权重来自内嵌权重块或 combined 外置文件时，对应的偏移 |
| size | 当前 const 对应权重数据大小 |
| op_name | 若 codegen 在收集 const 元信息时可定位到对应的源 const 节点，则使用该节点的 `op_desc->GetName()` 作为辅助标识字段；默认同时作为 json key 使用；executor 不依赖该字段，内置权重时为空 |

const 元信息的职责是“描述 const 应该如何被定位和获取”，不是“保存 const 数据本体”。

## 2. ATC 侧设计

### 2.1 `external_weight` 选项处理

当前 ATC 对 `external_weight` 选项存在校验逻辑。为支持 OM2 外置权重，需要放开该校验，使不同权重组织方式都能够进入 OM2 打包流程。

本次方案覆盖以下三种模式：

- `external_weight=0`：不使用外置权重文件，对应 `INTERNAL`
- `external_weight=1`：使用 individual 外置权重文件，对应 `INDIVIDUAL`
- `external_weight=2`：使用 combined 外置权重文件，对应 `COMBINED`

ATC 侧在本方案中的职责仅限于放开选项校验并将配置传递到后续打包流程；具体的文件组织、const 元信息生成和加载方式选择由 OM2 打包、codegen 和 executor 分别承接。

## 3. ACL 接口适配

本章描述 OM2 场景下， ACL 相关接口背景与现状、详细设计、兼容性要求和验收标准。

### 3.1 背景与现状

OM2 支持外置权重后，用户可以在模型加载前预先分配和初始化权重内存，从而自行管理模型运行内存，提升内存复用效率。当前 ACL 接口需要适配 OM2 场景的外置权重加载，主要涉及两类能力：

- 模型加载接口：支持从文件或内存加载模型，并指定外置权重内存；
- 模型查询接口：获取模型执行所需的工作内存大小和权重内存大小。

本次需要覆盖的 ACL 相关接口如下：

| 接口 | 功能说明 |
|------|----------|
| `aclmdlLoadFromFileWithMem` | 从文件加载离线模型数据，由用户自行管理模型运行的内存 |
| `aclmdlLoadFromMemWithMem` | 从内存加载离线模型数据，由用户自行管理模型运行的内存 |
| `aclmdlLoadWithConfig` | 指定模型加载时需要的配置信息，并进行模型加载 |
| `aclmdlSetExternalWeightAddress` | 配置存放外置权重的 Device 内存；若存在多个外置权重文件，则需多次调用 |
| `aclmdlQuerySize` | 根据模型文件获取模型执行时所需的权值内存大小、工作内存大小 |
| `aclmdlQuerySizeFromMem` | 根据内存中的模型数据获取模型执行时所需的权值内存大小、工作内存大小 |
| `aclmdlSetConfigOpt` |设置模型加载的配置对象中的各属性的取值 |
| `aclmdlCreateConfigHandle` | 创建aclmdlConfigHandle模型加载配置对象 |
| `aclmdlDestroyConfigHandle` | 销毁aclmdlConfigHandle模型加载配置对象 |

### 3.2 详细设计

#### 3.2.1 `aclmdlLoadFromFileWithMem`

功能说明：从文件加载离线模型数据，由用户自行管理模型运行的内存。

执行步骤：

1. 校验模型为 OM2 模型；
2. 组装 `Om2ModelLoadArg`；
3. 调用 `LoadOm2ExecutorFromData`，将 `Om2ModelLoadArg` 传递给 executor。

适配修改：

1. 适配 `aclmdlLoadFromFileWithMemImpl`：增加 OM2 分支，组装 `Om2ModelLoadArg`；
2. 适配 `Om2ModelLoadLoadFromFileWithMem`：增加入参传递 `Om2ModelLoadArg`；
3. 适配 `LoadOm2ExecutorFromData`：传递 `Om2ModelLoadArg`。

#### 3.2.2 `aclmdlLoadFromMemWithMem`

功能说明：从内存加载离线模型数据，由用户自行管理模型运行的内存。

执行步骤：同 `aclmdlLoadFromFileWithMem`。

适配修改：

1. 适配 `aclmdlLoadFromMemWithMemImpl`：增加 OM2 分支，组装 `Om2ModelLoadArg`；
2. 适配 `Om2ModelLoadFromMemWithMem`：增加入参传递 `Om2ModelLoadArg`；
3. 适配 `LoadOm2ExecutorFromData`：传递 `Om2ModelLoadArg`。

#### 3.2.3 `aclmdlLoadWithConfig`

功能说明：指定模型加载时需要的配置信息，并进行模型加载。

支持场景和参参数：

- `ACL_MDL_LOAD_FROM_FILE`
- `ACL_MDL_LOAD_FROM_FILE_WITH_MEM`
- `ACL_MDL_LOAD_FROM_MEM`
- `ACL_MDL_LOAD_FROM_MEM_WITH_MEM`
- `ACL_MDL_PRIORITY_INT32`
- `ACL_MDL_LOAD_TYPE_SIZET`
- `ACL_MDL_PATH_PTR`
- `ACL_MDL_MEM_ADDR_PTR`
- `ACL_MDL_MEM_SIZET`
- `ACL_MDL_WEIGHT_ADDR_PTR`
- `ACL_MDL_WEIGHT_SIZET`
- `ACL_MDL_WORKSPACE_ADDR_PTR`
- `ACL_MDL_WORKSPACE_SIZET`

适配修改：

1. `aclmdlLoadWithConfigImpl` 增加 OM2 执行分支；
2. `aclmdlLoadWithConfigImpl` 增加对不支持场景的校验拦截。

#### 3.2.4 `aclmdlSetExternalWeightAddress`

功能说明：配置存放外置权重的 Device 内存，调用方需在模型加载前将外置权重数据复制到该内存中。

适配说明：接口无需针对 OM2 做额外适配，但其传入的 `file_name -> device_mem` 语义需要由后续 OM2 executor 保持一致承接。

#### 3.2.5 `aclmdlQuerySize`

功能说明：根据模型文件获取模型执行时所需的权值内存大小、工作内存大小。

适配修改：

1. 增加 OM2 分支；
2. 调用 OM2 执行器的 `GetOm2MemAndWeightSize()` 接口获取工作内存大小和权重大小。

#### 3.2.6 `aclmdlQuerySizeFromMem`

功能说明：根据内存中的模型数据获取模型执行时所需的权值内存大小、工作内存大小。

适配修改：

1. 增加 OM2 分支；
2. 调用 OM2 执行器的 `GetOm2MemAndWeightSize()` 接口获取工作内存大小和权重大小。

### 3.3 非功能需求

#### 3.3.1 兼容性需求

- OM2 外置权重接口行为与现有 ACL 接口保持一致；
- 支持 OM2 与 OM 模型加载接口的混合使用。

#### 3.3.2 行为一致性与错误码约束

- OM2 在 ACL 侧的资源配置行为需要与 OM 保持一致；
- 对于 OM 路径下不允许出现的资源配置方式，OM2 路径也不允许放开；
- 例如：若 OM 在传给 `ge_executor` 时未设置用户外置权重内存，则 OM2 路径也不能额外引入不同的默认行为；
- 对于同一类错误场景，OM2 需要与 OM 复用相同的错误码语义；
- 尤其在外置权重地址缺失、大小不足、路径恢复失败、配置不支持等场景下，OM2 应与 OM 保持同类错误码一致。

### 3.4 验收标准

#### 3.4.1 功能验收

| 验收项 | 验收标准 |
|--------|----------|
| `aclmdlLoadFromFileWithMem` | OM2 模型能从文件加载，用户可自行管理内存 |
| `aclmdlLoadFromMemWithMem` | OM2 模型能从内存加载，用户可自行管理内存 |
| `aclmdlLoadWithConfig` | 支持带配置加载 OM2 模型 |
| `aclmdlSetExternalWeightAddress` | 能正确配置外置权重地址 |
| `aclmdlQuerySize` | 能正确查询 OM2 模型的内存需求 |
| `aclmdlQuerySizeFromMem` | 能正确从内存查询 OM2 模型的内存需求 |
| `aclmdlSetConfigOpt` |能正确设置模型加载的配置对象范围内的各属性 |
| `aclmdlCreateConfigHandle` | 能正确创建aclmdlConfigHandle模型加载配置对象 |
| `aclmdlDestroyConfigHandle` | 能正确销毁aclmdlConfigHandle模型加载配置对象 |

## 4. 老 OM FileConst 相关流程现状

本章用于交代老 OM 在 FileConst 场景下已经具备的能力。OM2 本次改造不是照搬整套老流程，而是把其中编译期可确定的静态语义前移到打包/codegen 阶段，把依赖加载输入的动态能力保留在 executor。

### 4.1 老 OM 编译时对 FileConst 的处理

老 OM 在编译阶段已经具备将 const 转换为 FileConst 并固化静态信息的能力。相关逻辑主要集中在 `FileConstantUtils` 一侧，典型流程包括：

- `ConvertConstToFileConst`：将图中的 const 转为 `FILECONSTANT` 节点；
- `SaveWeightToFileWithReuse` / `SaveWeightToOneFileWithReuse`：根据编译期策略决定采用 individual 文件还是 combined 文件组织方式；
- `SetFileConstantPath`：将 `location / offset / length` 固化到图属性中；
- `ChangeFilePath` / `ChangeFilePathAttr`：在最终模型落盘时将绝对路径规整为文件名语义，并将权重文件移动到模型配套目录。

这一阶段已经完成了几类关键工作：

- 识别哪些 const 需要转为 FileConst；
- 根据文件组织结果确定单文件或多文件布局；
- 为每个 FileConst 固化静态路径、偏移和长度；
- 在最终产物语义上保留文件名，而不是保留编译机绝对路径。

这些能力说明，老 OM 的很多 FileConst 语义并不是到加载时才第一次出现，而是在编译期已经被静态确定。本次 OM2 打包/codegen 改造承接的，正是这部分“编译期可确定的 FileConst 静态语义”。

### 4.2 `DavinciModel` 加载时对 FileConst 的处理

老 OM 在加载阶段由 `DavinciModel` 承接 FileConst 的动态处理流程，核心入口是 `PreProcessFileConstants`。其主流程可以概括为：

1. 遍历图中所有节点，识别 `FILECONSTANT` 节点；
2. 对每个 FileConst 提取静态信息，包括文件路径、偏移、大小等；
3. 对 `FILECONSTANT` 节点根据最终 `file_path` 聚合关系判断当前模型采用 combined 还是 individual 模式；
4. 如果用户通过 ACL 预先传入了外置权重地址，则做地址和大小校验，并在需要时按 `offset` 做地址偏移；
5. 如果用户未提供地址，则按模式读取外部文件并申请 device memory；
6. 将最终地址落到 `fileconstant_addr_mapping`，供后续执行阶段消费。

与该流程对应的关键接口包括：

- `PreProcessFileConstants`：整体入口，负责遍历和分发；
- `ProcessFileConstantNode`：识别 FileConst，提取 `file_path / offset / size` 等静态信息；
- `HandleCombinedWeights`：处理 combined 文件的一次加载和共享映射；
- `HandleIndividualWeights`：处理 individual 文件的逐 const 加载；
- `GetUserDeviceMemForFileConstant`：查找并校验用户传入地址；
- `MapNodeAddressesToCombinedWeight`：将 combined 文件中的不同偏移映射到各个 FileConst。

这部分流程中，有两类职责需要区分：

- 编译期可前移的静态职责：const 识别、唯一化、`offset / size / file_name / external` 确定，其中内嵌 const 可沿用当前 `GetIsInputConst() + data_offset` 语义对应 `INTERNAL`，`FILECONSTANT` 则可参照老流程中按最终 `file_path` 聚合的判别语义确定为 `COMBINED` 或 `INDIVIDUAL`；
- 必须保留在加载期的动态职责：路径恢复、用户地址处理、读文件、申请内存、组装最终可用地址。

### 4.3 老 OM FileConst 简要时序图

```mermaid
sequenceDiagram
    participant Compile as 编译流程
    participant FCU as FileConstantUtils
    participant OM as 老OM产物
    participant DM as DavinciModel

    Compile->>FCU: ConvertConstToFileConst / 保存权重文件
    FCU->>FCU: 固化 location / offset / length
    FCU->>OM: 落盘模型与配套权重文件
    DM->>OM: 读取 FileConst 静态信息
    DM->>DM: 按最终 file_path 聚合判定 combined / individual
    DM->>DM: 处理用户地址或读文件申请内存
    DM->>DM: 形成最终地址映射
```

## 5. OM2 打包 / codegen 改造设计

本章聚焦当前 OM2 打包与 codegen 现状、改造目标和具体修改点。章节内同时包含现状说明、方案说明和主流程图，避免相关信息在其他章节重复出现。

### 5.1 当前 OM2 相关现状

当前 OM2 的打包流程由 `SaveToOmModel` 串起，核心步骤包括：

1. `SaveCodegenArtifacts` 调用 codegen 并保存 `.so`、`.o` 等运行时产物；
2. `SaveConstants` 保存内嵌常量和权重配置；
3. `SaveTbeKernels`、`SaveModelInfo`、`SaveManifest` 继续补齐其余 archive 内容。

在与本次方案相关的部分，当前 OM2 现状如下：

#### 5.1.1 `SaveConstants` 现状

当前 `SaveConstants` 仅做两件事：

- 如果 `ge_model->GetWeightSize() > 0`，则将整块内嵌权重保存为 `constant_*` 文件；
- 生成一个只包含 `weight_size` 的 json。

这意味着当前打包产物中没有 const 粒度的描述信息，无法表达：

- 某个 const 对应哪个 index；
- 某个 const 来自 internal、combined 还是 individual；
- 某个 const 对应哪个文件、偏移和大小。

#### 5.1.2 `SaveCodegenArtifacts` 现状

当前 `SaveCodegenArtifacts` 只是调用 codegen 并保存输出文件，不会回传 const 粒度元信息。因此打包层无法获得与 codegen const index 对齐的结构化描述数据。

#### 5.1.3 `ProgramGenerator` 现状

当前 `ProgramGenerator::GenConstInputs` 通过 `op_desc->GetIsInputConst()` 识别 const 输入，并继续按“单块内嵌权重基址 + offset”的方式生成 const 地址访问代码。生成形式类似如下：

```cpp
auto const_0 = GET_ADDR(total_weight_mem_ptr_, data_offset);
```

这里需要注意两点：

- 当前 `GetIsInputConst()` 主要覆盖的是可按内嵌权重处理的 `CONSTANT / CONSTANTOP` 输入；
- `FILECONSTANT` 虽然在图语义上属于 const-like 节点，但当前不会自动落入这条 `GetIsInputConst() -> data_offset -> GET_ADDR(total_weight_mem_ptr_, ...)` 路径。

因此，当前 `const_0 / const_1 / ...` 虽然已经体现了 codegen 的 const index 语义，但这套编号既没有被显式固化到打包产物中，也没有覆盖外置权重相关的 `FILECONSTANT` 静态描述。

#### 5.1.4 codegen 生成接口现状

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

当前生成的 `Om2Model` 内部仍持有如下与本次方案相关的成员和语义：

- `host_weight_mem_ptr_`：接收内嵌权重的 host 地址；
- `total_weight_mem_ptr_`：模型内部申请并维护的整块权重 device memory；
- `total_dev_mem_ptr_`：模型内部申请并维护的整块工作内存；
- `InitResources`：内部申请 `total_dev_mem_ptr_` 和 `total_weight_mem_ptr_`；
- `ReleaseResources`：内部释放上述资源；
- `Load`：通过 `GET_ADDR(total_weight_mem_ptr_, offset)` 获取 const 地址。

#### 5.1.5 当前 OM2 与本次方案的差距

当前 OM2 缺少两类关键能力：

- 没有把当前 codegen const index 对应的静态 const 语义固化到打包产物中；
- 没有将 const 地址消费方式从 `base + offset` 统一切换为 `constants[index]`。

因此，当前 OM2 无法承接老 OM 编译期已有的 FileConst 静态语义，也无法为后续 executor 统一组装 `constants[]` 提供可靠输入。

### 5.2 改造目标与总体方案

本次改造采用如下职责拆分：

- `ProgramGenerator` 负责生成结构化 const 元信息；
- `SaveCodegenArtifacts` 负责调用 codegen，并将 const 元信息返回给打包层；
- `SaveConstants` 负责根据最终打包布局写权重文件和 `constants.json`。

整体目标是让 OM2 打包与 codegen 承接老 OM 编译期的静态 FileConst 语义，并统一形成 executor 后续可消费的 const 元信息。

#### 5.2.1 `index` 的定义

`index` 直接采用当前 codegen 的 const index 语义，也就是现在生成代码里的 `const_0 / const_1 / ...` 这套编号顺序。该字段在本方案中同时用于：

- json 中的 `index` 字段；
- codegen 生成代码中的 `constants[index]`；
- executor 最终组装 `constants[]` 的数组下标。

本方案不再引入第二套编号规则，避免 codegen、打包和 executor 各自维护独立的 const 编号。

#### 5.2.2 const 元信息字段与来源

const 元信息在打包阶段仍至少需要维护 `index / external / file_name / offset / size` 五个字段，并建议补充 `op_name`。`constants.json` 中条目默认以 `op_name` 作为 key，`file_name` 显式保存在 value 内；当暂时无法稳定获取源 const 节点名时，可退化为使用 `constant_<index>` 作为 key，但 executor 运行时仍只依赖 `file_name / index / external / offset / size`，不依赖 json key。其来源如下：

| 字段 | 来源 | 说明 |
|------|------|------|
| index | 当前 codegen const index | 使用现有 `const_0 / const_1 / ...` 语义 |
| offset | internal 场景来自 `data_offset`；外置场景承接老 OM FileConst 的静态 offset 语义 | 用于定位内嵌权重或 combined 文件中的具体位置 |
| size | const 对应 tensor 的静态字节数 | 对应老流程中基于 tensor desc 的大小计算 |
| file_name | const 对外暴露的统一文件名；外置场景下对应最终落盘文件名，内嵌场景下对应 const 的逻辑文件名 | 承接老 OM 编译期最终文件组织和文件名规整语义；executor 运行时按该字段查用户内存并恢复真实路径 |
| external | 当前 codegen const 接口与最终落盘方式 | 内嵌 const 沿用当前 `GetIsInputConst() + data_offset` 语义对应 `INTERNAL`；`FILECONSTANT` 参照老流程中按最终 `file_path` 聚合的判别语义，在打包阶段固化为 `COMBINED` 或 `INDIVIDUAL` |
| op_name | codegen 收集 const 元信息时所定位到的源 const 节点名 | 建议直接使用源节点的 `op_desc->GetName()`；默认作为 json key，便于排查，不参与 executor 地址组装 |

其中：

- `offset / size` 的静态提取承接了老 `ProcessFileConstantNode` 的能力；
- `file_name` 的规整承接了老 `SetFileConstantPath / ChangeFilePathAttr` 的语义；
- `external` 的确定承接了老 OM 中“当前 codegen const 接口 + 按最终 `file_path` 聚合判别 combined / individual”的语义。
- `op_name` 建议在 codegen 收集唯一 const 时，通过其源 const 节点的 `op_desc->GetName()` 获取；默认作为 json key 使用，仅用于提升可读性和可排查性，不作为运行时查找 key。

#### 5.2.3 三种模式的统一消费方式

本方案统一要求 codegen 生成代码都按 `constants[index]` 消费 const 地址：

- `INTERNAL`：executor 将内嵌权重块中的对应地址组装为 `constants[index]`；
- `COMBINED`：executor 将 combined 文件中的对应地址组装为 `constants[index]`；
- `INDIVIDUAL`：executor 将各个 individual 文件或用户地址组装为 `constants[index]`。

这样处理后，codegen 不再区分 internal 和 external 的地址来源，只消费统一的 const 数组接口。

### 5.3 具体修改点

本节按组件说明当前 OM2 需要修改的内容，并对每个修改点用一句话说明其承接的老 OM 能力。

#### 5.3.1 `ProgramGenerator` / codegen

`ProgramGenerator` 需要从“边生成代码边隐式识别 const”调整为“显式收集 const 元信息，再生成代码消费逻辑”。

需要修改的重点如下：

- 在 codegen 阶段显式收集唯一 const 集合，并为其分配稳定 `index`；
- 使用当前 codegen const index 作为 `index` 的唯一来源；
- 生成 const 元信息，包括 `index / external / file_name / offset / size`；
- 在全局维护 `FILECONSTANT` 变量名映射，作用与当前内嵌 const 的 `weight_offset_to_varname` 类似，但其 key 取 `FILECONSTANT` 的编译态 output offset，用于保证同一 `FILECONSTANT` 多次使用时变量名稳定且不重复声明；
- `GenConstInputs` 从生成 `GET_ADDR(total_weight_mem_ptr_, offset)` 改为生成 `constants[index]`；
- `om2_model_utils` 在获取地址表达式时，先根据源 `FILECONSTANT` 节点的 output offset 查询变量名映射，再处理当前内嵌 const 分支和普通 IO 逻辑；首版不要求为 `FILECONSTANT` 额外设置 `mem_type`，只要求能按已登记变量名正确接线；
- `Om2ModelCreate` 的接口语义从 `host_weight_mem_ptr` 改为 `constants + work_ptr`；
- `Om2Model` 内部不再拥有 const memory 和 work memory 的申请、释放职责。

一句话描述承接关系：

- 这部分承接了老 OM 编译期对 FileConst 的静态识别、唯一化和静态描述固化能力。

目标接口可表达为：

```cpp
aclError Om2ModelCreate(
    om2::Om2ModelHandle *model_handle,
    const char **bin_files,
    const void **bin_data,
    size_t *bin_size,
    int bin_num,
    void **constants,
    void *work_ptr,
    uint64_t *session_id);
```

调整后的关键语义如下：

- `constants`：外部提供的 const device 地址数组；
- `work_ptr`：外部提供的工作内存 device 地址；
- `Om2Model` 不再负责 const 权重 H2D 拷贝，也不再负责这两类内存的生命周期。

为避免 `FILECONSTANT` 在生成 load 代码时重复声明地址变量，codegen 侧需要在 `ProgramGenerator` 中维护一份与 `weight_offset_to_varname` 并行的全局映射。其语义如下：

- `weight_offset_to_varname` 继续服务当前内嵌 const；
- 新增 `fileconst_output_offset_to_varname`，用于按 `FILECONSTANT` 的编译态 output offset 复用变量名；
- 参照老 `DavinciModel::MapNodeAddressesToCombinedWeight` 的语义，当前默认 `FILECONSTANT` 只有一个输出，变量名映射直接取唯一 output offset，不再遍历 output offset 数组；
- `ProgramGenerator::ProcessLoadTask` 在处理 `FILECONSTANT` 任务时，先按唯一 output offset 预登记变量名；
- 后续 `om2_model_utils` 输入侧接线优先复用该映射中的变量名；
- 这样可以保证同一 `FILECONSTANT` 被多个 task/op 使用时，生成代码只声明一次地址变量。

#### 5.3.1.1 `Om2Model` 类和资源初始化语义变化

`Om2Model` 的资源语义需要与新接口一起调整，而不只是修改 `Om2ModelCreate` 签名。

建议保留 `total_dev_mem_ptr_` 这一成员命名，以降低代码改动面，但其语义需要改为：

- 由 executor 传入的 `work_ptr` 基址；
- 不再由 `Om2Model::InitResources` 内部申请；
- 不再由 `Om2Model::ReleaseResources` 内部释放。

权重相关语义则调整为：

- 不再依赖单一 `total_weight_mem_ptr_` 作为 const 访问基址；
- const 统一通过 `constants[]` 传入并消费；
- `Om2Model` 只保存并使用 `constants[]`，不拥有其生命周期。

因此，`InitResources / ReleaseResources` 调整后的职责应为：

- 继续初始化和释放模型内部真正创建的 stream、event、bin handle 等资源；
- 不再申请或释放 work memory；
- 不再申请或释放 const memory。

这样处理后，模型类从“内部拥有并初始化运行时大块内存”切换为“消费 executor 已准备好的运行时资源”。

#### 5.3.2 `SaveCodegenArtifacts`

`SaveCodegenArtifacts` 需要从“只保存 codegen 输出文件”调整为“保存 codegen 输出文件并回传 const 元信息”。

需要修改的重点如下：

- 调用 codegen 时接收结构化 const 元信息；
- 保存 `.so`、`.o` 等运行时产物的逻辑保持不变；
- 不在这里写 `constants.json`；
- 将 const 元信息返回给上层，交由 `SaveConstants` 统一落盘。

一句话描述承接关系：

- 这部分承接了老 OM 编译期“静态信息先准备好，再进入最终产物落盘”的中间交接能力。

#### 5.3.3 `SaveConstants`

`SaveConstants` 需要从“仅保存内嵌权重块和 `weight_size`”调整为“统一保存权重文件和 const 元信息”。

需要修改的重点如下：

- 接收 `ProgramGenerator` 生成的 const 元信息；
- 根据当前 codegen const 接口和最终打包布局确定 `file_name` 和 `external`，其中内嵌 const 沿用 `GetIsInputConst() + data_offset` 语义固化为 `INTERNAL`，`FILECONSTANT` 再参照老流程按最终 `file_path` 聚合的判别语义固化为 `COMBINED` 或 `INDIVIDUAL`；
- 按三种模式写入实际权重文件：
  - `INTERNAL`：保留内嵌权重块；
  - `COMBINED`：写一个 combined 外置权重文件；
  - `INDIVIDUAL`：写多个 individual 外置权重文件；
- 统一生成 `constants.json`，其中每个 const 条目优先以 `op_name` 作为 key，value 内写入 `file_name / index / external / offset / size`。

一句话描述承接关系：

- 这部分承接了老 OM 编译期“最终文件组织和文件名规整”的能力，并将其转为 OM2 的 archive 语义。

#### 5.3.4 哪些能力迁移自老 OM

为避免前后重复，这里集中总结本次 OM2 打包/codegen 改造承接的老 OM 能力：

| OM2 打包 / codegen 修改点 | 承接的老 OM 能力 |
|---|---|
| 唯一 const 识别与 `index` 固化 | 承接老 OM 对 FileConst 稳定处理单元的静态准备语义 |
| `offset / size` 静态提取 | 承接老 `ProcessFileConstantNode` 的静态信息提取能力 |
| `file_name` 规整 | 承接老编译期 `SetFileConstantPath / ChangeFilePathAttr` 的文件名保留语义 |
| `external` 固化 | 承接当前 codegen 的内嵌 const 接口语义以及老 OM 按最终 `file_path` 聚合判别 `COMBINED / INDIVIDUAL` 的语义 |
| 统一生成 `constants[index]` 消费代码 | 为后续 executor 承接老加载期地址落地职责提供统一入口 |

与之对应，以下能力仍保留在 executor：

- 路径恢复与绝对路径拼接；
- 用户地址处理与校验；
- 外部文件读取；
- device memory 申请；
- `constants[]` 组装与最终地址落地。

### 5.4 OM2 打包 / codegen 主流程时序图

这里先按接口视角说明当前 codegen 主链路中与本次改造直接相关的调用关系：

- 已有接口：
  - `Om2PackageHelper::SaveCodegenArtifacts`：调用 codegen 并保存 runtime 产物；
  - `Om2Codegen::Om2CodegenAndCompile`：驱动 `ProgramGenerator` 生成各类源码并完成编译；
  - `ProgramGenerator::GenerateInterfaceHeader / GenerateResourcesSource / GenerateLoadAndRunSource`：分别生成接口头、资源初始化代码和加载运行代码；
  - `ProgramGenerator::GenLoadImpl -> ProcessLoadTask -> GenConstInputs`：当前处理 const 输入的主链路。
- 新增接口语义：
  - `ProgramGenerator` 新增“收集 const 元信息”的能力，并将结果与当前 codegen const index 对齐；
  - `ProgramGenerator` 新增“维护 FILECONSTANT 变量名映射”的能力，保证生成 load 代码时变量名稳定复用；
  - `Om2Codegen::Om2CodegenAndCompile` 新增“回传 const 元信息”的能力；
  - `Om2PackageHelper::SaveConstants` 新增“消费 const 元信息并生成 constants.json”的能力。

下图只表达与本次改造直接相关的主流程细节和接口职责：

```mermaid
sequenceDiagram
    participant Save as SaveToOmModel
    participant CodegenSave as SaveCodegenArtifacts
    participant OC as Om2CodegenAndCompile
    participant PG as ProgramGenerator
    participant ConstSave as SaveConstants
    participant Zip as ZipArchiveWriter

    Save->>CodegenSave: 调用 codegen 保存运行时产物
    CodegenSave->>OC: Om2CodegenAndCompile(ge_model, ...)
    OC->>PG: GenerateInterfaceHeader()
    OC->>PG: GenerateResourcesSource()
    OC->>PG: GenerateLoadAndRunSource()
    PG->>PG: GenLoadImpl -> ProcessLoadTask -> GenConstInputs
    PG->>PG: 当前 GetIsInputConst 处理内嵌 const
    PG->>PG: 对 FILECONSTANT 补充静态收集
    PG->>PG: 维护 fileconst_output_offset_to_varname
    PG->>PG: 提取 offset / size，生成 index 和 constants[index]
    PG->>PG: ProcessLoadTask 先按 output offset 预登记 FILECONSTANT 变量名
    PG->>PG: om2_model_utils 输入链路按源 FILECONSTANT output offset 查变量名
    PG->>PG: 按当前 const 接口和最终 file_path 聚合语义确定 external
    PG-->>OC: 返回生成源码 + const 元信息
    OC-->>CodegenSave: 返回产物路径 + const 元信息
    CodegenSave->>Zip: 写入 .so / .o 等运行时文件
    CodegenSave-->>Save: 返回 const 元信息
    Save->>ConstSave: SaveConstants(..., const_metas)
    ConstSave->>ConstSave: 按最终布局落盘并确定 file_name / external
    ConstSave->>Zip: 写入权重文件与 constants.json
```

## 6. Executor 侧设计

本章只描述运行时加载侧需要新增或修改的接口、模块和主流程，不再重复展开第 5 章已经说明的打包 / codegen 细节。executor 的职责是消费 `model_meta.json` 与 `constants.json` 中已固化的静态信息，将其转换为真实的 `work_ptr` 和 `constants[]`，再调用新的 `Om2ModelCreate`。  
本章默认 executor 不再依赖图侧 `OpDesc(FILECONSTANT)` 解析能力，外置权重完整路径统一通过 `model_data.weight_path/om_path + file_name` 恢复。

### 6.1 executor 新接口

OM2 模型加载参数继续以 `Om2ModelLoadArg` 为入口，但其语义从“只传内嵌权重和工作内存”扩展为“统一承接外部传入资源”。

```cpp
struct Om2ModelLoadArg {
  void *work_ptr = nullptr;
  size_t mem_size = 0U;
  void *weight_ptr = nullptr;
  size_t weight_size = 0U;
  RtSession *rt_session = nullptr;
  std::vector<ge::FileConstantMem> file_constant_mems;
  bool need_clear_dfx_cache = false;
};
```

其中：

- `work_ptr / mem_size`：外部传入 IO/FM 内存；
- `weight_ptr / weight_size`：外部传入的内置权重 host 内存；executor 仍需执行一次 H2D，再将拷贝后的 device base 用于 `INTERNAL` const 组装；
- `file_constant_mems`：外部传入外置权重的 device memory，按 `file_name` 建立映射；
- `rt_session`：沿用现有运行时会话；
- `need_clear_dfx_cache`：沿用现有调试配置。

为支撑该语义，executor 内部建议新增两类处理入口：

```cpp
Status PrepareWorkMemory(const Om2ModelLoadArg &load_arg,
                         const JsonFile &model_meta,
                         void *&work_ptr,
                         bool &is_inner_alloc);

Status PrepareConstants(const ge::ModelData &model_data,
                        const Om2ModelLoadArg &load_arg,
                        const JsonFile &constants_json,
                        std::vector<void *> &constants,
                        WeightResourceHolder &holder);
```

其中：

- `PrepareWorkMemory` 负责 IO/FM 内存的来源判定、大小校验和内部申请；
- `PrepareConstants` 负责解析并分类 `constants.json`，再通过三个 helper 统一组装 `constants[index]`；
- `PrepareInternalConsts` 负责 `INTERNAL` 的 host weight H2D 和 `base + offset` 回填；
- `PrepareCombinedConsts` 负责 `COMBINED` 的串行整文件加载和 `combined base addr` 复用；
- `PrepareIndividualConsts` 负责 `INDIVIDUAL` 的用户内存路径，以及内部维护场景下基于 `ThreadPool` 的节点级并发文件加载。
- 三类 helper 组合后，executor 需要支持混合资源场景：同一模型内同时存在 `INTERNAL / COMBINED / INDIVIDUAL`，且 `work_ptr`、内置权重和外置权重可以分别选择外部传入或内部维护。

### 6.2 老接口改动

本次 executor 侧改造的核心是 `CreateFunc/Om2ModelCreate` 语义变化，以及由此带来的加载链路调整。

#### 6.2.1 `Om2ModelCreate`

旧接口形态：

```cpp
Om2Model *Om2ModelCreate(const char **bin_files,
                         const void **bin_data,
                         size_t *bin_size,
                         size_t bin_num,
                         void *host_weight_mem_ptr,
                         uint64_t *session_id);
```

新接口形态：

```cpp
Om2Model *Om2ModelCreate(const char **bin_files,
                         const void **bin_data,
                         size_t *bin_size,
                         size_t bin_num,
                         void **constants,
                         void *work_ptr,
                         uint64_t *session_id);
```

变化点如下：

- 删除 `host_weight_mem_ptr`；
- 新增 `constants`；
- 新增 `work_ptr`；
- executor 先准备资源，再调用 create func；
- `Om2Model` 不再内部拥有 IO/FM 和 const memory 的申请/释放职责。

对应到 `Om2Model` 类本身：

- `total_dev_mem_ptr_` 可继续保留成员命名，但其语义改为 executor 外部传入的 `work_ptr` 基址；
- const 访问统一走 `constants[]`，不再依赖 `total_weight_mem_ptr_`；
- `InitResources / ReleaseResources` 只管理模型内部创建的资源，不管理外部传入的 work / const memory。

#### 6.2.2 `LoadOm2ExecutorFromData`

旧签名：

```cpp
std::unique_ptr<Om2ModelExecutor> LoadOm2ExecutorFromData(
    ge::ModelData &model_data,
    ge::graphStatus &error_code);
```

新签名：

```cpp
std::unique_ptr<Om2ModelExecutor> LoadOm2ExecutorFromData(
    ge::ModelData &model_data,
    const Om2ModelLoadArg &load_arg,
    ge::graphStatus &error_code);
```

变化点如下：

- 将 `Om2ModelLoadArg` 显式传入 executor；
- executor 按 `load_arg` 判定资源来源是“外部传入”还是“内部维护”；
- `ParseModel` 结束后不再直接把 host 权重传给 create func，而是进入 `PrepareWorkMemory + PrepareConstants`。

### 6.3 OM2 的 C 接口改动

OM2 路径的对外入口仍通过 ACL `loadWithConfig` 进入，但其承接的资源语义发生变化。上层在 OM2 路径中组装并传入 `Om2ModelLoadArg`，再经 `ge_executor` 路由到 OM2 executor。

#### 6.3.1 与 `ge_executor.h::ModelLoadArg` 的对应关系

| ge_executor.h::ModelLoadArg | Om2ModelLoadArg | 说明 |
|-----|-----|------|
| void *work_ptr, size_t mem_size | 直接保留 | 工作内存配置 |
| void *weight_ptr, size_t weight_size | 直接保留 | 内嵌权重 device 内存配置 |
| RtSession *rt_session | 直接保留 | 运行时会话 |
| bool need_clear_dfx_cache | 直接保留 | 调试配置 |
| std::vector<FileConstantMem> file_constant_mems | 直接保留 | 外置权重的用户内存配置 |

其中 `FileConstantMem` 来自 `ge_types.h`：

```cpp
struct FileConstantMem {
  std::string file_name;
  const void *device_mem;
  size_t mem_size;
};
```

#### 6.3.2 C 接口层的语义变化

- `loadWithConfig` 传入 `work_ptr/mem_size` 时，表示 IO/FM 内存由外部维护；
- `loadWithConfig` 传入 `weight_ptr/weight_size` 时，表示外部提供内置权重 device 内存；executor 仍需将 `ParseModel` 解出的 host 权重拷贝到该 device 基址，不能把 `weight_ptr` 当作 host buffer 解释；
- `loadWithConfig` 传入 `file_constant_mems` 时，表示外置权重 device memory 由外部维护；
- 当对应字段为空时，executor 按 `model_meta.json` 和 `constants.json` 在内部申请并维护资源。
- ACL 到 OM2 的资源配置行为需要与 OM 保持一致；
- 若 OM 路径下未设置用户外置权重内存，则 OM2 路径也不得引入不同的默认用户内存语义；
- 对于同一类参数错误、配置错误和资源错误，OM2 需要与 OM 保持一致的错误码返回。

为支撑 IO/FM 内存的来源判定，需要在 `model_meta.json` 中新增：

- `work_size`

其语义如下：

- 内部维护场景：executor 通过 rt 内存申请接口根据 `work_size` 申请 IO/FM 内存；
- 外部传入场景：executor 校验 `load_arg.mem_size >= work_size` 并直接使用 `work_ptr`。

对于外置权重目录，executor 侧沿用老流程中的恢复规则：

- 若 `model_data.weight_path` 非空，则优先使用其真实路径作为 `weight_dir`；
- 否则从 `model_data.om_path` 推导 `weight_dir = dirname(om_path) + "/weight/"`。

后续外置权重文件读取统一使用：

- `real_path = weight_dir + file_name`

因此 `constants.json` 中保存的 `file_name` 可以同时作为：

- 用户传入 `file_constant_mems` 的查找 key；
- executor 做文件读取时的路径拼接输入。

### 6.4 FileConst 模块处理

executor 侧建议新增独立 `FileConst` 模块，由 executor 调用其接口处理所有 `external != INTERNAL` 的 const。该模块承接老 `DavinciModel` 中依赖加载输入和运行时资源的动态能力，但不再承担静态信息提取职责。

#### 6.4.1 模块职责

`FileConst` 模块负责：

- 根据 `model_data.weight_path/om_path` 恢复外置权重目录；
- 根据 `file_name` 恢复真实文件路径；
- 将 `file_constant_mems` 转为 `file_name -> user device mem` 映射；
- 处理 `COMBINED / INDIVIDUAL` 的内部维护和外部传入场景；
- 返回单个 const 对应的最终 device 地址。

`FileConst` 模块不负责：

- `index / external / file_name / offset / size` 的静态提取；
- 图侧 `OpDesc(FILECONSTANT)` 解析；
- codegen / 打包逻辑。

#### 6.4.2 模块接口

建议对外提供如下内部接口：

```cpp
Status BuildUserFileConstMemMap(const std::vector<ge::FileConstantMem> &file_constant_mems,
                                std::map<std::string, ge::FileConstantMem> &file_name_to_mem);

Status ResolveFileConstWeightDir(const ge::ModelData &model_data,
                                 std::string &weight_dir);

Status ResolveFileConstFilePath(const std::string &weight_dir,
                                const std::string &file_name,
                                std::string &file_path);

Status PrepareExternalConst(const Om2ConstMeta &const_meta,
                            const FileConstContext &ctx,
                            void *&const_addr);

Status HandleCombinedConst(const Om2ConstMeta &const_meta,
                           const FileConstContext &ctx,
                           void *&const_addr);

Status HandleIndividualConst(const Om2ConstMeta &const_meta,
                             const FileConstContext &ctx,
                             void *&const_addr);

Status ReadFileSliceToHost(const std::string &file_path,
                           size_t offset,
                           size_t size,
                           char *buffer);

Status CopyFileSliceToDevice(void *dev_ptr,
                             const std::string &file_path,
                             size_t offset,
                             size_t size);
```

这些接口的职责分别如下：

- `BuildUserFileConstMemMap`：参照老 `DavinciModel::SetFileConstantUserDeviceMem` 建立 `file_name -> user mem` 映射；
- `ResolveFileConstWeightDir`：优先基于 `model_data.weight_path` 恢复外置权重目录；若为空则按 `dirname(model_data.om_path) + "/weight/"` 推导；
- `ResolveFileConstFilePath`：通过 `weight_dir + file_name` 恢复真实路径；
- `PrepareExternalConst`：单个外置 const 的统一入口，内部按 `COMBINED / INDIVIDUAL` 分流；
- `HandleCombinedConst`：承接老 `HandleCombinedWeights / MapNodeAddressesToCombinedWeight`，内部维护场景按文件维度串行加载一次并复用 combined base addr；
- `HandleIndividualConst`：承接老 `HandleIndividualWeights`，若后续补充并发优化，`ThreadPool` 应优先落在该路径，对齐老 `InitNodes -> InitFileConstant` 的节点级文件拷贝语义；
- `ReadFileSliceToHost / CopyFileSliceToDevice`：从 `FileConstantUtils` 中择出的加载期轻量能力。

#### 6.4.3 与老 `DavinciModel` 的迁移关系

`FileConst` 模块承接的老能力如下：

- `BuildUserFileConstMemMap`
  - 承接 `SetFileConstantUserDeviceMem`
- `HandleCombinedConst`
  - 承接 `HandleCombinedWeights`
- `HandleIndividualConst`
  - 承接 `HandleIndividualWeights`
- 用户内存按 `file_name` 查找并按 `offset/size` 校验
  - 承接 `GetUserDeviceMemForFileConstant`
- executor 遍历 `constants.json` 并回填 `constants[index]`
  - 承接老加载期地址落地职责
- 外置权重地址缺失、大小不足和路径恢复失败时的错误语义
  - 需要与老 OM 保持一致的错误码类别

#### 6.4.4 依赖分析

executor / `FileConst` 模块的依赖建议如下：

| 依赖 | 类型判断 | 当前用途 | 首版是否引入 | 说明 |
|------|----------|----------|--------------|------|
| `ge::FileConstantMem` | 纯头文件 / 类型定义 | 承接 `file_constant_mems`，建立用户内存映射 | 是 | 轻依赖 |
| `JsonFile` | 头文件内联实现 | 读取 `model_meta.json`、`constants.json` | 是 | 轻依赖 |
| runtime memory / memcpy 接口 | 运行时接口依赖 | H2D、device 地址处理、内部内存申请 | 是 | executor 天然依赖，内部维护场景统一通过 rt 接口申请 |
| 路径/文件 helper | 轻实现依赖 | 权重目录恢复、文件存在性检查、路径拼接 | 是 | 建议收敛为小 helper |
| `FileConstantUtils` 中择出的轻量能力 | 可裁剪实现依赖 | 文件切片读取、文件切片 H2D | 是 | 不直接依赖整类 |
| `ThreadPool` | 实现依赖 | 预留给 `INDIVIDUAL` 内部维护路径的并发文件加载优化 | 可选 | `GE context / error_manager` 依赖可接受；不用于 `COMBINED` 的主路径实现 |
| `TensorUtils` | 实现依赖 | 仅在运行时需要重新计算 tensor size 时使用 | 否 | `size` 已由 json 固化 |
| `TypeUtils` | 实现依赖 | 类型转换辅助 | 否 | 首版不需要 |

其中：

- executor 不再依赖图侧 `AttrUtils / OpDescUtils / NodeUtils / ComputeGraph`；
- 完整路径通过 `file_name + model_data.weight_path/om_path` 恢复；
- 内部维护场景统一通过 rt 内存申请 / 释放接口处理，不再依赖 `MemManager`。

依赖引入计划如下：

- `ge::FileConstantMem`、`JsonFile`
  - 直接在 OM2 executor / `FileConst` 模块中引头文件即可，不需要额外增加独立实现源文件；
- runtime memory / memcpy 接口、路径/文件 helper
  - 直接在实现文件中引头文件，并在 `runtime/om2/CMakeLists.txt` 中补齐对应依赖；
  - 内部维护场景的 work memory、内置权重 device buffer 和外置权重 device buffer 统一通过 rt 接口申请；
- `ThreadPool`
  - 如需补充与老 `DavinciModel::InitNodes -> InitFileConstant` 更接近的并发优化，可通过在 `runtime/om2/CMakeLists.txt` 中补充对应依赖并在实现文件中引入头文件的方式接入；
  - 该能力优先用于 `INDIVIDUAL` 的内部维护路径，不进入 `COMBINED` 的主路径实现；
- `FileConstantUtils` 中择出的轻量能力
  - 不直接依赖整类；
  - 将加载期真正需要的文件切片读取与拷贝能力收敛到 OM2 侧 helper 或 `FileConst` 模块内部，再通过修改 `runtime/om2/CMakeLists.txt` 和引头文件接入；

### 6.5 executor 主流程图

下图从 ACL `loadWithConfig` 入口开始，描述 executor 在 IO/FM 内存、内置权重和外置权重三类资源上的统一处理流程。图中只展开与本次方案直接相关的主链路。

```mermaid
sequenceDiagram
    participant ACL as ACL
    participant GE as GEExecutor
    participant EXE as Om2Executor
    participant FC as FileConst
    participant CRT as ModelCreate

    ACL->>GE: loadWithConfig with Om2ModelLoadArg
    GE->>EXE: LoadOm2ExecutorFromData
    EXE->>EXE: ParseModel and read json files
    EXE->>EXE: Extract codegen so and internal weight host buffer

    EXE->>EXE: PrepareWorkMemory
    alt external work_ptr
        EXE->>EXE: validate mem_size and use work_ptr
    else internal work_ptr
        EXE->>EXE: allocate work_ptr by rt api
    end

    EXE->>EXE: PrepareConstants
    EXE->>FC: BuildUserFileConstMemMap
    EXE->>FC: ResolveFileConstWeightDir
    loop for each const in constants.json
        alt INTERNAL
            EXE->>EXE: use parsed host weight from archive
            EXE->>EXE: copy host weight to external or internal device weight buffer
            EXE->>EXE: fill constants by base plus offset
        else COMBINED
            EXE->>FC: PrepareExternalConst
            FC->>FC: load combined file or use user memory
            FC-->>EXE: return const device addr
        else INDIVIDUAL
            EXE->>FC: PrepareExternalConst
            FC->>FC: load individual file or use user memory
            FC-->>EXE: return const device addr
        end
    end

    EXE->>CRT: Om2ModelCreate with constants and work_ptr
    Note right of CRT: work_ptr maps to total_dev_mem_ptr_
    Note right of CRT: constants[] is the only const input
```

该流程中的关键点如下：

- IO/FM 内存由 `model_meta.work_size + load_arg.work_ptr/mem_size` 共同决定来源和校验逻辑；
- `INTERNAL` const 始终以 `ParseModel` 解出的 host 权重为源；若外部传入 `weight_ptr`，则拷贝到该外部 device 基址，否则由 executor 内部申请 device weight buffer 后执行 H2D；
- `COMBINED / INDIVIDUAL` const 统一委托 `FileConst` 模块处理；
- executor 最终统一组装 `constants[index]`，不再依赖图侧静态信息。

## 7. 下一步

1. 细化 `ProgramGenerator` 如何显式收集 const 元信息；
2. 细化 `SaveCodegenArtifacts` 和 `SaveConstants` 之间的元信息传递形态；
3. 细化 executor 如何消费 `constants.json` 并组装最终 `constants[]`。
