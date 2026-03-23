# ATC离线编译自定义算子增强方案设计（V1）

- 日期：2026-03-22
- 状态：已评审（待实现）
- 适用范围：GE/ATC 离线编译（原始模型 -> OM）
- 关联目标：支持包含自定义算子的模型在 ATC 场景下稳定编译与加载执行

---

## 1. 背景与问题定义

当前代码路径已经具备以下能力：

1. ATC阶段可加载自定义算子相关 so，并触发静态注册（`PreProcessForCustomOp` + `LoadCustomOpLib`）。
2. OM中已有 `so_bins` 分区能力，用于落盘算子相关 so 二进制。
3. 加载阶段存在 host env 校验（`host_env_os/host_env_cpu` 与当前环境匹配检查）。

但仍缺少“自定义 kernel bin 数据”在 OM 中的统一承载与恢复机制。目标是补齐该缺口：

- 新增 `custom_kernels` 分区保存自定义 kernel bin 数据。
- 由自定义算子自身负责序列化/反序列化，GE仅做透传与调度。

---

## 2. 设计目标与非目标

### 2.1 目标

1. 保持 ATC 现有自定义 so 加载与注册主流程不变。
2. 保持 `so_bins` 分区逻辑不变（继续承载 so）。
3. 新增 `custom_kernels` 分区，承载自定义算子序列化后的 kernel 数据。
4. 自定义算子侧新增接口命名固定为：
   - `Serialize`
   - `Deserialize`
5. 加载顺序明确为：先 `so_bins`，后 `custom_kernels`。
6. 支持单架构 OM（不支持 fat OM）。
7. **V1 不新增任何 ATC 参数**，沿用当前环境变量驱动方式。

### 2.2 非目标（V1不做）

1. 不在 `so_bins` 中新增 per-so 架构标签字段。
2. 不在 `so_bins` 中新增 per-so checksum 校验字段。
3. 不改造为多架构同包（fat OM）。
4. 不引入新的 ATC 命令行参数用于 custom so/kernel 指定。

---

## 3. 需求约束（已确认）

1. **ATC 入口参数保持兼容**：不新增 custom-op 离线编译参数；配置来源仅环境变量（沿用现网机制）。

2. **职责边界明确**：
   - **GE 职责**：定义 `CustomKernelItemHeader` 结构体、解析 header 和 kernel_name、路由到对应算子
   - **算子职责**：定义 kernel_bin 的内部格式、实现 `Serialize/Deserialize` 方法
   - **关键点**：GE 不解析 kernel_bin 的内容，这是算子的私有格式

3. **`CustomKernelItemHeader` 字段定义**（位于 `inc/framework/common/types.h`）：
   ```cpp
   struct CustomKernelItemHeader {
     uint32_t magic;        // 0x4B43534B ("KCSK")
     uint32_t name_len;     // kernel_name 长度（字节）
     uint32_t bin_len;      // kernel_bin 长度（字节）
   };
   ```

4. **分区格式**：
   - 格式：`[CustomKernelItemHeader][kernel_name][kernel_bin]` 重复多次
   - Header 由 GE 构造，kernel_bin 由算子 `Serialize` 产出
   - GE 负责拼接所有 entry，但不解析 kernel_bin 内容

5. **保存策略**：
   - **只保存图中实际使用的算子**：遍历主图和所有子图，收集实际使用的自定义算子类型
   - **按类型去重**：使用 `std::set<std::string>` 自动去重，同一类型只序列化一次
   - **序列化粒度**：类型级别（Type-level），相同类型的多个节点实例共享同一份序列化数据

6. **加载策略**：
   - GE 解析 header 和 kernel_name，根据 kernel_name 路由到对应算子
   - 调用算子的 `Deserialize` 方法，传入该算子的 kernel_bin 数据
   - **严格错误处理**：算子不存在或类型不匹配时返回 `GRAPH_FAILED`，确保环境一致性

7. **反序列化产物生命周期**：由算子自行管理。

8. **交叉编译场景**：继续依赖现有 host env 机制保证目标架构一致性。

---

## 4. 现状调用链（关键点）

### 4.1 编译期（ATC）

1. `GenerateOmModel` 为离线编译主入口。
   位置：`api/atc/main_impl.cc`
2. 先执行自定义 op 预处理与 so 加载：
   - `OpLibRegistry::GetInstance().PreProcessForCustomOp()`
   - `LoadCustomOpLib(true)`
3. so 加载后触发静态注册：
   - `CustomOpCreatorRegister::CustomOpCreatorRegister(...)`
   - `RegisterCustomOpCreator(...)`

### 4.2 编译产物落盘（OM）

1. `ModelHelper::SaveToOmModel(...)` 组织 OM 分区写入。
   位置：`base/common/helper/model_helper.cc`
2. 当前 `so_bins` 已在 `SaveSoStoreModelPartitionInfo(...)` 中写入。
3. V1 在该阶段新增 `custom_kernels` 分区写入。

### 4.3 加载期

1. `ModelHelper::GenerateGeRootModel(...)` 中先 `LoadOpSoBin(...)`。
2. V1 在其后新增 `LoadCustomKernels(...)`，保证先有 so 符号再反序列化 kernel 数据。

---

## 5. Payload格式归属方案对比（关键设计决策）

### 5.1 方案A：GE定义统一header（**当前选择**）

**设计**：
- GE 在代码中定义 `CustomKernelItemHeader{magic,name_len,bin_len}`（位于 `inc/framework/common/types.h`）。
- GE 负责解析 header 和 kernel_name 进行路由。
- GE **不解析** kernel_bin 的内容，这是算子的私有格式。
- 自定义算子 `Serialize` 只需返回 kernel_bin 数据，header 由 GE 构造。

**优点**：
- 格式统一，GE 可做完整性校验（magic 值验证）。
- 路由逻辑清晰（基于 kernel_name）。
- 职责边界明确：GE 负责路由，算子负责序列化内容。

**职责边界**：
- **GE 的职责**：定义 header 结构、解析 header、读取 kernel_name、路由到对应算子
- **算子的职责**：定义 kernel_bin 的内部格式、实现 Serialize/Deserialize

**关键点**：GE 不关心也不解析 kernel_bin 的内容，这是算子的私有格式。

---

### 5.2 方案B：完全由算子自治（备选）

**设计**：
- GE **不定义** header 结构。
- 自定义算子 `Serialize` 输出任意格式 buffer（可自行定义 header）。
- GE 只做：
  1. 编译期：拼接所有算子的 buffer 写入 `custom_kernels` 分区。
  2. 加载期：读取整个分区，调用"自定义算子加载器"统一入口。
  3. 由加载器内部解析并分发到各算子 `Deserialize`。

**优点**：
- GE 真正只透传，不感知内容。
- 算子格式完全自由。

**缺点**：
- 需要一个"自定义算子加载器"角色负责分区内路由。
- 或要求算子社区约定统一格式（但不由 GE 强制）。

---

## 6. 总体方案（基于方案A）

### 6.1 职责边界

**GE 的职责**：
- 定义 `CustomKernelItemHeader` 结构体（在 `inc/framework/common/types.h`）
- 解析 header 中的 magic、name_len、bin_len 字段
- 读取 kernel_name 字符串
- 根据 kernel_name 创建对应的算子实例（`CustomOpFactory::CreateCustomOp`）
- 检测算子是否支持序列化（`dynamic_cast<SerializableCustomOp*>`）
- 将 kernel_bin 数据透传给算子的 `Deserialize` 方法

**算子的职责**：
- 定义自己的序列化格式（kernel_bin 的内部结构）
- 实现 `Serialize` 方法，将内部状态序列化为 `std::vector<uint8_t>`
- 实现 `Deserialize` 方法，从 `const uint8_t*` 和 `size_t len` 恢复内部状态

**关键点**：GE 不关心也不解析 kernel_bin 的内容，这是算子的私有格式。

### 6.2 接口层（自定义算子侧）

**类型层次设计**：

```mermaid
classDiagram
    class BaseCustomOp {
        <<abstract>>
        +Execute(ctx)* graphStatus
        +~BaseCustomOp()
    }

    class SerializableCustomOp {
        +Execute(ctx)* graphStatus
        +Serialize(out) graphStatus
        +Deserialize(data, len) graphStatus
        +~SerializableCustomOp()
    }

    class EagerExecuteOp {
        <<abstract>>
        +Execute(ctx)* graphStatus
    }

    class UserCustomOp1 {
        +Execute(ctx) graphStatus
    }

    class UserCustomOp2 {
        +Execute(ctx) graphStatus
        +Serialize(out) graphStatus
        +Deserialize(data, len) graphStatus
    }

    BaseCustomOp <|-- SerializableCustomOp : 继承
    BaseCustomOp <|-- EagerExecuteOp : 继承
    BaseCustomOp <|-- UserCustomOp1 : 旧算子(仅执行)
    SerializableCustomOp <|-- UserCustomOp2 : 新算子(可序列化)

    note for BaseCustomOp "最小执行接口\n保持向后兼容"
    note for SerializableCustomOp "可序列化能力基类\nGE透传payload"
    note for UserCustomOp1 "不参与custom_kernels\n序列化/反序列化"
    note for UserCustomOp2 "参与custom_kernels\n序列化/反序列化"
```

**接口说明**：

- `graphStatus Serialize(std::vector<uint8_t> &out)`
  - 输出该算子对应的自定义 kernel 序列化数据（kernel_bin）。
  - 算子自主定义 kernel_bin 的内部格式，GE 不解析。
  - 默认实现返回 `GRAPH_SUCCESS`（空操作）。
- `graphStatus Deserialize(const uint8_t *data, size_t len)`
  - 输入来自 `custom_kernels` 分区的 kernel_bin 数据片段。
  - 算子自主解析 kernel_bin 格式并恢复内部状态。
  - 反序列化资源（文件、内存、映射句柄等）由算子自身管理。
  - 默认实现返回 `GRAPH_SUCCESS`（空操作）。

### 6.3 Custom Kernels 分区格式

**分区整体布局**：
```
[Entry 1: CustomKernelItemHeader][kernel_name_1][kernel_bin_1]
[Entry 2: CustomKernelItemHeader][kernel_name_2][kernel_bin_2]
...
[Entry N: CustomKernelItemHeader][kernel_name_N][kernel_bin_N]
```

**CustomKernelItemHeader 结构体定义**（位于 `inc/framework/common/types.h`）：
```cpp
struct CustomKernelItemHeader {
  uint32_t magic;        // 0x4B43534B ("KCSK")
  uint32_t name_len;     // kernel_name 长度（字节）
  uint32_t bin_len;      // kernel_bin 长度（字节）
};
```

**字段说明**：
- `magic`：固定值 0x4B43534B，用于校验数据完整性
- `name_len`：kernel_name 字符串的长度（不包含 null terminator）
- `bin_len`：kernel_bin 数据的长度
- `kernel_name`：算子名称字符串（name_len 字节，不 null-terminated）
- `kernel_bin`：算子的序列化数据（bin_len 字节，**格式由算子自定义，GE 不解析**）

### 6.4 SO_BINS 分区（算子 so 文件）

**分区用途**：
- 存储算子的动态库文件（.so 文件）
- 包含内置算子和自定义算子的 so 文件
- 支持三种 SoBinType：SpaceRegistry、OpMasterDevice、Autofuse

**自定义算子 so 文件收集机制**：

自定义算子的 so 文件与内置算子使用**完全相同的收集和保存机制**，通过环境变量驱动的路径扫描方式收集。

**路径扫描优先级**（由 `PluginManager::GetPackageSoPath` 定义）：
```cpp
// 优先级从高到低：
// 1. ASCEND_CUSTOM_OPP_PATH（自定义算子包路径，最高优先级）
// 2. ASCEND_OPP_PATH/vendors/厂商名（第三方算子包）
// 3. ASCEND_OPP_PATH/built-in（内置算子包，最低优先级）
```

**自定义算子目录结构要求**：
```
$ASCEND_CUSTOM_OPP_PATH/
├── op_proto/lib/{os}/{cpu}/
│   └── libcustom_ops_proto_rt2.0.so    ← op_proto so 文件
├── op_impl/ai_core/tbe/op_tiling/lib/{os}/{cpu}/
│   └── libcustom_ops_master_rt2.0.so   ← op_master so 文件
└── version.info                         ← 版本信息文件
    └── compiler_version=1.0.0
```

**OpSoStore 数据结构**：
```
SoStoreHead (4 bytes)
  └─ so_num: uint32_t

[SoStoreItemHead + so_name + vendor_name + bin_data] × N
  └─ SoStoreItemHead (12 bytes)
     ├─ magic: uint32_t (0x5D776EFD)
     ├─ so_name_len: uint16_t
     ├─ so_bin_type: uint16_t (SpaceRegistry=0, OpMasterDevice=1, Autofuse=2)
     ├─ vendor_name_len: uint32_t
     └─ bin_len: uint32_t
```

**与内置算子的区别**：

| 特性 | 内置算子 | 自定义算子 |
|------|---------|-----------|
| **路径来源** | `ASCEND_OPP_PATH/built-in` | `ASCEND_CUSTOM_OPP_PATH` |
| **扫描优先级** | 最低（第3优先级） | 最高（第1优先级） |
| **版本号记录** | 不记录 | 记录到 `custom_compiler_versions_` |
| **路径判断** | `vendors[i].find("built-in") != npos` | `vendors[i].find("built-in") == npos` |
| **收集机制** | 完全相同 | 完全相同 |

### 6.5 CUSTOM_KERNELS 分区（算子序列化数据）

**分区用途**：
- 存储自定义算子的序列化数据（kernel bin）
- 由算子自定义格式，GE 仅透传
- 用于恢复算子的内部状态

**分区格式**：
```
[Entry 1: CustomKernelItemHeader][kernel_name_1][kernel_bin_1]
[Entry 2: CustomKernelItemHeader][kernel_name_2][kernel_bin_2]
...
[Entry N: CustomKernelItemHeader][kernel_name_N][kernel_bin_N]
```

**CustomKernelItemHeader 结构体定义**（位于 `inc/framework/common/types.h`）：
```cpp
struct CustomKernelItemHeader {
  uint32_t magic;        // 0x4B43534B ("KCSK")
  uint32_t name_len;     // kernel_name 长度（字节）
  uint32_t bin_len;      // kernel_bin 长度（字节）
};
```

**字段说明**：
- `magic`：固定值 0x4B43534B，用于校验数据完整性
- `name_len`：kernel_name 字符串的长度（不包含 null terminator）
- `bin_len`：kernel_bin 数据的长度
- `kernel_name`：算子名称字符串（name_len 字节，不 null-terminated）
- `kernel_bin`：算子的序列化数据（bin_len 字节，**格式由算子自定义，GE 不解析**）

### 6.6 分区层（GE侧）

**保存流程时序图**（整合 SO_BINS 和 CUSTOM_KERNELS）：

```mermaid
sequenceDiagram
    participant ATC as ATC编译器
    participant MH as ModelHelper
    participant PM as PluginManager
    participant OSS as OpSoStore
    participant COF as CustomOpFactory
    participant SCO as SerializableCustomOp
    participant OM as OmFileSaveHelper

    ATC->>MH: SaveToOmModel(ge_model)

    rect rgb(240, 248, 255)
    Note over MH,OM: SO_BINS 分区保存流程
    MH->>MH: SaveSoStoreModelPartitionInfo()

    MH->>PM: GetPackageSoPath(vendors)
    Note over PM: 按优先级收集路径：<br/>1. ASCEND_CUSTOM_OPP_PATH<br/>2. ASCEND_OPP_PATH/vendors<br/>3. ASCEND_OPP_PATH/built-in
    PM-->>MH: vendors 列表

    MH->>MH: GetSoBinData(cpu_info, os_info)

    loop 遍历每个 vendor 路径
        MH->>MH: 扫描 op_proto/lib/{os}/{cpu}
        MH->>MH: 扫描 op_impl/.../op_tiling/lib/{os}/{cpu}

        loop 遍历每个 .so 文件
            MH->>MH: GetBinDataFromFile(so_path)
            MH->>OSS: AddKernel(OpSoBin)
            Note over OSS: 添加到 OpSoStore<br/>记录 so_name, vendor_name, bin_data
        end

        alt 是自定义算子包（非 built-in）
            MH->>MH: 记录 compiler_version
            Note over MH: 保存到 custom_compiler_versions_
        end
    end

    MH->>OSS: Build()
    Note over OSS: 构建 SO_BINS 二进制数据
    OSS-->>MH: 二进制数据

    MH->>OM: SaveModelPartition(SO_BINS, data, size)
    OM-->>MH: SUCCESS
    end

    rect rgb(255, 250, 240)
    Note over MH,OM: CUSTOM_KERNELS 分区保存流程
    MH->>MH: SaveCustomKernelsPartition(ge_root_model)

    Note over MH: 遍历主图和所有子图<br/>收集实际使用的自定义算子类型
    MH->>MH: 遍历 ge_root_model->GetRootGraph()
    MH->>MH: 遍历 ge_root_model->GetSubgraphInstanceNameToModel()

    loop 遍历每个图的所有节点
        MH->>MH: node->GetType()
        MH->>COF: IsExistOp(op_type)
        alt 是自定义算子
            Note over MH: 记录到 used_custom_op_types (set 去重)
        end
    end

    alt used_custom_op_types 为空
        Note over MH: 没有使用任何自定义算子<br/>直接返回成功
    end

    loop 遍历每个实际使用的算子类型
        MH->>COF: CreateCustomOp(op_type)
        COF-->>MH: BaseCustomOp*

        MH->>MH: dynamic_cast<SerializableCustomOp*>
        alt 是 SerializableCustomOp
            MH->>SCO: Serialize(kernel_bin)
            SCO-->>MH: kernel_bin (算子自定义格式)
            Note over SCO: 算子自主定义 kernel_bin 格式<br/>GE 不解析
            MH->>MH: 构造 CustomKernelItemHeader
            Note over MH: magic = 0x4B43534B<br/>name_len = op_type.size()<br/>bin_len = kernel_bin.size()
            MH->>MH: merged_kernels.append([header][op_type][kernel_bin])
        else 是普通 BaseCustomOp
            Note over MH: 跳过，不参与序列化
        end
    end

    alt merged_kernels 非空
        MH->>OM: SaveModelPartition(CUSTOM_KERNELS, data, size)
        OM-->>MH: SUCCESS
    else merged_kernels 为空
        Note over MH: 跳过分区写入
    end
    end

    MH->>MH: SaveTilingData()
    Note over MH: 保存 TILING_DATA 分区
```

**SO_BINS 分区写入策略**：
1. **路径收集**（`GetPackageSoPath`）：
   - 按优先级收集 vendor 路径：
     - 第1优先级：`ASCEND_CUSTOM_OPP_PATH`（自定义算子包）
     - 第2优先级：`ASCEND_OPP_PATH/vendors/厂商名`（第三方算子包）
     - 第3优先级：`ASCEND_OPP_PATH/built-in`（内置算子包）

2. **so 文件扫描**（`GetSoBinData`）：
   - 对每个 vendor 路径，扫描以下目录：
     - `op_proto/lib/{os}/{cpu}/` - 扫描 op_proto so 文件
     - `op_impl/ai_core/tbe/op_tiling/lib/{os}/{cpu}/` - 扫描 op_master so 文件
   - 对于自定义算子包（非 built-in 路径）：
     - 记录 `compiler_version` 到 `custom_compiler_versions_`
     - 用于后续写入模型属性

3. **so 文件加载**（`LoadAndStoreOppSo`）：
   - 读取每个 .so 文件的二进制数据（`GetBinDataFromFile`）
   - 提取 so_name 和 vendor_name（从路径分割）
   - 创建 `OpSoBin` 对象（包含 so_name, vendor_name, bin_data, bin_len, so_bin_type）
   - 添加到 `OpSoStore`（`op_so_store_.AddKernel()`）

4. **构建与写入**：
   - 调用 `op_so_store_.Build()` 构建 SO_BINS 二进制数据
   - 调用 `SaveModelPartition(SO_BINS, data, size)` 写入 OM 文件

**CUSTOM_KERNELS 分区写入策略**：
1. **收集图中实际使用的自定义算子**：
   - 遍历主图（`ge_root_model->GetRootGraph()`）的所有节点
   - 遍历所有子图（`ge_root_model->GetSubgraphInstanceNameToModel()`）的所有节点
   - 对每个节点，获取其算子类型（`node->GetType()`）
   - 检查是否为已注册的自定义算子（`CustomOpFactory::IsExistOp()`）
   - 使用 `std::set` 收集算子类型并自动去重

2. 如果没有使用任何自定义算子，直接返回成功（不写入分区）。
  3. 对于每个实际使用的算子类型：
   - 通过 `dynamic_cast` 识别具备序列化能力的算子（`SerializableCustomOp`）
   - 对于不支持序列化的算子，跳过该算子（记录信息日志）
   - 对于可序列化算子，调用 `Serialize` 获取 kernel_bin

4. 构造 `CustomKernelItemHeader`：
   - `magic = 0x4B43534B`
   - `name_len = op_name.size()`
   - `bin_len = kernel_bin.size()`

5. 按顺序写入：`[header][op_name][kernel_bin]`

6. 追加到 merged_kernels 缓冲区

7. 最终将 merged_kernels 写入 CUSTOM_KERNELS 分区

**优化效果**：
- **减小 OM 文件大小**：只保存图中实际使用的算子，避免包含未使用的算子数据
- **提高加载效率**：减少需要反序列化的数据量
- **精确性**：确保 OM 文件只包含必要的算子信息

### 6.7 加载层（GE侧）

**加载流程时序图**：

```mermaid
sequenceDiagram
    participant RT as Runtime加载器
    participant MH as ModelHelper
    participant OM as OmFileLoadHelper
    participant COF as CustomOpFactory
    participant SCO as SerializableCustomOp

    RT->>MH: GenerateGeRootModel(om_load_helper)

    MH->>MH: LoadOpSoBin()
    Note over MH: 先加载 SO_BINS 分区<br/>确保符号可见

    MH->>MH: LoadCustomKernels()
    MH->>OM: GetModelPartition(CUSTOM_KERNELS)

    alt 分区存在
        OM-->>MH: partition_data

        MH->>COF: LoadCustomKernelsPartition(data, len)

        loop 循环直到 offset >= partition_len
            COF->>COF: 解析 CustomKernelItemHeader
            Note over COF: 检查 magic = 0x4B43534B
            COF->>COF: 读取 kernel_name (name_len 字节)
            COF->>COF: CreateCustomOp(kernel_name)

            alt 算子不存在
                Note over COF: 环境不一致错误<br/>返回 GRAPH_FAILED
                COF-->>MH: GRAPH_FAILED
                MH-->>RT: 加载失败
            else 算子存在
                COF->>COF: dynamic_cast<SerializableCustomOp*>

                alt 是 SerializableCustomOp
                    COF->>SCO: Deserialize(kernel_bin, bin_len)
                    SCO->>SCO: 解析并恢复 kernel bin
                    Note over SCO: 算子自主解析 kernel_bin 格式<br/>GE 不参与
                    SCO-->>COF: GRAPH_SUCCESS / GRAPH_FAILED

                    alt Deserialize 失败
                        COF-->>MH: 错误码
                        MH-->>RT: 加载失败
                    end
                else 是普通 BaseCustomOp
                    Note over COF: 类型不匹配错误<br/>返回 GRAPH_FAILED
                    COF-->>MH: GRAPH_FAILED
                    MH-->>RT: 加载失败
                end
            end

            COF->>COF: offset += sizeof(header) + name_len + bin_len
        end

        COF-->>MH: GRAPH_SUCCESS
    else 分区不存在
        Note over MH: 跳过，继续后续流程
    end

    MH->>MH: LoadTilingData()
    Note over MH: 加载 TILING_DATA 分区

    MH-->>RT: 加载成功
```

**加载策略**：
- 从 CUSTOM_KERNELS 分区加载：
  1. 初始化 offset = 0
  2. 循环直到 offset >= partition_len：
     a. 解析 `CustomKernelItemHeader`（检查 magic 值）
     b. 读取 kernel_name（name_len 字节）
     c. 调用 `CreateCustomOp(kernel_name)` 创建算子实例
     d. **如果算子不存在，返回 `GRAPH_FAILED`（环境不一致错误）**
     e. 使用 `dynamic_cast<SerializableCustomOp*>` 检测序列化能力
     f. **如果不支持序列化，返回 `GRAPH_FAILED`（类型不匹配错误）**
     g. 如果支持，调用 `Deserialize(kernel_bin, bin_len)`
     h. 如果 Deserialize 失败，返回错误
     i. offset += sizeof(header) + name_len + bin_len
  3. 返回成功

**错误处理原则**：
- **严格校验**：custom_kernels 分区中的数据必须能被正确加载，任何异常都应立即报错
- **早期发现**：在加载阶段就发现环境不一致或类型不匹配问题，避免延迟到运行时
- **数据完整性**：确保模型依赖的所有算子都能正确恢复状态

**加载顺序约束**：
1. `LoadOpSoBin()` - 先加载 SO，确保符号可见
2. `LoadCustomKernels()` - 再恢复 custom kernels 数据
3. `LoadTilingData()` - 最后加载 tiling 数据

**路由机制**：
- GE 负责解析 header 和 kernel_name，根据 kernel_name 路由到对应算子
- GE 将 kernel_bin 数据透传给算子的 `Deserialize` 方法
- GE 不解析 kernel_bin 的内容，这是算子的私有格式

---

### 6.6 能力识别机制

**能力识别流程图**：

```mermaid
flowchart TD
    Start([开始: 遍历已注册算子]) --> Create[CreateCustomOp]
    Create --> GetPtr[获取 BaseCustomOp*]
    GetPtr --> Cast{dynamic_cast<br/>SerializableCustomOp*>}

    Cast -->|成功| IsSerializable[可序列化算子]
    Cast -->|失败 nullptr| NotSerializable[普通算子]

    IsSerializable --> CallSerialize[调用 Serialize/Deserialize]
    NotSerializable --> Skip[跳过序列化操作]

    CallSerialize --> CheckResult{返回码检查}
    CheckResult -->|GRAPH_SUCCESS| Continue[继续下一个算子]
    CheckResult -->|GRAPH_FAILED| Abort[中断并返回错误]

    Skip --> Continue
    Continue --> HasMore{还有算子?}
    HasMore -->|是| Create
    HasMore -->|否| Success([完成])

    Abort --> End([失败退出])
    Success --> End

    style IsSerializable fill:#90EE90
    style NotSerializable fill:#FFE4B5
    style Abort fill:#FFB6C1
    style Success fill:#90EE90
```

**关键设计点**：

1. **类型安全识别**：使用 `dynamic_cast<SerializableCustomOp*>` 进行运行时类型识别
   - 成功：返回非空指针，算子具备序列化能力
   - 失败：返回 `nullptr`，算子为普通 `BaseCustomOp`

2. **兼容性保证**：
   - 普通 `BaseCustomOp`：跳过序列化/反序列化，不影响执行
   - `SerializableCustomOp`：参与 custom_kernels 分区读写

3. **错误传播**：
   - 任一可序列化算子的 `Serialize/Deserialize` 失败，立即中断并返回错误
   - 确保数据一致性，避免部分成功导致的不确定状态

4. **RTTI 依赖**：
   - 需要编译时启用 RTTI（`-frtti`）
   - 跨 DSO 边界的 `dynamic_cast` 要求类型信息一致

---

## 7. 兼容性说明

### 7.1 算子兼容性

**普通 BaseCustomOp 算子**：
- 可以正常注册和执行
- 不参与离线编译（不会被序列化到 custom_kernels 分区）
- 保持向后兼容，不影响现有算子

**SerializableCustomOp 算子**：
- 继承 `BaseCustomOp` 并实现 `Serialize/Deserialize` 接口
- 参与离线编译，会被序列化到 custom_kernels 分区
- 加载时会调用 `Deserialize` 恢复内部状态

### 7.2 加载兼容性与错误处理

**加载时遇到不支持序列化的算子**：
- **严格错误处理**：返回 `GRAPH_FAILED` 并中断加载
- **原因**：custom_kernels 分区中存在该算子数据，说明保存时它是 `SerializableCustomOp`
- **问题本质**：代码版本不一致或数据损坏，算子类型降级为普通 `BaseCustomOp`
- **影响**：算子内部状态无法恢复，模型行为可能不正确
- **设计理念**：早期发现问题，避免运行时才暴露错误

**加载时遇到未注册的算子名称**：
- **严格错误处理**：返回 `GRAPH_FAILED` 并中断加载
- **原因**：custom_kernels 分区中存在该算子数据，说明保存时该算子是存在且重要的
- **问题本质**：环境不一致（算子库未加载、版本不匹配、算子名称变更等）
- **影响**：模型依赖的算子不存在，无法正确执行
- **设计理念**：确保环境一致性，在加载阶段就发现配置问题

**老模型（无 custom_kernels 分区）**：
- 加载不受影响
- 跳过 custom_kernels 加载步骤
- 保持向后兼容

**新模型在无对应自定义算子环境下**：
- 加载时会给出明确错误
- 提示缺少对应的自定义算子

---

## 8. 设计决策与优化分析

### 8.1 序列化粒度问题（已确认）

**问题描述**：
当图中存在多个相同类型的自定义算子节点时（例如图中有 3 个 `MyCustomOp` 节点），序列化和反序列化的粒度设计需要明确。

**确认结论**：✅ **类型级别的数据（Type-level）**

经确认，自定义算子的序列化内容是**类型级别的数据**：
- **内容**：kernel 二进制代码、编译产物、算子元信息等
- **特点**：同一类型的所有节点实例共享相同的数据
- **示例**：离线编译的 kernel .so 文件、tiling 配置等
- **结论**：相同算子类型的多个节点实例序列化结果相同

**当前实现**：✅ **正确且最优**
- 使用 `std::set<std::string>` 按**算子类型**去重
- 同一类型的算子只序列化一次
- 所有同类型的节点实例共享同一份序列化数据
- 只保存图中实际使用的算子类型

---

### 8.2 Kernel Bin 内容去重优化分析（已完成）

**问题描述**：
是否需要进一步的 kernel_bin 内容去重？即：不同的算子类型可能产生相同的 kernel_bin 内容，是否应该去重存储？

**分析结论**：❌ **不需要进一步优化**

#### 方案对比

| 维度 | 方案 A（哈希去重） | **方案 B（保持现状）⭐** |
|------|-------------------|------------------------|
| 开发工作量 | 5-7 天 | **0 天** |
| 实现复杂度 | 高（150+ 行） | **无（0 行）** |
| 性能影响 | 中等（哈希计算 + 两次查找） | **无** |
| 空间节省 | 理论有效，实际很小（< 1MB） | **无** |
| 维护成本 | 高 | **低** |
| 兼容性风险 | 高（分区格式变更） | **无** |
| 代码可读性 | 差（复杂逻辑） | **优（简洁清晰）** |

#### 不需要优化的理由

1. **场景极其罕见**：
   - 不同算子类型产生相同 kernel_bin 的概率极低
   - 自定义算子通常按功能区分类型，计算逻辑不同

2. **空间浪费可忽略**：
   - custom_kernels 分区通常很小（< 10MB）
   - 即使有重复，浪费空间也很小（< 1MB）
   - 相对于整个 OM 文件（可能几百 MB 到几 GB），可忽略

3. **实现成本高**：
   - 需要重新设计分区格式（索引区 + 数据区）
   - 需要实现哈希计算和查找逻辑
   - 需要修改保存和加载函数（约 250 行代码）
   - 开发工作量：5-7 个工作日

4. **性能有损失**：
   - 保存时需要计算哈希（SHA256）
   - 加载时需要两次查找（索引区 → 数据区）
   - 当前方案性能最优（无额外开销）

5. **维护成本增加**：
   - 代码复杂度显著增加
   - 增加调试难度
   - 存在哈希碰撞风险

6. **工程实践原则**：
   - 遵循 YAGNI 原则（You Aren't Gonna Need It）
   - 避免过度设计
   - 保持代码简洁清晰

#### 当前实现的优势

✅ **已实现正确的去重粒度**：
- 使用 `std::set<std::string>` 按算子类型去重
- 只保存图中实际使用的算子
- 相同类型的多个节点实例共享同一份序列化数据

✅ **代码简洁清晰**：
- 易于理解和维护
- 无复杂的索引和查找逻辑

✅ **性能最优**：
- 无哈希计算开销
- 加载时直接路由，无需查表

✅ **风险最低**：
- 不改变分区格式
- 向后兼容
- 无哈希碰撞风险

#### 最终决策

**保持当前实现，不进行内容去重优化。**

当前实现已经是最优方案，在正确的粒度上进行了去重（类型级别），无需进一步优化。

---

## 9. 交叉编译（x86<->arm）策略（V1）

### 8.1 保留现有机制

1. 编译期按 `host_env_os/host_env_cpu` 选择对应目标包路径。
2. 加载期校验模型记录的 host env 与当前环境一致。

### 8.2 V1结论

在已确认“单架构 OM”前提下，V1 不新增 per-so 架构标签与校验值字段；后续可作为 V2 加固项。

---

## 9. 详细改造清单（文件级）

> 下述为实现建议位置，具体函数名可按代码风格微调。

### 9.1 编译入口与流程保持

- `api/atc/main_impl.cc`
  - 保持 `GenerateOmModel` 现有 `PreProcessForCustomOp` 与 `LoadCustomOpLib` 顺序不变。

### 9.2 自定义算子接口扩展

- `inc/graph_metadef/external/graph/custom_op.h`（或相邻 custom op 定义头）
  - 增加 `Serialize/Deserialize` 能力声明。

- `graph_metadef/graph/normal_graph/custom_op_factory*.cc`
  - 增加可序列化算子对象获取/枚举辅助接口（不破坏现有 `RegisterCustomOpCreator` 行为）。
  - 增加统一加载入口 `LoadCustomKernelsPartition(data, len)`（方案B加载器实现）。

### 9.3 OM分区枚举与保存

- `framework/common/types.h`（或定义 `ModelPartitionType` 的头文件）
  - 新增 `CUSTOM_KERNELS` 枚举。

- `base/common/helper/model_helper.cc`
  - 新增 `SaveCustomKernelsPartition(...)`。
  - 在 `SaveToOmModel(...)` 中调用，时序位于 `so_bins` 写入之后。

- `base/common/helper/om_file_helper.cc`
  - 更新可识别分区集合（包含 `CUSTOM_KERNELS`）。
  - 评估并更新 partition 数量检查常量（`kMaxIncreasePartitionNum`）。

### 9.4 OM加载与反序列化

- `base/common/helper/model_helper.cc`
  - 新增 `LoadCustomKernels(...)`。
  - 在 `GenerateGeRootModel(...)` 中置于 `LoadOpSoBin(...)` 之后调用。
  - 调用 `CustomOpFactory::LoadCustomKernelsPartition(...)` 透传分区数据。

---

## 10. 失败处理与回滚策略

### 10.1 编译期

1. 任一自定义算子 `Serialize` 失败 -> 编译失败并报错 op_type/op_name。
2. 生成的条目越界或 header 非法 -> 编译失败。
3. `custom_kernels` 分区写入失败 -> 编译失败。

### 10.2 加载期

1. 分区损坏（magic 值非法） -> 模型加载失败。
2. header 中的 name_len/bin_len 越界 -> 模型加载失败。
3. 找不到对应算子 -> 记录警告，跳过该 entry，继续加载。
4. 算子不支持序列化 -> 记录信息日志，跳过该 entry，继续加载。
5. `Deserialize` 返回失败 -> 模型加载失败。

---

## 11. 测试与验收（对应C标准）

### 11.1 功能测试

1. 正向：含自定义算子模型可成功 ATC 编译，生成 OM。
2. 正向：日志可观察到自定义 so 加载与注册。
3. 正向：OM 可读出 `custom_kernels` 分区且非空。
4. 正向：加载期成功调用 `Deserialize` 并恢复 kernel bin。
5. 正向：推理结果与基准一致。

### 11.2 异常测试

1. `Serialize` 返回失败。
2. `custom_kernels` 分区条目 magic 错误。
3. `name_len/bin_len` 越界。
4. 运行环境 OS/CPU 与模型 host_env 不匹配。

### 10.3 兼容性测试

1. 老模型（无 `custom_kernels`）加载不受影响。
2. 新模型在无对应自定义算子环境下应给出明确错误。

---

## 12. 风险与后续演进

### 12.1 V1风险

1. `custom_kernels` 分区规模可能增大 OM 体积。
2. 算子 `Serialize/Deserialize` 实现质量决定可靠性。

### 11.2 V2候选增强

1. `so_bins` per-so 架构标签。
2. `so_bins` per-so checksum。
3. `custom_kernels` 分片压缩与按需加载。

---

## 12. 结论

本方案在不破坏现有 ATC 自定义 so 注册与 `so_bins` 机制的前提下，新增 `custom_kernels` 分区，并通过自定义算子 `Serialize/Deserialize` 实现 kernel 数据的可控落盘与恢复，满足离线编译+加载运行闭环需求。V1 范围明确、改造面可控，可作为后续安全加固（V2）的基础。
