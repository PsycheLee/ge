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

2. `custom_kernels` 分区数据格式由可序列化自定义算子自治定义，GE 仅透传整段字节流。

3. `HEADER` 字段定义：

   `{magic, name_len, bin_len}`

4. **Payload 归属边界**：每条 entry（`HEADER | KernelName | kernelBin`）由自定义算子 `Serialize` 产出，GE 仅拼接/透传分区字节流，不改写 entry 内容。

5. 加载阶段 GE 读取分区后调用算子 `Deserialize`，反序列化产物生命周期由算子管理。

6. 交叉编译场景下继续依赖现有 host env 机制保证目标架构一致性。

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

### 5.1 方案A：GE定义统一header（备选）

**设计**：
- GE 在代码中定义 `CustomKernelItemHeader{magic,name_len,bin_len}`。
- 自定义算子 `Serialize` 必须按此格式输出 entry。
- GE 加载时解析 header 并路由到对应算子。

**优点**：
- 格式统一，GE 可做完整性校验。
- 路由逻辑清晰（基于 KernelName）。

**缺点**：
- 违背"GE 不构造 payload"原则。
- 自定义算子失去格式自由度。
- GE 需要感知并解析 header 结构。

---

### 5.2 方案B：完全由算子自治（**当前选择**）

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
- 符合"GE 不构造 payload"原则。

**缺点**：
- 需要一个"自定义算子加载器"角色负责分区内路由。
- 或要求算子社区约定统一格式（但不由 GE 强制）。

**V1 实现选择**：采用方案B，由自定义算子社区约定 header 格式（建议格式见 6.2），GE 不在代码中定义该结构。

---

## 6. 总体方案（基于方案B）

### 6.1 接口层（自定义算子侧）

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
  - 输出该算子对应的自定义 kernel 序列化数据（可包含多段条目）。
  - 默认实现返回 `GRAPH_SUCCESS`（空操作）。
- `graphStatus Deserialize(const uint8_t *data, size_t len)`
  - 输入来自 `custom_kernels` 分区的对应数据片段。
  - 反序列化资源（文件、内存、映射句柄等）由算子自身管理。
  - 默认实现返回 `GRAPH_SUCCESS`（空操作）。

### 6.2 分区层（GE侧）

**保存流程时序图**：

```mermaid
sequenceDiagram
    participant ATC as ATC编译器
    participant MH as ModelHelper
    participant COF as CustomOpFactory
    participant SCO as SerializableCustomOp
    participant OM as OmFileSaveHelper

    ATC->>MH: SaveToOmModel(ge_model)
    MH->>MH: SaveSoStoreModelPartitionInfo()
    Note over MH: 保存 SO_BINS 分区

    MH->>MH: SaveCustomKernelsPartition()
    MH->>COF: GetAllRegisteredOps()
    COF-->>MH: [op_type1, op_type2, ...]

    loop 遍历每个已注册算子
        MH->>COF: CreateCustomOp(op_type)
        COF-->>MH: BaseCustomOp*

        MH->>MH: dynamic_cast<SerializableCustomOp*>
        alt 是 SerializableCustomOp
            MH->>SCO: Serialize(out)
            SCO-->>MH: kernel_data (自定义格式)
            Note over SCO: 算子自主定义格式<br/>GE不解析
            MH->>MH: merged_kernels.append(kernel_data)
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

    MH->>MH: SaveTilingData()
    Note over MH: 保存 TILING_DATA 分区
```

**写入策略**：
- 新增分区类型：`CUSTOM_KERNELS`（命名可按现有枚举风格调整）。
- 写入策略：
  1. 枚举所有已注册的自定义算子。
  2. 通过 `dynamic_cast` 识别具备序列化能力的算子（`SerializableCustomOp`）。
  3. 仅对可序列化算子调用 `Serialize` 获取 buffer（格式由算子自定义）。
  4. 拼接所有 buffer 并原样写入 `custom_kernels` 分区（**GE 不解析、不改写内容**）。

### 6.3 加载层（GE侧）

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
        COF->>COF: GetAllRegisteredOps()

        loop 遍历每个已注册算子
            COF->>COF: CreateCustomOp(op_type)
            COF->>COF: dynamic_cast<SerializableCustomOp*>

            alt 是 SerializableCustomOp
                COF->>SCO: Deserialize(data, len)
                SCO->>SCO: 解析并恢复 kernel bin
                Note over SCO: 算子自主解析格式<br/>GE不参与
                SCO-->>COF: GRAPH_SUCCESS / GRAPH_FAILED

                alt Deserialize 失败
                    COF-->>MH: 错误码
                    MH-->>RT: 加载失败
                end
            else 是普通 BaseCustomOp
                Note over COF: 跳过，不参与反序列化
            end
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
- 读取 `custom_kernels` 分区后执行：
  1. 将整个分区数据传递给 `CustomOpFactory::LoadCustomKernelsPartition` 统一入口。
  2. 工厂内部遍历所有已注册算子：
     - 通过 `dynamic_cast` 识别 `SerializableCustomOp`
     - 仅对可序列化算子调用 `Deserialize` 接口
     - 普通 `BaseCustomOp` 跳过，不参与反序列化
  3. GE 不参与分区内容解析与路由，完全由算子自身管理。

**加载顺序约束**：
1. `LoadOpSoBin()` - 先加载 SO，确保符号可见
2. `LoadCustomKernels()` - 再恢复 custom kernels 数据
3. `LoadTilingData()` - 最后加载 tiling 数据

**加载器实现方式**：
- 采用方式1：在 `CustomOpFactory` 中增加统一加载入口 `LoadCustomKernelsPartition(data, len)`。

---

### 6.4 能力识别机制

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

## 7. 数据格式定义（V1）

### 7.1 分区数据归属

**重要原则**：`custom_kernels` 分区的数据格式**完全由可序列化自定义算子自治定义**，GE 仅负责透传整段字节流。

- GE **不定义**统一的 header 结构
- GE **不解析**分区内容
- GE **不校验**数据格式合法性（magic/长度等）
- 算子社区可自行约定格式规范（建议但不强制）

### 7.2 建议格式（供算子社区参考）

如果算子社区希望统一格式以便互操作，可参考以下建议格式：

**分区整体布局**：
```
entry_0 | entry_1 | ... | entry_n
```

**每条 entry**：
```
header(magic, name_len, bin_len) | kernel_name_bytes | kernel_bin_bytes
```

**建议 header 定义**：
```c
struct CustomKernelItemHeader {
  uint32_t magic;        // 条目标识，防止误读
  uint32_t name_len;     // kernel_name_bytes 长度
  uint32_t bin_len;      // kernel_bin_bytes 长度
};
```

**注意**：此格式仅为建议，算子实现可完全自定义。

---

## 8. 交叉编译（x86<->arm）策略（V1）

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

### 9.2 加载期

1. 分区损坏（magic/长度非法） -> 模型加载失败。
2. 找不到对应算子 `Deserialize` -> 模型加载失败。
3. `Deserialize` 返回失败 -> 模型加载失败。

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
