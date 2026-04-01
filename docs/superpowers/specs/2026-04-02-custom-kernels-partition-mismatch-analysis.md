# CUSTOM_KERNELS 分区数据不一致问题分析与修复方案设计

日期：2026-04-02  
范围：`ModelHelper::SaveCustomKernelsPartition` / `ModelHelper::LoadCustomKernels` / `OmFileSaveHelper` / `FileSaver`

## 1. 问题描述

在 `ModelHelper::LoadCustomKernels` 中通过 `OmFileLoadHelper::GetModelPartition` 读取到的 `CUSTOM_KERNELS` 分区数据，与 `ModelHelper::SaveCustomKernelsPartition` 通过 `SaveModelPartition` 保存时的原始数据不一致。

## 2. 结论摘要

结论：不是 `GetModelPartition` 读取逻辑错误，而是保存链路存在“短生命周期内存被延迟读取”的问题。  

`SaveCustomKernelsPartition` 将局部变量 `merged_kernels` 的 `data()` 指针传入 `SaveModelPartition`，后续仅保存了指针而未做深拷贝；真正写文件发生在函数返回之后，导致指针悬空，最终写入内容不可预期。

## 3. 代码证据链

### 3.1 保存端构造数据（局部 vector）

`merged_kernels` 在 `SaveCustomKernelsPartition` 内部构造，并作为 `CUSTOM_KERNELS` 分区数据传入：

- `base/common/helper/model_custom_kernels_helper.cc:116`
- `base/common/helper/model_custom_kernels_helper.cc:127`

### 3.2 SaveModelPartition 只传递指针，不拷贝 payload

`SaveModelPartition` 内部仅封装 `ModelPartition{data,size,type}` 并调用 `AddPartition`：

- `base/common/helper/model_helper.cc:158`
- `base/common/helper/model_helper.cc:162`

### 3.3 AddPartition 仅缓存 ModelPartition 结构体（仍是指针语义）

- `base/common/helper/om_file_helper.cc:326`
- `base/common/helper/om_file_helper.cc:343`

### 3.4 真正写出发生在更后阶段

`SaveCustomKernelsPartition` 执行完后，`SaveModel` 才触发文件/内存模型写出：

- `base/common/helper/model_helper.cc:693`
- `base/common/helper/model_helper.cc:758`

### 3.5 FileSaver 写出时才 memcpy 分区数据

FileSaver 在写阶段才读取 `partition.data` 并拷贝：

- Buffer 路径：`base/common/helper/file_saver.cc:275`
- File 路径：`base/common/helper/file_saver.cc:439`

这时 `merged_kernels` 早已析构，属于悬空指针读取（UAF 语义）。

## 4. 为什么表现为“加载出来不一致”

`LoadCustomKernels` 与 `GetModelPartition` 只是读取 OM 分区字节并透传到 `LoadCustomKernelsPartition`，并不对数据重编码。  
因此不一致来源在“保存阶段写入的字节已被污染/覆盖”，不是“加载阶段解析格式错误”。

- `base/common/helper/model_custom_kernels_helper.cc:131`
- `base/common/helper/om_file_helper.cc:97`

## 5. 当前流程图（问题路径）

```mermaid
flowchart LR
  A[SaveCustomKernelsPartition<br/>构造 merged_kernels] --> B[SaveModelPartition<br/>封装 ModelPartition.data 指针]
  B --> C[OmFileSaveHelper.AddPartition<br/>缓存分区元信息]
  C --> D[SaveCustomKernelsPartition 返回<br/>merged_kernels 生命周期结束]
  D --> E[OmFileSaveHelper.SaveModel]
  E --> F[FileSaver 写分区数据<br/>按 data 指针 memcpy]
  F --> G[OM 中 CUSTOM_KERNELS 数据异常]
  G --> H[LoadCustomKernels 读取后与预期不一致]
```

## 6. 生命周期时序图（问题机理）

```mermaid
sequenceDiagram
  participant M as ModelHelper::SaveCustomKernelsPartition
  participant O as OmFileSaveHelper
  participant S as SaveModel(...)
  participant F as FileSaver

  M->>M: 创建局部 merged_kernels
  M->>O: AddPartition(data=merged_kernels.data, size)
  Note right of O: 仅保存指针/大小，不拷贝
  M-->>S: 返回（merged_kernels 已析构）
  S->>F: 触发写模型
  F->>F: 读取 partition.data 并 memcpy
  Note right of F: 读取到悬空指针内容，字节不可预期
```

## 7. 修复方案设计

### 7.1 设计目标

1. 修复 `CUSTOM_KERNELS` 分区生命周期问题。  
2. 不改变 `CUSTOM_KERNELS` 分区格式。  
3. 避免对大分区（如 `WEIGHTS_DATA`）引入全量额外拷贝。  

### 7.2 方案对比

| 方案 | 描述 | 优点 | 风险/代价 |
|---|---|---|---|
| A | `AddPartition` 对所有分区统一深拷贝 | 彻底消除悬空指针 | 大分区内存开销显著增加，回归风险高 |
| B（推荐） | 仅为需要短生命周期数据的分区提供“带所有权”写入接口 | 改动小、风险低、性能可控 | 需新增接口与持有容器 |
| C | 在 `ModelHelper` 里挂全局/成员缓存延长生命周期 | 局部改动较快 | 生命周期边界不清晰，可维护性差 |

### 7.3 推荐方案（B）详细设计

#### 7.3.1 接口设计

在 `OmFileSaveHelper` 新增拥有数据语义接口（示例）：

```cpp
Status AddOwnedPartition(ModelPartitionType type,
                         std::vector<uint8_t> &&payload,
                         size_t model_index);
```

#### 7.3.2 数据结构设计

在 `OmFileContext` 增加“拥有数据”容器，用于保证 `partition.data` 在 `SaveModel` 前始终有效，例如：

- `std::vector<std::shared_ptr<std::vector<uint8_t>>> owned_partitions_`

`AddOwnedPartition` 流程：

1. 接收 `payload` 并转入 `owned_partitions_`。  
2. 构造 `ModelPartition`：`data = owned_payload->data()`，`size = owned_payload->size()`。  
3. 复用现有 `AddPartition` 存入 `partition_datas_`。  

#### 7.3.3 业务接入点

`SaveCustomKernelsPartition` 改为：

1. 继续构造 `merged_kernels`（格式不变）。  
2. 调用 `AddOwnedPartition(CUSTOM_KERNELS, std::move(merged_kernels), 0U)`。  

其余分区保持现状，避免对大数据分区增加额外拷贝。

## 8. 修复后流程图（目标路径）

```mermaid
flowchart LR
  A[SaveCustomKernelsPartition<br/>构造 merged_kernels] --> B[AddOwnedPartition<br/>接管 payload 所有权]
  B --> C[OmFileContext.owned_partitions_ 持有数据]
  C --> D[ModelPartition.data 指向 owned 内存]
  D --> E[SaveModel]
  E --> F[FileSaver memcpy 分区数据]
  F --> G[落盘字节稳定一致]
  G --> H[LoadCustomKernels 读取一致]
```

## 9. 验证计划

1. 新增 UT：保存 `CUSTOM_KERNELS` 后主动制造内存扰动，再执行 `SaveModel(save_to_file=false)`，检查 `CUSTOM_KERNELS` 字节与保存快照一致。  
2. 新增 UT/ST：走完整“保存 -> 加载”链路，校验 `LoadCustomKernelsPartition` 返回成功且反序列化次数/长度符合预期。  
3. 回归：确认 `WEIGHTS_DATA`/`TBE_KERNELS` 等大分区路径无性能回退。  

## 10. 风险评估

低到中风险。主要变更集中在 `CUSTOM_KERNELS` 保存路径及 `OmFileSaveHelper` 新增接口，不改变 OM 分区格式和加载格式。  
重点风险点在于新增持有容器的释放时机与多模型索引场景（`model_index`）的一致性，需通过多模型 UT 覆盖。

## 11. 补充分析：为什么先暴露在 CUSTOM_KERNELS

### 11.1 关键结论

不是只有 `CUSTOM_KERNELS` 理论上会有问题。  
只要满足“临时内存 + 指针缓存 + 延迟写盘”这三个条件，任何分区都可能出现同类问题。  
`CUSTOM_KERNELS` 先暴露，是因为它在引入时正好命中这三个条件，而其他老分区大多已有较长生命周期持有者。

### 11.2 触发条件图

```mermaid
flowchart LR
  A[分区数据来源] --> B{来源是否短生命周期?}
  B -- 否 --> C[通常安全<br/>直到 SaveModel 写盘]
  B -- 是 --> D{保存接口是否接管所有权?}
  D -- 是 --> E[安全<br/>AddOwnedPartition 持有]
  D -- 否 --> F[高风险<br/>可能悬空指针]
```

### 11.3 分区生命周期对比

| 分区类型 | 数据来源 | 写盘前是否有稳定持有者 | 风险结论 |
|---|---|---|---|
| `CUSTOM_KERNELS`（修复前） | `SaveCustomKernelsPartition` 局部 `merged_kernels` | 否（函数返回即析构） | 高风险，已触发 |
| `CUSTOM_KERNELS`（修复后） | `AddOwnedPartition` 接管 `payload` | 是（`OmFileContext::owned_partitions_`） | 已修复 |
| `MODEL_DEF` / `TASK_INFO` | `model_buffers` / `task_buffers`（外层容器） | 是（到 `SaveModel` 前存活） | 通常不触发 |
| `WEIGHTS_DATA` / `TBE_KERNELS` / `CUST_AICPU_KERNELS` | `GeModel` 内部存储 | 是 | 通常不触发 |
| `MODEL_INOUT_INFO` | `GeModel::model_in_out_info_` | 是（`shared_ptr` 持有） | 通常不触发 |
| `SO_BINS` | `ModelHelper::op_so_store_` | 是（成员对象持有） | 通常不触发 |
| `TILING_DATA` | `ModelHelper::host_serializer_` 内部缓存 | 是（成员对象持有） | 通常不触发 |

### 11.4 代码定位（用于审计）

- 仅保存指针：`ModelHelper::SaveModelPartition`  
  `base/common/helper/model_helper.cc:121`
- 缓存分区但不深拷贝：`OmFileSaveHelper::AddPartition`  
  `base/common/helper/om_file_helper.cc:355`
- 延迟写盘：`OmFileSaveHelper::SaveModel`  
  `base/common/helper/om_file_helper.cc:377`
- `CUSTOM_KERNELS` 修复入口：`ModelHelper::SaveCustomKernelsPartition -> AddOwnedPartition`  
  `base/common/helper/model_custom_kernels_helper.cc:127`
- 所有权持有容器：`OmFileContext::owned_partitions_`  
  `inc/framework/common/helper/om_file_helper.h:33`

### 11.5 后续约束建议

对“运行期拼装的临时分区数据”统一要求使用 `AddOwnedPartition`。  
`AddPartition` 继续用于“已有稳定持有者”的大分区，避免无必要深拷贝带来的内存开销。
