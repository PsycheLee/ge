# ACL执行接口适配

## 1. 目标与范围

本文用于固化 **OM2执行器适配 ACL 接口** 的已确认方案，仅包含设计与实现指引，不包含具体代码改动。

本轮覆盖接口：

1. `aclmdlExecuteV2`
2. `aclmdlGetCurOutputDims`
3. `aclmdlGetOpAttr`
4. `aclmdlGetDescFromFile`
5. `aclmdlGetDescFromMem`

**说明**：
- `aclmdlExecuteAsyncV2`：接口为其他OM场景，不做 OM2 适配。

---

## 2. 总体适配原则

### 2.1 路由原则
- **OM2优先**：可识别为 OM2 时优先走 OM2 执行器能力。
- **非OM2保持原行为**：原 RuntimeV2/传统路径逻辑、返回码、日志保持不变。

### 2.2 识别入口
- **已加载模型接口**：通过 `modelId -> GetOm2Executor(modelId)` 判定是否命中 OM2 执行器。
- **未加载模型接口（文件/内存）**：通过 `IsOm2Model(file_path)` 或 `IsOm2Model(data,size)` 判定。

### 2.3 元数据策略（关键约束）
- `RunModelInfo` 中仅新增 `op_attr_json` 字段保存 `op_attr.json` 原始内容。
- `aclmdlGetDescFromFile / aclmdlGetDescFromMem` 阶段一次性灌入全部 attr 到 `aclmdlDesc::opAttrValueMap`。
- `aclmdlGetOpAttr` 只从 `aclmdlDesc::opAttrValueMap` 读取，不做临时二次查询。

### 2.4 总体流程图（修正版）

```mermaid
flowchart TD
  A[ACL接口入口] --> B{接口输入类型}
  B -->|已加载模型ID| C["GetOm2Executor(modelId)"]
  B -->|文件或内存| D[IsOm2Model判定]

  C --> E{命中OM2执行器}
  D --> F{is_support 为 true}

  E -->|是| G[执行OM2分支]
  E -->|否| H[执行原非OM2分支]

  F -->|是| G
  F -->|否| H

  G --> I[返回OM2结果]
  H --> J[返回原链路结果]
```

---

## 3. 接口级详细适配方案

## 3.1 `aclmdlExecuteAsyncV2（废弃）`

### 接口功能
异步执行模型（V2 版本），支持 stream 场景。


## 3.2 `aclmdlExecuteV2`

### 接口功能
执行模型（V2 同步执行），承接新执行框架接口语义。

### 适配方案
1. 维持现有入口形态。
2. 在 impl 内执行 OM2 优先分流：
   - `GetOm2Executor(modelId)` 命中：转调 OM2 同步执行能力。
   - 未命中：完全走当前非OM2执行路径。
3. 不改变非OM2路径的返回码和行为边界。

### 接口内部执行逻辑（细化）
1. 入口层执行必要参数检查（模型句柄、输入输出 dataset）。
2. 进入 `aclmdlExecuteV2Impl`。
3. 通过 `modelId` 查询 OM2 执行器是否已注册。
4. 保存eventSyncTimeout、streamSyncTimeout到GEContext，eventSyncTimeout暂未使用。
5. 命中 OM2 时：
   - 完成 ACL tensor 到 GERT/OM2 tensor 的参数适配；
   - 调用 OM2 `Run(inputs, outputs)`；
   - 返回值统一映射到 ACL status。
6. 未命中 OM2 时：按原 RuntimeV2/旧链路执行。

### 关键流程图（修正版）

```mermaid
flowchart TD
  A[aclmdlExecuteV2] --> B[aclmdlExecuteV2Impl]
  B --> C["查询 GetOm2Executor(modelId)"]
  C --> D{是否命中OM2}
  D -->|是| E[OM2 Run]
  D -->|否| F[原 ExecuteV2 逻辑（非OM2）]
  E --> G[返回结果]
  F --> G
```

---

## 3.3 `aclmdlGetCurOutputDims`

### 接口功能
获取“当前输出维度”（当前动态档位下的输出 shape）。

### 适配方案
1. 在 impl 中增加 OM2 分支：
   - 命中 OM2：由于 OM2 当前仅支持静态模型，直接调用 `acl::GetDims(modelDesc, TensorType::OUTPUT_TENSOR_TYPE, DimsType::DIMS_TYPE_V1, index, dims)` 填充输出维度。
2. 非OM2路径保持原逻辑（`GetCurShape + GetCurGearIndex + GetCurOuputShapeInfo`）。
3. 保留已有语义：RuntimeV2 动态模型不支持时返回 `ACL_ERROR_API_NOT_SUPPORT`。

### 接口内部执行逻辑（细化）
1. 检查 `dims` 指针、`outputIndex` 范围、`modelDesc` 有效性。
2. 按 `modelId` 查询 OM2 执行器。
3. 命中 OM2 时：
   - 直接调用 `acl::GetDims(modelDesc, TensorType::OUTPUT_TENSOR_TYPE, DimsType::DIMS_TYPE_V1, index, dims)`；
   - 返回 `acl::GetDims` 的结果码（成功或参数错误）。
4. 未命中 OM2 时：走原 `aclmdlGetCurOutputDimsImpl` 路径（动态档位逻辑）。
5. 保留 RuntimeV2 动态场景“不支持”分支原错误码。

### 关键流程图（修正版）

```mermaid
flowchart TD
  A[aclmdlGetCurOutputDims] --> B[参数和索引检查]
  B --> C["查询 GetOm2Executor(modelId)"]
  C --> D{是否命中OM2}
  D -->|是| E["直接调用 acl::GetDims"]
  E --> F[返回 acl::GetDims 结果]
  D -->|否| G["原 GetCurOutputDims 逻辑（非OM2）"]
  G --> H[返回]
```

---

## 3.4 `aclmdlGetOpAttr`

### 接口功能
按算子名 + 属性名查询模型中的算子属性值。

### 前提：OM2保存算子属性设计

#### 3.4.1 op_attr.json 数据模型

**落盘路径**：`data/model_0/debug/op_attr.json`

**JSON 结构**：单层 JSON，默认不存在重名算子，仅保存 `_datadump_original_op_names` 属性

```json
{
  "Conv_1": {
    "_datadump_original_op_names": {
      "status": "ok",
      "type": "LIST_STRING",
      "value": ["原始算子名1", "原始算子名2"]
    }
  },
  "Relu_1": {
    "_datadump_original_op_names": {
      "status": "ok",
      "type": "LIST_STRING",
      "value": ["原始算子名3"]
    }
  }
}
```

说明：
- 顶层 key：`op_name`（算子名）
- 二层 key：固定为 `_datadump_original_op_names`（本轮仅支持该属性）
- value：属性载荷对象
  - `status`：`"ok"` 表示该属性存在且可读取
  - `type`：`"LIST_STRING"`（对齐 `std::vector<std::string>` 类型）
  - `value`：字符串数组，包含原始算子名列表

#### 3.4.2 SaveToOmModel 写入时机与失败语义

当前流程：
1. `SaveCodegenArtifacts`
2. `SaveConstants`
3. `SaveTbeKernels`
4. `SaveModelInfo`
5. `SaveManifest`
6. `SaveModelDataToFile`

**新增步骤**：在 `SaveModelInfo` 后、`SaveManifest` 前插入 `SaveOpAttrJson`

调整后流程：
1. `SaveCodegenArtifacts`
2. `SaveConstants`
3. `SaveTbeKernels`
4. `SaveModelInfo`
5. **SaveOpAttrJson（新增）**
6. `SaveManifest`
7. `SaveModelDataToFile`

失败语义：
- 沿用 fail-fast 风格：`SaveOpAttrJson` 失败则 `SaveToOmModel` 直接失败返回
- 若模型无可落盘属性：写 `{}`，视为成功

#### 3.4.3 属性筛选与序列化规则

**数据来源**：
- 遍历 `ge_model->GetGraph()` 节点，读取每个 `OpDesc` 属性集合

**筛选范围（重要约束）**：
- **本轮仅保存 `_datadump_original_op_names` 属性**，其他属性暂不处理
- 对齐 `DavinciModel::SaveSpecifyAttrValues` 现有策略（仅保存指定属性）

**序列化规则**：
- 仅对该指定属性进行序列化写入
- 若算子不存在该属性：跳过该算子（不写入 `op_attr.json`）
- 若全模型均无该属性：输出 `{}`

**边界与可观测性**：
- 日志记录：扫描算子数、实际保存算子数（带该属性）
- 与 `ModelHelper::SaveToOmModel` 策略一致：保存阶段不做"全量属性"语义

#### 3.4.4 与 ACL 读取链路对接

**OM2 加载态**：
- OM2 加载阶段读取 `op_attr.json` 原文，保存到 `RunModelInfo::op_attr_json`

**GetDescFromFile/GetDescFromMem**：
- 识别 OM2 后解析 `op_attr.json`，灌入 `aclmdlDesc::opAttrValueMap`

**GetOpAttr**：
- 只从 `modelDesc->opAttrValueMap` 读取
- 命中返回；未命中返回既有"未找到/不支持"语义
- 不做 OM2 运行时临时查询

**对外能力边界**：
- 当前仅对外支持 `ACL_ATTR_NAME_DATA_DUMP_ORIGIN_OP_NAMES`（保持现约束）
- `op_attr.json` 可存更广属性，但 ACL 暴露由白名单控制

---

### 适配方案（读取侧）
1. OM2加载阶段：解析 `op_attr.json`，保存到 `RunModelInfo::op_attr_json`（仅新增该字段，不新增 map 缓存字段）。
2. `aclmdlGetDescFromFile / aclmdlGetDescFromMem` 阶段：统一将 OM2 attr 灌入 `aclmdlDesc::opAttrValueMap`。
3. `aclmdlGetOpAttr` 阶段：
   - 优先从 `modelDesc->opAttrValueMap` 查询。
   - 不做 OM2 临时查询。
4. 属性支持范围保持现约束：仅支持 `ACL_ATTR_NAME_DATA_DUMP_ORIGIN_OP_NAMES`。
5. 非OM2模型行为不变。

### 接口内部执行逻辑（细化）
1. 入口检查 `modelDesc`、`opName`、`attrName`、`attrValue` 的合法性。
2. 先校验 `attrName` 是否在支持列表内（本轮仅一个）。
3. 以 `opName + attrName` 为查询键，在 `modelDesc->opAttrValueMap` 中查找。
4. 查询命中：拷贝内容到 `attrValue`（含长度校验）。
5. 查询未命中：返回保持原语义的“未找到/不支持”错误码。
6. 不区分 OM2 或非OM2读取路径，统一由 desc 缓存承接，避免分支重复。

### 关键流程图（修正版）

```mermaid
flowchart TD
  A[OM2模型加载] --> B[解析 op_attr.json]
  B --> C[保存到 RunModelInfo.op_attr_json]
  C --> D[GetDescFromFile 或 GetDescFromMem]
  D --> E[灌入 modelDesc.opAttrValueMap]

  F[aclmdlGetOpAttr] --> G[参数与 attrName 检查]
  G --> H{attrName 是否支持}
  H -->|否| I[返回不支持错误]
  H -->|是| J[查 opAttrValueMap]
  J --> K{是否命中}
  K -->|是| L[写出 attrValue 并返回成功]
  K -->|否| M[返回未找到或保持原错误码]
```

---

## 3.5 `aclmdlGetDescFromFile`

### 接口功能
从模型文件直接解析并填充 `aclmdlDesc`。

### 适配方案
1. 入口先做 `IsOm2Model(file_path, is_support)` 判定。
2. `is_support == true`：走 OM2 文件解析流程，填充输入输出描述 + 动态信息 + opAttr map。
3. `is_support == false`：完整走原有非OM2解析流程。
4. 文件不存在、损坏等错误场景保持原有错误码语义。

### 接口内部执行逻辑（细化）
1. 校验 `file_path` 与 `modelDesc` 指针。
2. 调用 `IsOm2Model(file_path, is_support)`：
   - 若返回判定失败，直接按原语义返回错误。
3. `is_support=true` 时：
   - 读取 OM2 包中的 `model_meta.json`，构建 input/output desc；
   - 读取 `op_attr.json` 并灌入 `modelDesc->opAttrValueMap`；
   - 填充动态 batch/dims/output shape 等字段。
4. `is_support=false` 时：转入原 `GetDescFromFile` 解析链路。

### 关键流程图（修正版）

```mermaid
flowchart TD
  A[aclmdlGetDescFromFile] --> B[参数检查]
  B --> C["IsOm2Model(file_path)"]
  C --> D{is_support 是否为 true}
  D -->|是| E[解析 OM2 model_meta]
  E --> F[解析 OM2 op_attr]
  F --> G[填充 aclmdlDesc]
  D -->|否| H[原 GetDescFromFile 逻辑]
  G --> I[返回]
  H --> I
```

---

## 3.6 `aclmdlGetDescFromMem`

### 接口功能
从内存中的模型数据直接解析并填充 `aclmdlDesc`。

### 适配方案
1. 入口先做 `IsOm2Model(data, size, is_support)` 判定。
2. `is_support == true`：走 OM2 内存解析路径，填充输入输出描述 + 动态信息 + opAttr map。
3. `is_support == false`：走现有非OM2内存解析路径。
4. 空指针、长度非法等边界错误码保持原语义。

### 接口内部执行逻辑（细化）
1. 校验 `data`、`size`、`modelDesc` 入参有效性。
2. 调用 `IsOm2Model(data, size, is_support)`。
3. `is_support=true` 时：
   - 从内存映射读取 OM2 压缩包内容；
   - 解析 `model_meta.json` 构建 desc；
   - 解析 `op_attr.json` 并灌入 `opAttrValueMap`。
4. `is_support=false` 时：回落原 `GetDescFromMem` 路径。

### 关键流程图（修正版）

```mermaid
flowchart TD
  A[aclmdlGetDescFromMem] --> B[参数检查]
  B --> C["IsOm2Model(data,size)"]
  C --> D{is_support 是否为 true}
  D -->|是| E[解析 OM2 内存模型]
  E --> F[提取 model_meta 与 op_attr]
  F --> G[填充 aclmdlDesc]
  D -->|否| H[原 GetDescFromMem 逻辑]
  G --> I[返回]
  H --> I
```