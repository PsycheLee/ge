# ATC 离线编译中 OM / OMC / EXEOM 分叉与产物布局分析

## 1. 分析范围与结论摘要

本文只覆盖你确认的范围：**ATC 离线主线下的 OM / OMC，以及 EXEOM（nano）路径**。

核心结论：

1. **ATC 主线的格式分派入口**在 `api/atc/main_impl.cc:1441` 的 `GenerateOfflineModel(...)`，只显式映射了：
   - `GEN_EXE_OM_FOR_NANO -> OM_FORMAT_NANO`
   - `GEN_OM2_MODEL -> OM_FORMAT_OM2`
   - 其他模式默认 `OM_FORMAT_DEFAULT`
2. **mobile 会在更深层强制改写格式**：`compiler/api/generator/ge_generator.cc:1541` 命中 `IsMobile()` 后，将任何输入格式改写为 `OM_FORMAT_MOBILE`。
3. **OMC 文件后缀来自 mobile 保存器**：`base/common/helper/mobile_model_helper.cc:707`（`output_file + "c"`），即 `.om -> .omc`。
4. **EXEOM（nano）路径会额外产出 `.dbg`**：`base/common/helper/nano_model_save_helper.cc:61`。

---

## 2. 编译流程分叉总览（从 ATC 到落盘）

```mermaid
flowchart TD
  A[ATC入口 main_impl] --> B[GenerateOmModel]
  B --> C[GenerateOfflineModel flags_mode_map]
  C -->|mode=GEN_EXE_OM_FOR_NANO| D[OM_FORMAT_NANO]
  C -->|mode=GEN_OM2_MODEL| E[OM_FORMAT_OM2]
  C -->|其他| F[OM_FORMAT_DEFAULT]

  D --> G[GeGenerator::SaveRootModel]
  E --> G
  F --> G

  G --> H{IsMobile?}
  H -->|Yes| I[强制 OM_FORMAT_MOBILE]
  H -->|No| J[保持原格式]

  I --> K[ModelSaveHelperFactory::Create]
  J --> K

  K --> L[具体 SaveHelper::SaveToOmRootModel]
  L --> M[不同格式落盘逻辑]
```

关键代码定位：
- `api/atc/main_impl.cc:1441-1451`
- `compiler/api/generator/ge_generator.cc:1515-1557`

---

## 3. 分叉点与触发条件

### 3.1 ATC 模式到 OfflineModelFormat（第一层分叉）

- 代码：`api/atc/main_impl.cc:1443-1451`
- 映射关系：
  - `GEN_EXE_OM_FOR_NANO` → `OM_FORMAT_NANO`
  - `GEN_OM2_MODEL` → `OM_FORMAT_OM2`
  - 其他模式（含 `GEN_OM_MODEL`、`GEN_EXE_OM` 等）→ `OM_FORMAT_DEFAULT`

### 3.2 Mobile 覆盖规则（第二层分叉）

- 代码：`compiler/api/generator/ge_generator.cc:1541-1544`
- 行为：若 `IsMobile()` 为 true，直接 `om_format = OM_FORMAT_MOBILE`。
- mobile SoC 判定来自同文件 `IsMobile()` 逻辑（你前面关心的 `soc_version` 白名单）。

### 3.3 输出后缀决策

- ATC 输出名拼接：`api/atc/main_impl.cc:1868-1875`
  - 默认加 `.om`
  - `mode=GEN_EXE_OM_FOR_NANO` 加 `.exeom`（`kFilePrefixMap` 在 `:70-73`）
- mobile 再次改写：`base/common/helper/mobile_model_helper.cc:707`
  - 将传入 `output_file` 再加一个 `c`，因此形成 `.omc`

---

## 4. 三条主路径：编译/落盘流程差异

## 4.1 普通 OM（default）

**触发条件**：
- `GenerateOfflineModel` 走默认 `OM_FORMAT_DEFAULT`，且 `IsMobile()==false`。

**保存器**：
- `ModelHelper`（注册：`base/common/helper/model_helper.cc:1852`）

**主要流程**：
1. `SaveToOmRootModel(...)` 进入根模型保存
2. `SaveAllModelPartiton(...)` 组织分区（如 `MODEL_DEF/WEIGHTS_DATA/TASK_INFO/TBE_KERNELS...`）
3. `OmFileSaveHelper::SaveModel(...)` 写 `ModelFileHeader + ModelPartitionTable + partitions`

关键位置：
- `base/common/helper/model_helper.cc:749`
- `base/common/helper/om_file_helper.cc:277-398`

---

## 4.2 OMC（mobile）

**触发条件**：
- 任意上游格式，只要 `IsMobile()==true`，都会被覆盖到 `OM_FORMAT_MOBILE`。

**保存器**：
- `MobileModelHelper`（注册：`base/common/helper/mobile_model_helper.cc:748`）

**主要流程**：
1. `SaveToOmRootModel(...)` 做合法性检查（unknown shape 不支持）
2. `SaveToOmModel(...)` 调用 `CompiledModel` 组织 mobile 专用结构
3. `SaveCompiledModelToFile(..., output_file + "c", ...)` 直接输出 `.omc`

关键位置：
- `base/common/helper/mobile_model_helper.cc:681-717`
- `base/common/helper/mobile/model_file_saver.cc`
- `base/common/helper/mobile/compiled_model.cc`
- `base/common/helper/mobile/model_buffer_helper.cc`

---

## 4.3 EXEOM（nano）

**触发条件**：
- `mode=GEN_EXE_OM_FOR_NANO`
- 且 soc_version 与 mode 联动校验通过（`Ascend035/035A/035B`）

关键校验：
- `api/atc/main_impl.cc:945-978`

**保存器**：
- `NanoModelSaveHelper`（注册：`base/common/helper/nano_model_save_helper.cc:287`）

**主要流程**：
1. 输出必须满足 `.exeom` 语义（`SaveToOmRootModel` 内按后缀处理）
2. `SaveToExeOmModel(...)` 构造 nano 分区
3. `OmFileSaveHelper::SaveModel(output, model, true, true, 8)`：开启分区对齐（8字节）
4. 额外输出 `.dbg`

关键位置：
- `base/common/helper/nano_model_save_helper.cc:28-65`
- `base/common/helper/nano_model_save_helper.cc:67-106`
- `base/common/helper/nano_model_save_helper.cc:101`
- `base/common/helper/nano_model_save_helper.cc:282-285`

---

## 5. 产物信息内容差异（分区语义）

通用分区枚举定义在：`inc/framework/common/types.h:704-724`。

### 5.1 普通 OM 典型分区

常见：
- `MODEL_DEF`
- `WEIGHTS_DATA`
- `TASK_INFO`
- `TBE_KERNELS`
- `CUST_AICPU_KERNELS`
- 条件性：`SO_BINS`、`TILING_DATA` 等

### 5.2 OMC（mobile）典型分区

mobile 自定义实现中可见：
- `MODEL_DEF`
- `WEIGHTS_DATA`
- `TASK_INFO`
- `WEIGHT_INFO`（取决于是否带相应信息）

并且 `TASK_INFO` 为 mobile 编译目标的 TLV 序列化（见 `compiled_target.cc`）。

### 5.3 EXEOM（nano）典型分区

`NanoModelSaveHelper` 明确写入：
- `PRE_MODEL_DESC`
- `STATIC_TASK_DESC`
- `DYNAMIC_TASK_DESC`
- `TASK_PARAM`
- `WEIGHTS_DATA`
- `TBE_KERNELS`
- `PRE_MODEL_DESC_EXTEND`

关键实现：`base/common/helper/nano_model_save_helper.cc:108-140`。

---

## 6. 实际内存排布差异

## 6.1 普通 OM / EXEOM（都复用 OmFileSaveHelper）

底层都走 `base/common/helper/om_file_helper.cc` 的模型写盘框架：
- 文件头：`ModelFileHeader`（包含 `model_length` 等）
- 分区表：`ModelPartitionTable`（64位 `mem_offset/mem_size`）
- 分区数据：按顺序拼接

其中 EXEOM（nano）与普通 OM 的主要差别是：
- 分区集合不同（PRE_* / STATIC_TASK_DESC 等）
- nano 开启分区对齐（8 bytes）

## 6.2 OMC（mobile）

mobile 在 `model_buffer_helper.cc` 内有**独立文件头和分区表定义**：
- `ModelFileHeader`（mobile版本）
- `ModelPartitionMemInfo` 使用 **32位** `memOffset/memSize`
- `ModelPartitionTable` + 分区数据

所以 OMC 与普通 OM 的差异不仅是“分区内容不同”，还包括“元数据结构与偏移位宽模型不同”。

---

## 7. 三类产物的布局对比表

| 维度 | 普通 OM | OMC (mobile) | EXEOM (nano) |
|---|---|---|---|
| 入口模式默认映射 | `OM_FORMAT_DEFAULT` | 由 `IsMobile()` 强制覆盖 | `GEN_EXE_OM_FOR_NANO -> OM_FORMAT_NANO` |
| 最终后缀 | `.om` | `.omc` | `.exeom` + `.dbg` |
| 保存器 | `ModelHelper` | `MobileModelHelper` | `NanoModelSaveHelper` |
| 分区表偏移/大小字段 | 64位（通用 `ModelPartitionTable`） | 32位（mobile 自定义表） | 64位（复用通用 `ModelPartitionTable`） |
| 分区集合风格 | 通用推理分区（MODEL_DEF/TASK_INFO/WEIGHTS...） | mobile 编译目标分区 | preload/nano 分区（PRE_*/STATIC_TASK_DESC/...） |
| 对齐策略 | 可选，通常默认路径 | mobile 自定义缓冲拼装 | 明确 8-byte 对齐 |

---

## 8. 关于 `GEN_EXE_OM` / `MODEL_TO_EXE_OM` 的现状说明

`RunMode` 中仍有：
- `GEN_EXE_OM = 10`
- `MODEL_TO_EXE_OM = 20`
（`inc/framework/omg/omg_inner_types.h:42-44`）

但当前 ATC 主线中：
- `GenerateOfflineModel` 并未把它们映射到 `OM_FORMAT_LITE`（或其他专用格式），默认仍会走 `OM_FORMAT_DEFAULT`。
- 输出后缀映射 `kFilePrefixMap` 也只包含 `GEN_EXE_OM_FOR_NANO` 与 `GEN_OM2_MODEL`。

因此在这份代码里，**真正稳定打通并显式差异化的 EXEOM 主路径是 nano 分支**。

---

## 9. 场景决策图（读者快速判断）

```mermaid
flowchart TD
  S[ATC离线编译请求] --> M{mode==GEN_EXE_OM_FOR_NANO?}
  M -->|Yes| N[走 NANO: 输出.exeom + .dbg]
  M -->|No| O{IsMobile?}
  O -->|Yes| P[走 MOBILE: 输出.omc]
  O -->|No| Q[走 DEFAULT: 输出.om]
```

---

## 10. 小结

- **第一关键分叉**：`main_impl` 的 mode→format 映射。
- **第二关键分叉**：`SaveRootModel` 的 mobile 覆盖。
- **产物差异本质**：不仅文件后缀不同，更是**保存器实现、分区语义、头/表结构与对齐策略**不同。

如果后续你希望，我可以基于这份文档再补一版“按真实二进制偏移举例（假设分区大小）”的具体内存布局演算图，帮助排查加载侧兼容性问题