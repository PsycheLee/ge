# OM2 保存阶段算子属性落盘设计（2026-04-18）

## 1. 背景与目标

围绕 `Om2PackageHelper::SaveToOmModel` 设计 OM2 模型保存阶段的算子属性落盘方案：
- 生成并写入 `data/model_0/debug/op_attr.json`
- 先做设计，不改代码
- 对齐 ACL 后续读取链路（`GetDescFromFile/GetDescFromMem -> opAttrValueMap -> GetOpAttr`）

相关入口：
- `base/common/helper/om2_package_helper.cc:207`
- `base/common/helper/om2_package_helper.cc:217-226`

---

## 2. 关键约束（已确认）

1. 默认不存在重名算子。
2. `op_attr.json` 使用**单层 JSON（按 op_name 键控）**，不做重名分支处理。
3. 一个算子可包含多个属性。
4. 不支持的属性使用占位对象：
   - `{"status":"unsupported","type":"<attr_type>"}`

---

## 3. op_attr.json 数据模型（定稿）

落盘路径：
- `data/model_0/debug/op_attr.json`

JSON 结构：

```json
{
  "Conv_1": {
    "ATTR_X": { "status": "ok", "type": "INT", "value": 1 },
    "ATTR_Y": { "status": "unsupported", "type": "TENSOR" }
  },
  "Relu_1": {
    "ATTR_Z": { "status": "ok", "type": "STRING", "value": "abc" }
  }
}
```

说明：
- 顶层 key：`op_name`
- 二层 key：`attr_name`
- value：属性载荷对象

---

## 4. SaveToOmModel 写入时机与失败语义

当前流程：
1. `SaveCodegenArtifacts`
2. `SaveConstants`
3. `SaveTbeKernels`
4. `SaveModelInfo`
5. `SaveManifest`
6. `SaveModelDataToFile`

建议新增步骤：
- 在 `SaveModelInfo` 后、`SaveManifest` 前插入 `SaveOpAttrJson`

调整后流程：
1. `SaveCodegenArtifacts`
2. `SaveConstants`
3. `SaveTbeKernels`
4. `SaveModelInfo`
5. **SaveOpAttrJson（新增）**
6. `SaveManifest`
7. `SaveModelDataToFile`

失败语义：
- 沿用当前 fail-fast 风格：`SaveOpAttrJson` 失败则 `SaveToOmModel` 直接失败返回。
- 若模型无可落盘属性：写 `{}`，视为成功。

---

## 5. 属性筛选与序列化规则

### 5.1 数据来源
- 遍历 `ge_model->GetGraph()` 节点，读取每个 `OpDesc` 属性集合（按 OpDesc 全量筛选）。

### 5.2 支持/不支持判定
- 支持类型：
  - `status = "ok"`
  - 写入 `type` 与 `value`
- 不支持类型：
  - `status = "unsupported"`
  - 写入 `type`
  - 不写 `value`

### 5.3 编码约定
- `BOOL/INT/FLOAT/STRING`：JSON 标量
- `LIST_*`：JSON 数组
- `MAP_*`：JSON 对象（键转字符串）
- 复杂暂不支持类型（如 TENSOR/GRAPH/BYTES 等）：`unsupported`

### 5.4 边界与可观测性
- 某算子无可导出属性：可不写该算子节点。
- 全模型无可导出属性：输出 `{}`。
- 日志建议记录：扫描算子数、成功属性数、unsupported 属性数；失败项包含 `op_name/attr_name/attr_type`。

---

## 6. 与 ACL 读取链路对接

### 6.1 OM2 加载态
- OM2 加载阶段读取 `op_attr.json` 原文，保存到 `RunModelInfo::op_attr_json`。

### 6.2 GetDescFromFile/GetDescFromMem
- 识别 OM2 后解析 `op_attr.json`，灌入 `aclmdlDesc::opAttrValueMap`。

### 6.3 GetOpAttr
- 只从 `modelDesc->opAttrValueMap` 读取。
- 命中返回；未命中返回既有“未找到/不支持”语义。
- 不做 OM2 运行时临时查询。

### 6.4 对外能力边界
- 当前仅对外支持 `ACL_ATTR_NAME_DATA_DUMP_ORIGIN_OP_NAMES`（保持现约束）。
- `op_attr.json` 可存更广属性，但 ACL 暴露由白名单控制。

---

## 7. 风险与结论

风险：
- 本方案依赖“算子名唯一”前提；若未来出现重名算子，单层 JSON 会覆盖。

结论：
- 按当前确认范围，采用单层 JSON 方案，保持实现最简。
- 若后续引入重名场景，再升级为数组结构并引入稳定主键（如 `op_id`）的兼容演进方案。