# GeTensorDesc/TensorDesc 依赖错误修正清单

## 一、修正说明

已在 `.claude/plans/ge_tensor_desc_correction.md` 中详细说明了错误原因和正确理解。

**核心错误**：
- ❌ 原设计：aclTensorDesc包含GeTensorDesc/Om2TensorDesc对象
- ✅ 正确：aclTensorDesc是独立结构体，不包含TensorDesc对象

**关键修正**：
- ✅ aclTensorDesc结构保持不变（已是独立结构）
- ✅ OM路径：从ge::GeTensorDesc转换填充aclTensorDesc
- ✅ OM2路径：从ge::TensorDesc转换填充aclTensorDesc
- ✅ 不需要新增Om2TensorDesc类
- ✅ OM2路径仍依赖graph（轻量级）

---

## 二、已修正的文档

### ✅ 1. 关键类设计细化文档

**文件**：`.claude/plans/key_classes_design.md`

**修正内容**：
- 删除"Om2TensorDesc类设计"章节（第二章节）
- 新增"aclTensorDesc结构正确理解"章节
- 新增"TensorDesc转换函数设计"章节
- 修正"关键类编译依赖关系"章节
- 修正"关键类编译策略"章节
- 新增"总结"章节说明修正要点

---

## 三、待修正的文档清单

### ⏳ 2. 加载执行类接口适配文档

**文件**：`.claude/plans/module1_load_execute_adaptation.md`

**需要修正的章节**：
- 2.4.3 OM2实现层实现
- 2.4.4 关键辅助函数

**修正要点**：
```cpp
// 原错误实现：
aclError PopulateAclmdlDescFromOm2TensorDescs(...)

// 修正后正确实现：
aclError PopulateAclmdlDescFromTensorDescs(
    aclmdlDesc *modelDesc,
    const std::vector<ge::TensorDesc> &input_descs,
    const std::vector<ge::TensorDesc> &output_descs) {

    // 使用转换函数填充aclTensorDesc
    return acl::PopulateAclmdlDescFromTensorDescs(modelDesc, input_descs, output_descs);
}
```

---

### ⏳ 3. 文件拆分方案细化文档

**文件**：`.claude/plans/file_split_design.md`

**需要修正的章节**：
- 三、拆分后文件结构
- 六、CMakeLists.txt更新

**修正要点**：
- 删除文件：`types/om2_tensor_desc.h/cpp`（不需要创建）
- 新增文件：`model/tensor_desc_convert.h/cpp`（TensorDesc转换函数）
- 修正CMake配置：
```cmake
# 删除错误的配置
# types/om2_tensor_desc.cpp（删除）

# 新增正确配置
model/tensor_desc_convert.cpp（新增）

# 新增依赖
target_link_libraries(acl_mdl_impl_v2 PRIVATE
    graph  # 新增依赖（TensorDesc需要）
    graph_base
    om2_executor
)
```

---

### ⏳ 4. STC测试用例文档

**文件**：`.claude/plans/stc_test_cases_full.md`

**需要修正的测试用例**：
- TC-006: aclmdlGetDesc_OM2模型描述获取验证

**修正要点**：
```
原错误预期：
- aclTensorDesc内部使用Om2TensorDesc（is_om2=true）

修正后正确预期：
- aclTensorDesc结构体保持不变（不包含Om2TensorDesc）
- OM路径：aclTensorDesc从GeTensorDesc填充
- OM2路径：aclTensorDesc从TensorDesc填充
```

---

### ⏳ 5. 设计方案细化汇总文档

**文件**：`business/acl_mdl模块支持OM2需求设计方案细化汇总.md`

**需要修正的章节**：
- 2.2 关键类设计
- 2.3 接口适配方案（多个章节）
- 2.4 文件拆分方案
- 2.5 STC测试用例设计
- 三、工作量汇总估算
- 四、关键技术决策

**修正要点**：
- 删除所有Om2TensorDesc相关描述
- 新增TensorDesc转换函数相关描述
- 修正依赖关系描述（OM2仍依赖graph）
- 修正工作量估算（删除Om2TensorDesc实现，新增转换函数实现）
- 修正aclTensorDesc理解描述

---

### ⏳ 6. 原设计文档

**文件**：`business/acl_mdl模块支持OM2需求设计.md`

**需要修正的章节**：
- 1.4.3 GeTensorDesc依赖解耦

**修正要点**：
```
原错误描述：
aclmdlGetDesc返回的aclTensorDesc内部使用了ge::GeTensorDesc，
该类依赖GE图相关so（graph, gert）。

修正后正确描述：
aclmdlGetDesc返回的aclTensorDesc结构体直接存储Tensor属性，
使用ge::SmallVector存储dims（依赖graph_base）。
aclTensorDesc不包含GeTensorDesc或TensorDesc对象。

OM路径：从ge::GeTensorDesc转换填充aclTensorDesc
OM2路径：从ge::TensorDesc转换填充aclTensorDesc
```

---

## 四、修正操作建议

### 方案A：逐个文档手动修正（推荐）

**优点**：精确控制，避免遗漏
**缺点**：工作量较大

**操作步骤**：
1. 按照上述清单逐个打开文档
2. 根据修正要点修改错误章节
3. 验证修改后的逻辑一致性

---

### 方案B：使用Edit工具批量修正

**优点**：快速高效
**缺点**：可能遗漏细节

**操作步骤**：
1. 使用Edit工具替换关键词："Om2TensorDesc" → "TensorDesc转换函数"
2. 使用Edit工具删除错误章节："Om2TensorDesc类设计"
3. 手动验证关键章节的正确性

---

## 五、修正后的核心变化总结

### 删除的内容（错误设计）

| 删除项 | 原文档位置 | 删除原因 |
|--------|-----------|---------|
| Om2TensorDesc类定义 | key_classes_design.md | aclTensorDesc已是独立结构，不需要新增类 |
| aclTensorDesc双路径设计 | key_classes_design.md | aclTensorDesc不包含TensorDesc对象 |
| om2_tensor_desc.h/cpp文件 | file_split_design.md | 不需要创建 |
| OM2路径不依赖graph | 多处文档 | OM2路径仍依赖graph（TensorDesc需要） |
| aclTensorDesc.is_om2字段 | 多处文档 | aclTensorDesc不需要路径标识 |

### 新增的内容（正确设计）

| 新增项 | 新增位置 | 新增原因 |
|--------|---------|---------|
| TensorDesc转换函数 | key_classes_design.md | 需要从GeTensorDesc/TensorDesc填充aclTensorDesc |
| tensor_desc_convert.h/cpp文件 | file_split_design.md | 转换函数实现文件 |
| graph依赖（OM2路径） | file_split_design.md | TensorDesc需要graph库 |

### 修正后的依赖关系

| 路径 | TensorDesc类型 | graph依赖 | graph_base依赖 |
|-----|---------------|----------|---------------|
| OM | ge::GeTensorDesc | ✅ 完整graph | ✅ graph_base |
| OM2 | ge::TensorDesc | ✅ graph（轻量级） | ✅ graph_base |
| aclTensorDesc | 无（独立结构） | ❌ 不依赖graph | ✅ 仅依赖graph_base（SmallVector） |

---

## 六、修正验证建议

修正完成后，请验证以下关键点：

1. ✅ 所有文档中不再出现"Om2TensorDesc"（除非是修正说明文档）
2. ✅ aclTensorDesc被正确描述为"独立结构体"
3. ✅ OM2路径被正确描述为"依赖graph（轻量级）"
4. ✅ 文件拆分方案包含tensor_desc_convert文件
5. ✅ CMake配置包含graph依赖（acl_mdl_impl_v2）
6. ✅ 测试用例预期结果正确（不包含Om2TensorDesc）

---

## 七、修正后的工作量变化

| 工作项 | 原估算 | 修正后估算 | 变化原因 |
|--------|--------|-----------|---------|
| Om2TensorDesc设计与实现 | 0.8人天 | 0人天 | 删除（不需要） |
| TensorDesc转换函数实现 | 未估算 | 0.2人天 | 新增（必需） |
| aclTensorDesc双路径适配 | 0.3人天 | 0人天 | 删除（aclTensorDesc保持不变） |
| **总工作量变化** | - | **减少0.9人天** | 设计更简单 |

---

## 八、总结

本次修正发现了一个关键错误：aclTensorDesc结构体本身已经是独立设计，不需要新增Om2TensorDesc类。修正后的设计更简单、更符合实际代码结构：

1. aclTensorDesc结构体保持不变（仅依赖graph_base）
2. OM路径使用ge::GeTensorDesc + 转换函数
3. OM2路径使用ge::TensorDesc + 转换函数
4. 不需要新增Om2TensorDesc类
5. OM2路径仍依赖graph（但更轻量）

请按照本清单逐个修正文档，修正完成后设计方案将更加准确和简洁。