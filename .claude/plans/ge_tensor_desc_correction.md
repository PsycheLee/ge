# GeTensorDesc/TensorDesc 依赖错误修正说明

## 一、错误确认

**原设计文档错误**：
- 原文档说"GeTensorDesc依赖graph库"
- 实际代码中使用的是 `ge::GeTensorDesc` 和 `ge::TensorDesc`

**实际代码使用情况**（model.cpp）：
```cpp
// OM路径：使用 ge::GeTensorDesc
std::vector<ge::GeTensorDesc> inputGeDesc;
ge::GeTensorDesc geTensorDescTmp(shape);

// OM2路径：使用 ge::TensorDesc
std::vector<ge::TensorDesc> inputDesc;
std::vector<ge::TensorDesc> outputDesc;
```

## 二、正确的类名和依赖关系

### 2.1 OM路径：ge::GeTensorDesc

| 项目 | ge::GeTensorDesc |
|-----|------------------|
| **命名空间** | ge |
| **类名** | GeTensorDesc |
| **依赖库** | graph, graph_base |
| **头文件** | graph/ge_tensor.h（推测） |
| **特点** | 完整的TensorDesc实现，包含所有GE特性 |

### 2.2 OM2路径：ge::TensorDesc

| 项目 | ge::TensorDesc |
|-----|----------------|
| **命名空间** | ge |
| **类名** | TensorDesc |
| **依赖库** | graph（轻量级）或独立实现 |
| **头文件** | graph/tensor.h（推测） |
| **特点** | 轻量级TensorDesc，可能不依赖完整graph库 |

### 2.3 aclTensorDesc结构

```cpp
// api/acl/acl_model/types/tensor_desc_internal.h

struct aclTensorDesc {
    aclDataType dataType;
    aclFormat format;
    ge::SmallVector<int64_t, ...> dims;  // 使用ge::SmallVector（依赖graph_base）
    std::string name;
    std::vector<std::pair<int64_t, int64_t>> shapeRange;
    // ... 其他字段
};
```

**关键发现**：
- aclTensorDesc结构体直接存储Tensor属性，不包含GeTensorDesc或TensorDesc对象
- aclTensorDesc使用ge::SmallVector（依赖graph_base，但不依赖完整graph库）
- aclTensorDesc是独立的C结构体，与GeTensorDesc/TensorDesc是不同的类型

## 三、设计文档错误修正

### 3.1 原设计文档错误章节（需修正）

**原文档章节**：1.4.3 GeTensorDesc依赖解耦

**原文档错误描述**：
```
aclmdlGetDesc返回的aclTensorDesc内部使用了ge::GeTensorDesc，
该类依赖GE图相关so（graph, gert）。
```

**修正后的描述**：
```
aclmdlGetDesc返回的aclTensorDesc结构体直接存储Tensor属性，
使用ge::SmallVector存储dims（依赖graph_base）。
aclTensorDesc不包含GeTensorDesc或TensorDesc对象。

OM路径：从ge::GeTensorDesc转换填充aclTensorDesc
OM2路径：从ge::TensorDesc转换填充aclTensorDesc
```

### 3.2 aclTensorDesc使用方式修正

**原文档错误**：
```cpp
struct aclTensorDesc {
    ge::GeTensorDesc ge_tensor_desc;  // OM路径使用
    acl::Om2TensorDesc om2_tensor_desc; // OM2路径使用（新增）
    bool is_om2;
};
```

**修正后的正确方式**：
```cpp
// aclTensorDesc结构体保持不变（已经是独立的）
struct aclTensorDesc {
    aclDataType dataType;
    aclFormat format;
    ge::SmallVector<int64_t, ...> dims;  // 依赖graph_base
    std::string name;
    // ... 其他字段（与原结构一致）
};

// OM路径：从GeTensorDesc填充aclTensorDesc
aclTensorDesc *CreateAclTensorDescFromGeTensorDesc(const ge::GeTensorDesc &ge_desc) {
    aclTensorDesc *desc = new aclTensorDesc();
    desc->dataType = ge_desc.GetDataType();
    desc->format = ge_desc.GetFormat();
    desc->dims = ge_desc.GetShape().GetDims();  // 转换dims
    desc->name = ge_desc.GetName();
    return desc;
}

// OM2路径：从TensorDesc填充aclTensorDesc
aclTensorDesc *CreateAclTensorDescFromTensorDesc(const ge::TensorDesc &tensor_desc) {
    aclTensorDesc *desc = new aclTensorDesc();
    desc->dataType = tensor_desc.GetDataType();
    desc->format = tensor_desc.GetFormat();
    desc->dims = tensor_desc.GetShape();  // 转换dims
    desc->name = tensor_desc.GetName();
    return desc;
}
```

## 四、依赖关系修正

### 4.1 OM路径依赖

| 组件 | 依赖库 | 说明 |
|-----|--------|-----|
| **ge::GeTensorDesc** | graph, graph_base | 完整TensorDesc，依赖graph |
| **ge::SmallVector** | graph_base | 轻量级容器 |
| **aclTensorDesc填充** | 需graph（GeTensorDesc方法调用） | OM路径需graph库 |

### 4.2 OM2路径依赖

| 组件 | 依赖库 | 说明 |
|-----|--------|-----|
| **ge::TensorDesc** | graph（轻量级）或独立 | 轻量级TensorDesc，依赖较少 |
| **ge::SmallVector** | graph_base | 轻量级容器 |
| **aclTensorDesc填充** | 需graph（TensorDesc方法调用） | OM2路径仍需graph，但依赖更轻 |

### 4.3 aclTensorDesc依赖

| 组件 | 依赖库 | 说明 |
|-----|--------|-----|
| **aclTensorDesc结构体** | graph_base（ge::SmallVector） | 仅依赖graph_base，不依赖完整graph |
| **aclTensorDesc填充函数** | graph（GeTensorDesc/TensorDesc） | 填充时需调用GeTensorDesc/TensorDesc方法 |

## 五、关键结论修正

### 5.1 aclTensorDesc结构不需要双路径设计

**原文档错误结论**：
- aclTensorDesc需要双路径设计（包含GeTensorDesc和Om2TensorDesc）
- OM2路径需要新增Om2TensorDesc类

**修正后的正确结论**：
- aclTensorDesc结构体保持不变（已经是独立的C结构）
- 不需要新增Om2TensorDesc类
- OM路径：从GeTensorDesc转换填充aclTensorDesc
- OM2路径：从TensorDesc转换填充aclTensorDesc

### 5.2 Om2TensorDesc类设计不需要

**原文档错误设计**：
- 新增Om2TensorDesc类替代GeTensorDesc

**修正后的正确设计**：
- **不需要新增Om2TensorDesc类**
- aclTensorDesc已经是独立结构体
- OM2路径直接使用ge::TensorDesc（已存在）
- 需实现转换函数：TensorDesc → aclTensorDesc

### 5.3 graph依赖解耦策略修正

**原文档错误策略**：
- OM2路径不依赖graph库（通过Om2TensorDesc）

**修正后的正确策略**：
- OM2路径仍依赖graph库（ge::TensorDesc）
- OM2路径依赖graph（轻量级），不依赖完整graph特性
- aclTensorDesc结构仅依赖graph_base（ge::SmallVector）

## 六、文件拆分修正

### 6.1 不需要的文件（删除）

**原文档错误文件**：
- `types/om2_tensor_desc.h/cpp` - **不需要创建**

### 6.2 需要创建的文件（修正）

**修正后的文件**：
- `model/tensor_desc_convert.cpp` - TensorDesc转换函数
  - `CreateAclTensorDescFromGeTensorDesc`
  - `CreateAclTensorDescFromTensorDesc`
  - `PopulateAclmdlDescFromGeTensorDescs`
  - `PopulateAclmdlDescFromTensorDescs`

### 6.3 CMakeLists.txt 修正

**修正前（错误）**：
```cmake
add_library(acl_mdl_impl_v2 SHARED
    types/om2_tensor_desc.cpp  # 错误：不需要
)
```

**修正后（正确）**：
```cmake
add_library(acl_mdl_impl_v2 SHARED
    model/tensor_desc_convert.cpp  # 新增：TensorDesc转换
)

target_link_libraries(acl_mdl_impl_v2 PRIVATE
    graph          # 需依赖graph（TensorDesc）
    graph_base     # 需依赖graph_base（SmallVector）
    om2_executor
)
```

## 七、测试用例修正

### 7.1 TC-006修正

**原测试用例错误预期**：
- aclTensorDesc内部使用Om2TensorDesc（is_om2=true）

**修正后的正确预期**：
- aclTensorDesc结构体保持不变（不包含Om2TensorDesc）
- OM路径：aclTensorDesc从GeTensorDesc填充
- OM2路径：aclTensorDesc从TensorDesc填充

## 八、文档更新清单

需要修正的文档：
1. ✅ `business/acl_mdl模块支持OM2需求设计.md` - 修正1.4.3章节
2. ✅ `.claude/plans/key_classes_design.md` - 删除Om2TensorDesc设计章节
3. ✅ `.claude/plans/module1_load_execute_adaptation.md` - 修正GetDescFromFile实现
4. ✅ `.claude/plans/file_split_design.md` - 删除om2_tensor_desc文件，新增tensor_desc_convert
5. ✅ `.claude/plans/stc_test_cases_full.md` - 修正TC-006预期结果
6. ✅ `business/acl_mdl模块支持OM2需求设计方案细化汇总.md` - 修正所有相关描述

## 九、修正后的核心架构

### 9.1 正确的依赖关系图

```
┌─────────────────────────────────────────────┐
│          aclTensorDesc结构体                 │
│  （独立C结构，不包含GeTensorDesc对象）         │
│  - dataType, format, dims(SmallVector)      │
│  - 依赖：graph_base (SmallVector)            │
└─────────────────────────────────────────────┘
              ↑                    ↑
              │填充                 │填充
              │                    │
┌──────────────────────┐  ┌──────────────────────┐
│  ge::GeTensorDesc    │  │  ge::TensorDesc      │
│  （OM路径）           │  │  （OM2路径）          │
│  - 依赖：graph       │  │  - 依赖：graph       │
│  - 完整特性          │  │  - 轻量级特性        │
└──────────────────────┘  └──────────────────────┘
```

### 9.2 修正后的工作量估算

| 原工作量项 | 修正后工作量 |
|-----------|------------|
| Om2TensorDesc设计与实现（已删除） | 0人天（删除） |
| TensorDesc转换函数实现（新增） | 0.2人天（新增） |
| **总工作量变化** | **减少1.0人天** |

---

## 十、总结

**修正要点**：
1. ❌ 原设计错误：aclTensorDesc包含GeTensorDesc对象 → ✅ aclTensorDesc是独立结构
2. ❌ 原设计错误：OM2路径需要Om2TensorDesc → ✅ OM2路径使用ge::TensorDesc（已存在）
3. ❌ 原设计错误：OM2路径不依赖graph → ✅ OM2路径仍依赖graph（轻量级）
4. ✅ 正确依赖：aclTensorDesc仅依赖graph_base（SmallVector）

**修正后的设计更简单**：
- 不需要新增Om2TensorDesc类
- 仅需实现TensorDesc转换函数
- aclTensorDesc结构保持不变
- OM和OM2路径都使用ge::TensorDesc体系（但依赖程度不同）