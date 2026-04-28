# 文件拆分方案细化

## 一、文件拆分目标

将当前的混合实现拆分为清晰的三层架构：
- **接口路由层**（libacl_mdl.so）
- **OM实现层**（libacl_mdl_impl.so）
- **OM2实现层+公共层**（libacl_mdl_impl_v2.so）

---

## 二、当前文件结构

```
api/acl/acl_model/
├── model/
│   ├── model.cpp                  # OM + OM2混合实现
│   ├── acl_aipp.cpp               # OM + OM2混合实现
│   ├── model_config.cpp           # 配置接口实现
│   ├── acl_resource_manager.h/cpp # 资源管理器（依赖graph）
├── types/
│   ├── model_desc_internal.h      # aclTensorDesc结构
├── CMakeLists.txt                 # 当前编译配置
```

---

## 三、拆分后文件结构

```
api/acl/acl_model/
├── model/
│   ├── model.cpp                  # OM专属实现（libacl_mdl_impl.so）
│   ├── model_v2.cpp               # OM2专属实现（新增，libacl_mdl_impl_v2.so）
│   ├── model_common.cpp           # 公共逻辑（新增，libacl_mdl_impl_v2.so）
│   ├── acl_aipp.cpp               # OM AIPP实现（libacl_mdl_impl.so）
│   ├── acl_aipp_v2.cpp            # OM2 AIPP实现（新增，libacl_mdl_impl_v2.so）
│   ├── model_config.cpp           # 配置接口实现（公共，libacl_mdl_impl_v2.so）
│   ├── acl_resource_manager.h/cpp # OM资源管理器（libacl_mdl_impl.so）
│   ├── acl_resource_manager_v2.h/cpp # OM2资源管理器（新增，libacl_mdl_impl_v2.so）
│   ├── model_router.cpp           # 接口路由层实现（libacl_mdl.so）
│   ├── model_router.h             # 路由接口定义（libacl_mdl.so）
│   ├── acl_mdl_impl.h             # OM Impl函数声明（libacl_mdl_impl.so）
│   ├── acl_mdl_impl_v2.h          # OM2 ImplV2函数声明（新增，libacl_mdl_impl_v2.so）
│   ├── is_om2_model.h/cpp         # OM2判断接口（公共，libacl_mdl_impl_v2.so）
│   ├── dataset_convert.cpp        # Dataset转Tensor公共函数（公共，libacl_mdl_impl_v2.so）
│   ├── tensor_desc_convert.h/cpp  # TensorDesc转换函数（新增，公共，libacl_mdl_impl_v2.so）
│   ├── bundle_manager.cpp         # OM Bundle管理（libacl_mdl_impl.so）
│   ├── bundle_manager_v2.cpp      # OM2 Bundle管理（新增，libacl_mdl_impl_v2.so）
├── types/
│   ├── model_desc_internal.h      # aclTensorDesc结构（公共，libacl_mdl_impl_v2.so）
│   ├── model_desc_internal.cpp    # 公共数据结构操作（公共，libacl_mdl_impl_v2.so）
│   ├── bundle_model_info.h        # BundleModelInfoV2结构（公共，libacl_mdl_impl_v2.so）
├── CMakeLists.txt                 # 更新后的编译配置
```

---

## 四、文件内容划分原则

### 4.1 model.cpp 拆分规则

| 函数类别 | model.cpp（OM） | model_v2.cpp（OM2） | model_common.cpp（公共） |
|---------|----------------|--------------------|--------------------|
| **OM Impl函数** | aclmdlLoadFromFileImpl, aclmdlExecuteImpl等 | - | - |
| **OM2 ImplV2函数** | - | aclmdlLoadFromFileImplV2, aclmdlExecuteImplV2等 | - |
| **OM内部辅助** | LoadFromFile, UnloadModelInner等 | - | - |
| **OM2内部辅助** | - | Om2ModelLoadFromFileWithMem等 | - |
| **公共辅助** | - | - | ConvertDatasetToTensors, PopulateAclmdlDesc等 |
| **判断接口** | - | - | IsOm2ModelByPath, IsOm2ModelByData |

### 4.2 model.cpp 拆分示例

#### 原model.cpp（混合）：
```cpp
aclError aclmdlLoadFromFileImpl(const char *modelPath, uint32_t *modelId) {
    bool isOm2Model = IsOm2ModelByPath(modelPath);
    if (isOm2Model) {
        return Om2ModelLoadFromFileWithMem(modelPath, modelId);  // OM2路径
    } else {
        return LoadFromFile(modelPath, modelId);  // OM路径
    }
}
```

#### 拆分后：

**model.cpp（OM专属）**：
```cpp
aclError aclmdlLoadFromFileImpl(const char *modelPath, uint32_t *modelId) {
    return LoadFromFile(modelPath, modelId);  // 仅OM逻辑
}

aclError LoadFromFile(const char *modelPath, uint32_t *modelId) {
    // OM加载逻辑（依赖graph, gert）
    // ...
}
```

**model_v2.cpp（OM2专属）**：
```cpp
aclError aclmdlLoadFromFileImplV2(const char *modelPath, uint32_t *modelId) {
    return Om2ModelLoadFromFileWithMem(modelPath, modelId);  // 仅OM2逻辑
}

aclError Om2ModelLoadFromFileWithMem(const char *modelPath, uint32_t *modelId) {
    // OM2加载逻辑（依赖om2_executor）
    // ...
}
```

**model_common.cpp（公共）**：
```cpp
aclError IsOm2ModelByPath(const char *modelPath, bool *isOm2) {
    // 公共判断逻辑
    // ...
}

aclError ConvertDatasetToTensors(aclmdlDataset *dataset, std::vector<gert::Tensor *> &tensors) {
    // 公共转换逻辑
    // ...
}
```

---

## 五、头文件依赖关系

### 5.1 model_router.h（路由层）

```cpp
#pragma once
#include "acl_mdl.h"
#include "acl_mdl_impl_v2.h"  // OM2判断接口

// 路由层函数声明
ACL_FUNC_VISIBILITY aclError aclmdlLoadFromFile(const char *modelPath, uint32_t *modelId);
ACL_FUNC_VISIBILITY aclError aclmdlExecute(uint32_t modelId, aclmdlDataset *input, aclmdlDataset *output);
// ... 所有公开接口
```

### 5.2 acl_mdl_impl.h（OM Impl函数声明）

```cpp
#pragma once
#include "acl_mdl.h"

// OM Impl函数声明
ACL_FUNC_VISIBILITY aclError aclmdlLoadFromFileImpl(const char *modelPath, uint32_t *modelId);
ACL_FUNC_VISIBILITY aclError aclmdlExecuteImpl(uint32_t modelId, aclmdlDataset *input, aclmdlDataset *output);
ACL_FUNC_VISIBILITY aclError aclmdlUnloadImpl(uint32_t modelId);
// ... 所有OM Impl函数
```

### 5.3 acl_mdl_impl_v2.h（OM2 ImplV2 + 公共接口声明）

```cpp
#pragma once
#include "acl_mdl.h"

// OM2 ImplV2函数声明
ACL_MDL_V2_API aclError aclmdlLoadFromFileImplV2(const char *modelPath, uint32_t *modelId);
ACL_MDL_V2_API aclError aclmdlExecuteImplV2(uint32_t modelId, aclmdlDataset *input, aclmdlDataset *output);
ACL_MDL_V2_API aclError aclmdlUnloadImplV2(uint32_t modelId);
// ... 所有OM2 ImplV2函数

// 公共判断接口声明
ACL_MDL_V2_API aclError IsOm2ModelByPath(const char *modelPath, bool *isOm2);
ACL_MDL_V2_API aclError IsOm2ModelByData(const void *modelData, size_t modelSize, bool *isOm2);
ACL_MDL_V2_API bool IsOm2ModelById(uint32_t modelId);
ACL_MDL_V2_API bool IsOm2BundleById(uint32_t bundleId);
```

---

## 六、CMakeLists.txt 更新

```cmake
# api/acl/acl_model/CMakeLists.txt

# 1. 接口路由层（libacl_mdl.so）
add_library(acl_mdl SHARED
    model/model_router.cpp
)

target_link_libraries(acl_mdl PRIVATE
    acl_mdl_impl       # OM实现层
    acl_mdl_impl_v2    # OM2实现层 + 公共层
)

# 2. OM实现层（libacl_mdl_impl.so）
add_library(acl_mdl_impl SHARED
    model/model.cpp
    model/acl_aipp.cpp
    model/bundle_manager.cpp
    model/acl_resource_manager.cpp
)

target_link_libraries(acl_mdl_impl PRIVATE
    acl_mdl_impl_v2    # 依赖公共层（新增）
    ge_executor_shared # OM底层依赖
    graph
    gert
    runtime
)

# 3. OM2实现层 + 公共层（libacl_mdl_impl_v2.so）
add_library(acl_mdl_impl_v2 SHARED
    model/model_v2.cpp          # OM2专属实现
    model/model_common.cpp      # 公共逻辑
    model/acl_aipp_v2.cpp       # OM2 AIPP实现
    model/bundle_manager_v2.cpp # OM2 Bundle管理
    model/acl_resource_manager_v2.cpp # OM2资源管理器
    model/model_config.cpp      # 配置接口实现
    model/is_om2_model.cpp      # OM2判断接口
    model/dataset_convert.cpp   # Dataset转换公共函数
    types/model_desc_internal.cpp # 公共数据结构操作
    types/om2_tensor_desc.cpp   # Om2TensorDesc类实现
    types/bundle_model_info.cpp # BundleModelInfoV2结构
)

target_link_libraries(acl_mdl_impl_v2 PRIVATE
    om2_executor    # OM2底层依赖
    c_sec           # 安全库
    runtime         # 运行时
)

# 4. 导出符号配置
set_target_properties(acl_mdl_impl PROPERTIES
    OUTPUT_NAME "acl_mdl_impl"
    VERSION 1.0.0
    SOVERSION 1
)

set_target_properties(acl_mdl_impl_v2 PROPERTIES
    OUTPUT_NAME "acl_mdl_impl_v2"
    VERSION 1.0.0
    SOVERSION 1
)

# 5. 编译选项
target_compile_options(acl_mdl_impl_v2 PRIVATE
    -fvisibility=hidden  # 默认隐藏符号
)

# 导出符号宏定义
target_compile_definitions(acl_mdl_impl_v2 PRIVATE
    ACL_MDL_V2_API=__attribute__((visibility("default")))
)
```

---

## 七、编译产物

```
build/api/acl/acl_model/
├── libacl_mdl.so              # 接口路由层
├── libacl_mdl_impl.so         # OM实现层
├── libacl_mdl_impl_v2.so      # OM2实现层 + 公共层
└── stub/
│   └── libacl_mdl_impl.so     # 桩so（modena形态）
```

---

## 八、依赖关系图

```mermaid
graph TB
    A["libacl_mdl.so<br/>接口路由层"]
    B["libacl_mdl_impl.so<br/>OM实现层"]
    C["libacl_mdl_impl_v2.so<br/>OM2实现层+公共层"]

    D1["ge_executor_shared"]
    D2["graph"]
    D3["gert"]
    D4["om2_executor"]
    D5["runtime"]

    A --> B
    A --> C
    B --> C
    B --> D1
    B --> D2
    B --> D3
    C --> D4
    C --> D5

    B --> D5
    C --> D5

    style C fill:#ccffcc,stroke:#00aa00
    style D4 fill:#ccccff
```

---

## 九、符号导出策略

| so | 导出符号范围 | 符号命名规则 |
|----|------------|------------|
| **libacl_mdl.so** | aclmdl* 公开接口 | ACL_FUNC_VISIBILITY |
| **libacl_mdl_impl.so** | aclmdl*Impl OM实现函数 | ACL_FUNC_VISIBILITY |
| **libacl_mdl_impl_v2.so** | aclmdl*ImplV2 + IsOm2Model* 公共接口 | ACL_MDL_V2_API |

---

## 十、modena 形态桩 so 生成

### 10.1 桩 so 生成脚本更新

```python
# scripts/generate_impl_stub.py

def parse_acl_mdl_impl_functions(header_path):
    """解析 acl_mdl_impl.h，提取 OM Impl 函数声明"""
    impl_functions = []
    with open(header_path, 'r') as f:
        content = f.read()

    # 匹配 ACL_FUNC_VISIBILITY aclError aclmdl*Impl 函数
    pattern = r'ACL_FUNC_VISIBILITY\s+(aclError)\s+(aclmdl\w+Impl)\s*\(([^)]*)\)'
    for match in re.finditer(pattern, content):
        impl_functions.append({
            'return_type': match.group(1),
            'func_name': match.group(2),
            'params': match.group(3)
        })
    return impl_functions

def generate_stub_cpp(impl_functions, output_path):
    """生成桩 cpp 文件"""
    lines = [
        '// Auto-generated stub file for libacl_mdl_impl.so',
        '#include "acl_base.h"',
        ''
    ]

    for func in impl_functions:
        lines.append(f'{func["return_type"]} {func["func_name"]}({func["params"]}) {{')
        lines.append('    return ACL_ERROR_API_NOT_SUPPORT;')
        lines.append('}')
        lines.append('')

    with open(output_path, 'w') as f:
        f.write('\n'.join(lines))
```

### 10.2 CMake 桩 so 编译配置

```cmake
# 始终编译桩so（不受形态控制）
execute_process(
    COMMAND ${PYTHON_EXECUTABLE}
        ${CMAKE_SOURCE_DIR}/scripts/generate_impl_stub.py
        ${CMAKE_SOURCE_DIR}/api/acl/acl_model/model/acl_mdl_impl.h
        ${CMAKE_CURRENT_BINARY_DIR}/stub/acl_mdl_impl_stub.cpp
)

add_library(acl_mdl_impl_stub SHARED
    ${CMAKE_CURRENT_BINARY_DIR}/stub/acl_mdl_impl_stub.cpp
)

set_target_properties(acl_mdl_impl_stub PROPERTIES
    OUTPUT_NAME "acl_mdl_impl"
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/stub"
)
```

---

## 十一、文件拆分工作量估算

| 拆分项 | 工作量（人天） | 说明 |
|--------|-------------|------|
| model.cpp拆分 | 1.0 | 提取OM Impl函数，删除OM2逻辑 |
| model_v2.cpp创建 | 1.0 | 提取OM2 ImplV2函数，创建新文件 |
| model_common.cpp创建 | 0.5 | 提取公共函数，创建新文件 |
| acl_aipp.cpp拆分 | 0.5 | 拆分OM AIPP和OM2 AIPP |
| acl_resource_manager_v2创建 | 0.5 | 创建OM2资源管理器 |
| bundle_manager_v2创建 | 0.5 | 创建OM2 Bundle管理 |
| om2_tensor_desc创建 | 0.3 | 创建Om2TensorDesc类 |
| model_router创建 | 0.3 | 创建接口路由层 |
| CMakeLists.txt更新 | 0.3 | 更新编译配置 |
| **总计** | **4.6** | 约36.8小时 |

---

## 十二、拆分风险与应对

| 风险 | 影响 | 应对措施 |
|-----|-----|---------|
| **符号导出错误** | 编译失败，链接错误 | 使用nm工具验证导出符号，逐个检查 |
| **依赖关系混乱** | 循环依赖，编译失败 | 按依赖图严格分层，B依赖C，A依赖B+C |
| **代码遗漏** | 功能缺失 | 使用git diff对比原model.cpp，确保无遗漏 |
| **头文件引用错误** | 编译失败 | 逐个文件检查头文件引用，更新include路径 |
| **测试回归** | 功能异常 | 分阶段编译测试，先编译公共层，再编译OM/OM2层 |

---

## 十三、拆分验收标准

1. ✅ libacl_mdl_impl.so 不依赖 om2_executor
2. ✅ libacl_mdl_impl_v2.so 不依赖 graph, gert
3. ✅ 符号导出符合预期（nm工具验证）
4. ✅ OM模型加载执行功能正常（回归测试）
5. ✅ OM2模型加载执行功能正常（新功能测试）
6. ✅ 桩 so 编译成功，包含所有 OM Impl 函数