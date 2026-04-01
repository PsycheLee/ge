# OM2外置权重加载执行设计

## 1. 概述

本文档描述 OM2 在运行时加载执行阶段如何处理外置权重（FileConstant）。核心设计是引入 `Om2ModelLoadArg` 结构体，由 ACL 层构造并传递给 `om2_model_executor`，承载用户通过 `aclmdlSetExternalWeightAddress` 设置的外置权重内存信息。

---

## 2. 核心数据结构

### 2.1 Om2ModelLoadArg

OM2 模型加载参数，完全对齐 `ge_executor.h::ModelLoadArg`。

```cpp
struct Om2ModelLoadArg {
  void *dev_ptr = nullptr;
  size_t mem_size = 0U;
  void *weight_ptr = nullptr;
  size_t weight_size = 0U;
  RtSession *rt_session = nullptr;
  std::vector<ge::FileConstantMem> file_constant_mems;
  bool need_clear_dfx_cache = false;
};
```

**字段说明：**

| 字段 | 类型 | 用途 | 备注 |
|------|------|------|------|
| dev_ptr | void* | 工作内存起始地址 | 模型运行时的中间数据内存 |
| mem_size | size_t | 工作内存大小 | 字节数 |
| weight_ptr | void* | 内嵌权重内存地址 | 当权重内嵌于 OM2 包时使用 |
| weight_size | size_t | 内嵌权重大小 | 字节数 |
| rt_session | RtSession* | 运行时会话 | 管理运行时资源 |
| file_constant_mems | std::vector<ge::FileConstantMem> | 外置权重数组 | 用户预分配的权重内存映射 |
| need_clear_dfx_cache | bool | 是否清理 DFX 缓存 | 调试和分析相关 |

其中 `FileConstantMem` 来自 `ge_types.h`：
```cpp
struct FileConstantMem {
  std::string file_name;     // 权重文件名（如 "constant_0"）
  const void *device_mem;    // 用户预分配的设备内存地址
  size_t mem_size;           // 内存大小（bytes）
};
```

---

## 3. 函数签名修改

### 3.1 LoadOm2ExecutorFromData

**原签名：**
```cpp
std::unique_ptr<Om2ModelExecutor> LoadOm2ExecutorFromData(
    ge::ModelData &model_data,
    ge::graphStatus &error_code);
```

**新签名：**
```cpp
std::unique_ptr<Om2ModelExecutor> LoadOm2ExecutorFromData(
    ge::ModelData &model_data,
    const Om2ModelLoadArg &load_arg,
    ge::graphStatus &error_code);
```

**参数说明：**
- `model_data`：模型数据（OM2 包）
- `load_arg`：加载参数，由 ACL 层构造，包含工作内存、权重内存、外置权重映射等
- `error_code`：错误码输出参数

---

## 4. 与 ge_executor.h::ModelLoadArg 的对应关系

| ge_executor.h::ModelLoadArg | Om2ModelLoadArg | 说明 |
|-----|-----|------|
| std::vector<FileConstantMem> file_constant_mems | const Om2FileConstantMem *file_constant_mems + size_t file_constant_mems_count | POD 化，避免 so 边界的 STL 兼容问题；FileConstantMem 中的 std::string file_name 改为 const char* |
| void *dev_ptr, size_t mem_size | 直接保留 | 工作内存配置 |
| void *weight_ptr, size_t weight_size | 直接保留 | 权重内存配置 |
| gert::RtSession *rt_session | 直接保留 | 运行时会话 |
| bool need_clear_dfx_cache | 直接保留 | 调试配置 |

---

## 5. 调用流程（高层）

```
ACL API (aclmdlLoadFromFileWithMem / aclmdlLoadFromMemWithMem)
  ↓
ACL 层组装 Om2ModelLoadArg
  ├─ dev_ptr/mem_size ← 用户通过内存管理接口提供
  ├─ weight_ptr/weight_size ← 用户预分配或为 nullptr
  ├─ rt_session ← 当前会话
  ├─ file_constant_mems ← aclmdlSetExternalWeightAddress 记录的外置权重
  └─ file_constant_mems_count ← 调用次数
  ↓
LoadOm2ExecutorFromData(model_data, load_arg, error_code)
  ↓
Om2ModelExecutor::Load(model_data, load_arg)
  ├─ 解析 OM2 archive（constant_* 文件）
  ├─ 如果 file_constant_mems 非空 → 使用外置权重
  ├─ 否则 → 使用内嵌权重或 weight_ptr
  └─ 调用编译生成的 create_func 初始化模型
```

---

## 6. 位置定义

文件路径：`inc/framework/runtime/om2_model_executor.h`

两个结构体定义在 `namespace gert` 内，紧邻 `Om2ModelExecutor` 类定义。

---

## 7. 下一步

1. **om2_model_executor.cc 内部处理**：`Om2ModelExecutor::Load` 接收 `load_arg` 后如何处理外置权重
2. **地址映射机制**：如何将 file_name 映射到实际的 device_mem
3. **与 create_func 的交互**：是否直接透传 load_arg，还是在 executor 层处理

