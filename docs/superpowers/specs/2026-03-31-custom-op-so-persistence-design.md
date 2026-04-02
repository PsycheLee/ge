# 自定义算子so文件落盘到om的完整方案设计

- 日期：2026-03-31
- 状态：设计中
- 适用范围：GE/ATC 离线编译，PortableOp类型自定义算子
- 关联文档：`2026-03-22-atc-custom-op-offline-compile-design.md`

---

## 1. 背景与问题定义

### 1.1 当前实现的问题

在 `feature/custom-op-serializable-support` 分支中，已经实现了：
- ✅ `CUSTOM_KERNELS` 分区：保存自定义算子的kernel bin数据
- ✅ `PortableOp` 接口：支持算子的 `Serialize/Deserialize`

但存在关键缺陷：
- ❌ **自定义算子的so文件（如 `libcust_opapi.so`）无法保存到om中**
- ❌ `GetSoInOmFlag()` 返回0，导致整个SO_BINS保存流程被跳过

### 1.2 根因分析

**SO_BINS分区的触发条件过于严格**：

| SoBinType | 位掩码 | 触发条件 |
|-----------|--------|----------|
| kSpaceRegistry | 0x8000 | 动态shape场景 |
| kOpMasterDevice | 0x4000 | 存在 `MODEL_TASK_PREPROCESS_KERNEL` 类型任务 |
| kAutofuse | 0x2000 | 节点有 `bin_file_path` 属性 |

**PortableOp类型的自定义算子不满足任何触发条件**：
- 不是动态shape场景
- 不生成预处理kernel任务
- 节点没有设置 `bin_file_path` 属性

**设计方案的矛盾**：
- 设计文档假设自定义算子so会被自动收集
- 但实际上 `GetSoBinData()` 只扫描环境变量指定的路径
- 自定义算子的so文件路径**没有被注册到GeRootModel的任何so集合中**

---

## 2. 设计目标

### 2.1 核心目标

使PortableOp类型的自定义算子能够将**so文件和kernel bin数据都保存到om文件中**，实现完全自包含的离线模型。

### 2.2 关键设计决策

1. ✅ **同时保存so文件和kernel bin数据**
   - so文件保存到 `SO_BINS` 分区
   - kernel bin保存到 `CUSTOM_KERNELS` 分区
   - om文件完全自包含，不依赖外部环境

2. ✅ **混合识别策略**
   - 优先使用 `dladdr` 自动识别so文件路径
   - 回退到环境变量路径扫描（`ASCEND_CUSTOM_OPP_PATH`）

3. ✅ **混合恢复策略**
   - 优先使用用户指定目录（环境变量 `GE_CUSTOM_OP_CACHE_DIR`）
   - 回退到临时目录（`/tmp/ge_custom_ops/<pid>_<timestamp>/`）

4. ✅ **新增 SoBinType::kCustomOp 类型**
   - 明确区分自定义算子so与其他类型
   - 位掩码：`0x1000` (bit 12)

5. ✅ **严格的保存错误处理，灵活的加载错误处理**
   - 保存阶段：so文件识别或读取失败则编译失败
   - 加载阶段：so恢复失败尝试回退，dlopen失败则加载失败

---

## 3. 架构设计

### 3.1 保存流程架构

```
ATC编译 → 收集自定义算子类型 → 识别so文件路径 → 保存到SO_BINS分区
                                ↓
                        序列化kernel bin → 保存到CUSTOM_KERNELS分区
```

**关键组件**：
- `GeRootModel::CheckAndSetCustomOpSo()` - 新增方法，检查并收集自定义算子so
- `GeRootModel::FindCustomOpSoFromEnvPath()` - 新增方法，从环境变量路径查找so
- `ModelHelper::SaveCustomOpSoBin()` - 新增方法，保存自定义算子so到OpSoStore
- `ModelHelper::SaveSoStoreModelPartitionInfo()` - 扩展现有方法，处理kCustomOp类型

### 3.2 加载流程架构

```
om加载 → 恢复so文件到目标目录 → dlopen加载so → 注册算子
              ↓
      恢复kernel bin → Deserialize到算子指定路径
```

**关键组件**：
- `CustomOpSoLoader` - 新增类，管理so文件的恢复、加载和生命周期
- `ModelHelper::LoadOpSoBin()` - 扩展现有方法，分离处理kCustomOp类型
- `ModelHelper::LoadCustomOpSoBins()` - 新增方法，处理自定义算子so的恢复和加载

---

## 4. 详细设计

### 4.1 类型定义和枚举扩展

#### 扩展 SoBinType 枚举

**文件**：`inc/graph_metadef/graph/op_so_bin.h`

```cpp
enum class SoBinType : uint16_t {
  kSpaceRegistry = 0,   // rt2 infer shape/tiling so
  kOpMasterDevice = 1,  // device端tiling so
  kAutofuse = 2,        // autofuse so
  kCustomOp = 3         // 自定义算子so (新增)
};
```

**位掩码分配**：
- kSpaceRegistry: `0x8000` (bit 15)
- kOpMasterDevice: `0x4000` (bit 14)
- kAutofuse: `0x2000` (bit 13)
- kCustomOp: `0x1000` (bit 12) - 新增

#### 新增环境变量定义

**文件**：`inc/framework/common/ge_inner_error_codes.h` 或相关配置头文件

```cpp
constexpr const char* GE_CUSTOM_OP_CACHE_DIR = "GE_CUSTOM_OP_CACHE_DIR";
```

### 4.2 GeRootModel 扩展

#### 新增成员和方法声明

**文件**：`base/common/model/ge_root_model.h`

```cpp
class GeRootModel {
 public:
  // 新增方法
  Status CheckAndSetCustomOpSo();
  const std::unordered_set<std::string>& GetCustomOpSoSet() const;

 private:
  Status FindCustomOpSoFromEnvPath(const std::string &op_type, std::string &so_path);

  std::unordered_set<std::string> custom_op_so_set_;  // 新增成员
};
```

#### CheckAndSetCustomOpSo 实现

**文件**：`base/common/model/ge_root_model.cc`

```cpp
Status GeRootModel::CheckAndSetCustomOpSo() {
  // 1. 遍历图中所有节点，收集使用的自定义算子类型
  std::set<std::string> used_custom_op_types;
  // 复用现有的 CollectUsedCustomOpTypes 方法
  if (root_graph_ != nullptr) {
    for (const auto &node : root_graph_->GetAllNodes()) {
      const std::string op_type = node->GetType();
      if (CustomOpFactory::IsExistOp(AscendString(op_type.c_str()))) {
        used_custom_op_types.insert(op_type);
      }
    }
  }

  const auto &subgraph_map = GetSubgraphInstanceNameToModel();
  for (const auto &subgraph_pair : subgraph_map) {
    const auto &ge_model = subgraph_pair.second;
    if (ge_model == nullptr || ge_model->GetGraph() == nullptr) {
      continue;
    }
    const auto &graph = ge_model->GetGraph();
    if (graph == root_graph_) {
      continue;
    }
    for (const auto &node : graph->GetAllNodes()) {
      const std::string op_type = node->GetType();
      if (CustomOpFactory::IsExistOp(AscendString(op_type.c_str()))) {
        used_custom_op_types.insert(op_type);
      }
    }
  }

  if (used_custom_op_types.empty()) {
    GELOGI("[CustomOp] No custom ops used in graph.");
    return SUCCESS;
  }

  // 2. 对每个自定义算子类型，识别其so文件路径
  for (const auto &op_type : used_custom_op_types) {
    auto op = CustomOpFactory::CreateCustomOp(AscendString(op_type.c_str()));
    GE_ASSERT_NOTNULL(op, "Create custom op failed, op_type:%s", op_type.c_str());

    // 只处理PortableOp类型
    auto *portable_op = dynamic_cast<PortableOp *>(op.get());
    if (portable_op == nullptr) {
      GELOGI("[CustomOp] Skip non-portable op: %s", op_type.c_str());
      continue;
    }

    // 3. 尝试通过dladdr自动识别so路径
    std::string so_path;
    Dl_info dl_info;
    void **vtable_ptr = *reinterpret_cast<void***>(op.get());
    if (dladdr(vtable_ptr, &dl_info) && dl_info.dli_fname != nullptr) {
      so_path = dl_info.dli_fname;
      GELOGI("[CustomOp] Auto-detected so: %s for op: %s", so_path.c_str(), op_type.c_str());
    } else {
      // 4. 回退到环境变量路径扫描
      GELOGW("[CustomOp] Failed to auto-detect so for op: %s, trying env path", op_type.c_str());
      GE_ASSERT_SUCCESS(FindCustomOpSoFromEnvPath(op_type, so_path),
                        "Cannot find so file for custom op: %s", op_type.c_str());
      GELOGI("[CustomOp] Found so from env path: %s for op: %s", so_path.c_str(), op_type.c_str());
    }

    // 5. 验证so文件存在且可读
    if (access(so_path.c_str(), R_OK) != 0) {
      GELOGE(FAILED, "[CustomOp] So file not accessible: %s", so_path.c_str());
      return FAILED;
    }

    custom_op_so_set_.insert(so_path);
  }

  // 6. 设置so标志位
  if (!custom_op_so_set_.empty()) {
    OpSoStoreUtils::SetSoBinType(SoBinType::kCustomOp, so_in_om_);
    GELOGI("[CustomOp] Collected %zu custom op so files, flag:0x%x",
           custom_op_so_set_.size(), so_in_om_);
  }

  return SUCCESS;
}

Status GeRootModel::FindCustomOpSoFromEnvPath(const std::string &op_type,
                                               std::string &so_path) {
  // 从ASCEND_CUSTOM_OPP_PATH等环境变量路径中查找so文件
  // 查找逻辑：
  // 1. 获取环境变量路径列表（优先级：ASCEND_CUSTOM_OPP_PATH > ASCEND_OPP_PATH/vendors）
  // 2. 在每个路径下扫描标准目录结构（op_proto/lib/{os}/{cpu}/）
  // 3. 查找包含算子注册信息的so文件（通过符号表或命名约定）
  // 4. 返回找到的第一个匹配的so文件路径

  std::vector<std::string> vendors;
  PluginManager::GetPackageSoPath(vendors);

  std::string host_env_os;
  std::string host_env_cpu;
  (void)GetThreadLocalContext().GetOption("ge.host_env_os", host_env_os);
  (void)GetThreadLocalContext().GetOption("ge.host_env_cpu", host_env_cpu);

  if (host_env_os.empty() || host_env_cpu.empty()) {
    GELOGE(FAILED, "[CustomOp] host_env_os or host_env_cpu not set");
    return FAILED;
  }

  const std::string os_cpu_type = host_env_os + "/" + host_env_cpu;

  for (const auto &vendor_path : vendors) {
    if (vendor_path.empty()) {
      continue;
    }

    // 构造op_proto路径
    std::string op_proto_path = vendor_path + "/op_proto/lib/" + os_cpu_type;

    // 扫描该目录下的so文件
    std::vector<std::string> so_files;
    PluginManager::GetFileListWithSuffix(op_proto_path, ".so", so_files);

    // 简化策略：返回第一个找到的so文件
    // 更严格的实现可以检查so文件是否包含该算子的注册符号
    if (!so_files.empty()) {
      so_path = so_files[0];
      return SUCCESS;
    }
  }

  GELOGE(FAILED, "[CustomOp] Cannot find so file for op: %s in env paths", op_type.c_str());
  return FAILED;
}

const std::unordered_set<std::string>& GeRootModel::GetCustomOpSoSet() const {
  return custom_op_so_set_;
}
```

#### 更新 CheckAndSetNeedSoInOM

```cpp
Status GeRootModel::CheckAndSetNeedSoInOM() {
  GE_ASSERT_SUCCESS(CheckAndSetSpaceRegistry(), "Check space registry failed.");
  GE_ASSERT_SUCCESS(CheckAndSetOpMasterDevice(), "Check op master device failed.");
  GE_ASSERT_SUCCESS(CheckAndSetAutofuseSo(), "Check autofuse so failed.");
  GE_ASSERT_SUCCESS(CheckAndSetCustomOpSo(), "Check custom op so failed.");  // 新增
  GELOGI("so in om flag:0x%x", so_in_om_);
  return SUCCESS;
}
```

### 4.3 CustomOpSoLoader 类设计

#### 类声明

**文件**：`base/common/helper/custom_op_so_loader.h`

```cpp
#ifndef GE_COMMON_HELPER_CUSTOM_OP_SO_LOADER_H
#define GE_COMMON_HELPER_CUSTOM_OP_SO_LOADER_H

#include <string>
#include <vector>
#include <mutex>
#include "framework/common/ge_inner_error_codes.h"

namespace ge {

class CustomOpSoLoader {
 public:
  // 获取单例
  static CustomOpSoLoader& GetInstance();

  // 确定so恢复目录（优先用户指定，回退到临时目录）
  Status GetRestoreDirectory(std::string &restore_dir);

  // 从SO_BINS分区恢复自定义算子so文件
  Status RestoreCustomOpSoFiles(const uint8_t *so_bins_data, size_t data_size,
                                const std::string &restore_dir,
                                std::vector<std::string> &restored_so_paths);

  // 加载恢复的so文件
  Status LoadRestoredSoFiles(const std::vector<std::string> &so_paths);

  // 清理临时so文件（析构时或显式调用）
  void CleanupTempSoFiles();

 private:
  CustomOpSoLoader() = default;
  ~CustomOpSoLoader();

  // 禁止拷贝和赋值
  CustomOpSoLoader(const CustomOpSoLoader&) = delete;
  CustomOpSoLoader& operator=(const CustomOpSoLoader&) = delete;

  std::vector<void*> loaded_handles_;  // dlopen返回的句柄
  std::vector<std::string> temp_so_paths_;  // 临时so文件路径，用于清理
  std::mutex mutex_;
};

}  // namespace ge

#endif  // GE_COMMON_HELPER_CUSTOM_OP_SO_LOADER_H
```

#### 类实现

**文件**：`base/common/helper/custom_op_so_loader.cc`

```cpp
Status CustomOpSoLoader::GetRestoreDirectory(std::string &restore_dir) {
  // 1. 优先使用用户指定目录
  const char *user_dir = std::getenv("GE_CUSTOM_OP_CACHE_DIR");
  if (user_dir != nullptr && strlen(user_dir) > 0) {
    restore_dir = user_dir;
    if (access(restore_dir.c_str(), W_OK) == 0) {
      GELOGI("[CustomOpSoLoader] Using user-specified cache dir: %s", restore_dir.c_str());
      return SUCCESS;
    }
    GELOGW("[CustomOpSoLoader] User dir not writable: %s, fallback to temp", restore_dir.c_str());
  }

  // 2. 回退到临时目录
  std::ostringstream oss;
  oss << "/tmp/ge_custom_ops/" << getpid() << "_" << time(nullptr);
  restore_dir = oss.str();
  GELOGI("[CustomOpSoLoader] Using temp cache dir: %s", restore_dir.c_str());
  return SUCCESS;
}

Status CustomOpSoLoader::RestoreCustomOpSoFiles(const uint8_t *so_bins_data,
                                                 size_t data_size,
                                                 const std::string &restore_dir,
                                                 std::vector<std::string> &restored_so_paths) {
  // 解析 SO_BINS，仅提取 kCustomOp 类型 so，落盘到 restore_dir
  // 写盘失败时：尝试回退目录一次，仍失败则返回 FAILED
  return SUCCESS;
}

Status CustomOpSoLoader::LoadRestoredSoFiles(const std::vector<std::string> &so_paths) {
  // 逐个 dlopen(RTLD_NOW | RTLD_GLOBAL)
  // 任一 dlopen 失败则返回 FAILED（严格策略）
  return SUCCESS;
}
```

### 4.4 ModelHelper 集成改造

#### 新增保存入口

**文件**：`base/common/helper/model_helper.cc`

```cpp
Status ModelHelper::SaveCustomOpSoBin(const GeRootModelPtr &ge_root_model) {
  if (!OpSoStoreUtils::IsSoBinType(ge_root_model->GetSoInOmFlag(), SoBinType::kCustomOp)) {
    return SUCCESS;
  }
  const auto &custom_op_so_set = ge_root_model->GetCustomOpSoSet();
  GE_ASSERT_SUCCESS(LoadAndStoreOppSo(custom_op_so_set, SoBinType::kCustomOp));
  GELOGI("[CustomOp] Save %zu so files to OpSoStore success.", custom_op_so_set.size());
  return SUCCESS;
}

Status ModelHelper::SaveSoStoreModelPartitionInfo(...) {
  ...
  GE_ASSERT_SUCCESS(SaveSpaceRegistrySoBin(ge_root_model, first_ge_model, output_file_name));
  GE_ASSERT_SUCCESS(SaveOpMasterDeviceSoBin(ge_root_model));
  GE_ASSERT_SUCCESS(SaveAutofuseSoBin(ge_root_model));
  GE_ASSERT_SUCCESS(SaveCustomOpSoBin(ge_root_model));  // 新增
  ...
}
```

#### 新增加载入口

**文件**：`base/common/helper/model_helper.cc`

```cpp
Status ModelHelper::LoadOpSoBin(const OmFileLoadHelper &om_load_helper) const {
  // 现有 SO_BINS 读取逻辑保持不变
  // 新增：按 SoBinType 拆分处理
  // - 非 kCustomOp：走现有路径
  // - kCustomOp：走 CustomOpSoLoader（恢复+dlopen）
  return SUCCESS;
}
```

### 4.5 调用链变更

#### 编译期

1. `GeRootModel::CheckAndSetNeedSoInOM()`
   - 新增 `CheckAndSetCustomOpSo()`
2. `ModelHelper::SaveSoStoreModelPartitionInfo()`
   - 新增 `SaveCustomOpSoBin()`
3. `ModelHelper::SaveCustomKernelsPartition()`
   - 保持现有逻辑

#### 加载期

1. `ModelHelper::LoadOpSoBin()`
   - 新增 `kCustomOp` 分支：恢复so并dlopen
2. `ModelHelper::LoadCustomKernels()`
   - 保持在 `LoadOpSoBin()` 后执行

---

## 5. 错误处理策略

### 5.1 保存阶段（严格策略）

| 场景 | 策略 |
|------|------|
| dladdr失败且环境变量路径未找到so | 编译失败 |
| so文件不可读/读取失败 | 编译失败 |
| SO_BINS分区写入失败 | 编译失败 |

### 5.2 加载阶段（灵活 + 严格）

| 场景 | 策略 |
|------|------|
| 恢复目录创建失败 | 回退到/tmp目录重试一次 |
| so文件写盘失败 | 回退目录后重试，仍失败则加载失败 |
| dlopen失败 | 立即加载失败 |
| CUSTOM_KERNELS 反序列化失败 | 立即加载失败 |

---

## 6. 日志与可观测性

### 6.1 关键保存日志

- `[CustomOp] Auto-detected so: %s for op: %s`
- `[CustomOp] Found so from env path: %s for op: %s`
- `[CustomOp] Collected %zu custom op so files, flag:0x%x`
- `[CustomOp] Save %zu so files to OpSoStore success.`

### 6.2 关键加载日志

- `[CustomOpSoLoader] Using user-specified cache dir: %s`
- `[CustomOpSoLoader] Using temp cache dir: %s`
- `[CustomOpSoLoader] Restored custom op so: %s`
- `[CustomOpSoLoader] Loaded custom op so: %s`

### 6.3 kCustomOp so 生命周期与清理策略

1. **不在 `dlopen` 成功后立即删除文件**。
   - 原因：避免多模型重载时路径缺失；保留排障可观测性（符号/文件校验）。

2. **模型卸载时清理（主策略）**。
   - 顺序：`dlclose(handle)` → 删除对应 so 文件 → 删除空目录。

3. **进程退出时兜底清理**。
   - 清理 `/tmp/ge_custom_ops/...` 下会话级临时目录，防止异常路径残留。

4. **用户指定目录默认不主动删除**（`GE_CUSTOM_OP_CACHE_DIR`）。
   - 该目录视为用户托管缓存，仅记录日志提示，由用户或外部策略管理。

---

## 7. 文件改动清单

### 7.1 需要修改

1. `inc/graph_metadef/graph/op_so_bin.h`
   - 新增 `SoBinType::kCustomOp`

2. `base/common/model/ge_root_model.h`
   - 新增 `custom_op_so_set_`、接口声明

3. `base/common/model/ge_root_model.cc`
   - 新增 `CheckAndSetCustomOpSo`
   - 新增 `FindCustomOpSoFromEnvPath`
   - 更新 `CheckAndSetNeedSoInOM`

4. `inc/framework/common/helper/model_helper.h`
   - 新增 `SaveCustomOpSoBin`、`LoadCustomOpSoBins` 声明

5. `base/common/helper/model_helper.cc`
   - 实现 `SaveCustomOpSoBin`
   - 扩展 `SaveSoStoreModelPartitionInfo`
   - 扩展 `LoadOpSoBin`

6. `base/CMakeLists.txt`
   - 注册 `custom_op_so_loader.cc`

### 7.2 需要新增

1. `base/common/helper/custom_op_so_loader.h`
2. `base/common/helper/custom_op_so_loader.cc`

### 7.3 测试改动

1. `tests/ge/ut/ge/graph/load/model_helper_unittest.cc`
   - 新增 kCustomOp 分支保存/加载用例
2. `tests/ge/st/testcase/test_model_custom_kernels_helper.cc`
   - 新增端到端：so + custom_kernels 联合落盘/加载用例

---

## 8. 测试与验收标准

### 8.1 功能测试

1. PortableOp模型编译后，OM中包含：
   - `SO_BINS` 分区且含 `kCustomOp` 条目
   - `CUSTOM_KERNELS` 分区非空
2. 加载时可恢复so文件并成功dlopen
3. `Deserialize` 成功，模型可执行

### 8.2 异常测试

1. dladdr失败 + 环境变量未配置：编译失败
2. so文件权限不足：编译失败
3. 恢复目录不可写：回退/tmp成功
4. 恢复后dlopen失败：加载失败

### 8.3 兼容性测试

1. 老模型（无kCustomOp）加载不受影响
2. 非PortableOp自定义算子不触发kCustomOp逻辑
3. 仅有CUSTOM_KERNELS无SO_BINS的旧路径仍可按现有行为运行

---

## 9. 风险与边界

1. `dladdr` 依赖平台符号信息，极端场景可能失败（已由环境变量回退兜底）。
2. so恢复目录需要权限与磁盘空间，已设计回退目录策略。
3. 该方案不改变 `CUSTOM_KERNELS` payload 格式，保持现有兼容性。

---

## 10. 结论

该方案在保持现有 `CUSTOM_KERNELS` 能力不变的前提下，补齐了 PortableOp 自定义算子so文件落盘与加载闭环：

- 编译期：自动收集并写入 `SO_BINS(kCustomOp)`
- 加载期：恢复so并dlopen，再反序列化kernel bin

最终实现“自定义算子so + kernel bin”双分区自包含，满足离线模型跨环境加载需求。
