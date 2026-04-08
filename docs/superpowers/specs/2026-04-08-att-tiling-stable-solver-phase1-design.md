# ATT Tiling stable/非stable 拆分设计（第一阶段：solver stable 化）

## 1. 背景与目标

基于 `round_055_stable_header_minimal_includes_snapshot` 的验证结果，当前 TilingFunc 代码已经可以清晰分为：

- **stable 部分**：与具体融合算子字段、shape 个数、group/result 实例无关，可被多个融合算子共享
- **非stable 部分**：与当前融合算子实例强绑定，必须继续按算子生成

本设计只针对：

**ATT 生成出来的 TilingFunc 源码的 stable/非stable 拆分**

不包含 ATT 框架自身源码的“stable 化”改造，例如：
- `generator/generator_config.h`
- `util/thread_local_context.*`
- `base/base_types.h`

这些文件最多只是 stable code generator 的实现依赖，**不是本次 stable 输出物的一部分**。

第一阶段目标限定为：

> 只将 solver 相关 stable 内容抽出，生成公共静态库 `.a`，其余非stable 代码保持现有输出协议不变。

---

## 2. 当前样板结论（来自 round_055）

`round_055_stable_header_minimal_includes_snapshot` 已验证：

### 2.1 stable 样板
可稳定下沉的 solver 相关文件为：

```cpp
stable/
  tiling_solver_types.h
  tiling_solver_class.h
  tiling_solver_func.cpp
```

### 2.2 非stable 样板
必须继续按融合算子生成的内容：

```cpp
当前算子输出文件（保持现有协议）
  tiling_data.h
  tiling_func_common.h
  schedule_group_tail_tiling_func.cpp
  schedule_result*_g*.cpp
  register/*
  tiling/*
```

### 2.3 第一阶段边界
第一阶段只做：
- solver stable 化

第一阶段不做：
- cache stable 化
- math/common/runtime stable 产物编译复用
- shape-count 相关常量下沉
- operator-specific `TilingData/TilingDataCopy` 下沉

---

## 3. 设计原则

### 3.1 不破坏现有文件生成协议
ATT 当前生成的非stable 文件组织方式保持不变：
- 不新增 `oo/` 目录语义
- 不改现有桩文件（如 `register/tiling`）的输出路径
- 不改现有 result/tail/common/data 文件名协议

本次改动只改变：
- stable solver 的公共产物生成与复用方式
- 当前非stable 文件的内容引用方式
- compile 输入注入 include/lib 的方式

### 3.2 场景兼容优先
必须兼容：
- 普通 ATT JIT 路径
- inductor 场景
- tf 场景

兼容策略为：

> ATT 内部先完成 stable 产物准备，再向各 compile 场景暴露兼容旧协议的非stable文件 + 增量 stable include/lib。

inductor/tf 不直接理解 stable/非stable 语义。

### 3.3 多进程并发而非多线程并发
当前多个算子编译是多进程并发，而不是多线程并发。
因此不能使用：
- 进程内 mutex
- condition_variable
- 静态状态变量

必须使用：
- 文件锁
- ready/failed 状态文件
- 版本目录隔离

---

## 4. 第一阶段总体方案

### 4.1 stable 产物形态
第一阶段 stable 产物为：

- 头文件：solver stable headers
- 源文件：solver stable source
- 编译结果：静态库 `.a`

最终产物：

```cpp
libatt_tiling_solver_stable.a
```

### 4.2 stable 目录
当前已有一个公共输出根语义：
- `cache_dir`

用户确认：
- `pgo_dir` 仅用于 PGO 相关 so/txt 文件
- 新增同级目录 `common_src/` 存放公共 stable 产物

第一阶段 stable solver 目录定为：

```cpp
cache_dir/common_src/<stable_version>/solver/
```

完整布局：

```cpp
cache_dir/
  pgo_dir/
  common_src/
    <stable_version>/
      solver/
        include/
          tiling_solver_types.h
          tiling_solver_class.h
        src/
          tiling_solver_func.cpp
        lib/
          libatt_tiling_solver_stable.a
        state/
          build.lock
          stable.ready
          stable.failed
          stable.meta.json
```

### 4.3 stable version 策略
采用**保守型** version 计算策略，纳入：
- stable generator 相关源码 hash
- 编译选项摘要
- 平台 / ABI 信息

即：
只要 stable 模板或编译环境变化，就重建 stable solver 产物。

### 4.4 多进程等待策略
- 首个进程负责生成并编译 stable solver
- 其他进程阻塞等待
- 等待直到：
  - `stable.ready` 出现，成功继续
  - `stable.failed` 出现，直接失败返回

失败策略：
- 直接失败并上报 `stable.failed`
- 不在等待者中自动接管重试

---

## 5. 输出物划分

### 5.1 stable 输出（第一阶段）
第一阶段只输出 solver stable 文件：

```cpp
include/
  tiling_solver_types.h
  tiling_solver_class.h

src/
  tiling_solver_func.cpp

lib/
  libatt_tiling_solver_stable.a
```

这些文件的内容来源于 ATT 当前 solver 代码模板：

```cpp
generator/solver_pass/axes_reorder_solver_code/
  axes_reorder_solver_class_def.cpp
  axes_reorder_solver_data_struct.cpp
  axes_reorder_solver_core_impl.cpp
  axes_reorder_solver_multicore.cpp
  axes_reorder_solver_local_buf.cpp
  axes_reorder_solver_autotuning.cpp
  axes_reorder_solver_equal_priority.cpp
  axes_reorder_solver_utility.cpp
  axes_reorder_solver_main.cpp
```

### 5.2 非stable 输出
继续保留现有 ATT 生成协议：

```cpp
当前算子输出文件
  tiling_data.h
  tiling_func_common.h
  schedule_group_tail_tiling_func.cpp
  schedule_result*_g*.cpp
  register/*
  tiling/*
```

这些文件中：
- 不再重复生成完整 solver 主算法实现
- 改为 include stable solver 头并在最终编译时 link stable solver `.a`

---

## 6. 需要新增的文件

### 6.1 `att/generator/stable/stable_codegen_context.h`
职责：
- 定义 stable 构建上下文与产物信息

建议结构：

```cpp
struct StableCodegenContext {
  std::string cache_dir;
  std::string common_src_dir;
  std::string stable_version;
  std::string compiler_id;
  std::string abi_tag;
  std::string compile_flags_digest;
};

struct StableArtifactInfo {
  bool ready = false;
  std::string version;
  std::string root_dir;
  std::string include_dir;
  std::string lib_path;
};
```

### 6.2 `att/generator/stable/stable_manifest.h/.cpp`
职责：
- 负责写/读 `stable.meta.json`

### 6.3 `att/generator/stable/stable_solver_codegen.h/.cpp`
职责：
- 负责生成 solver stable 文件内容
- 输出：
  - `tiling_solver_types.h`
  - `tiling_solver_class.h`
  - `tiling_solver_func.cpp`

### 6.4 `att/generator/stable/stable_artifact_manager.h/.cpp`
职责：
- 管理 stable solver 目录
- 文件锁
- ready/failed 状态文件
- 触发 stable solver 文件生成
- 触发现有编译工具链生成 `.a`

---

## 7. 需要修改的文件

### 7.1 `att/CMakeLists.txt`
新增编译：

```cpp
generator/stable/stable_manifest.cpp
generator/stable/stable_solver_codegen.cpp
generator/stable/stable_artifact_manager.cpp
```

说明：
这里编译的是 stable 生成器能力，不是直接在 GE 主构建时产出 solver stable `.a`。

### 7.2 `att/gen_tiling_impl.h/.cpp`
新增职责：
- 构造 `StableCodegenContext`
- 在生成当前算子非stable文件前调用：

```cpp
EnsureSolverStableReady(...)
```

### 7.3 `att/generator/tiling_code_generator.h/.cpp`
修改职责：
- 只负责当前算子非stable文件生成
- 非stable文件通过 include stable solver 头来引用 solver 能力
- 不再重复生成完整 solver 主算法实现

### 7.4 codegen / compile 输入拼装路径
需要在 compile 输入阶段新增：
- stable include dir
- stable static lib
- stable version 到 cache key

但不向 inductor/tf 直接暴露 stable/非stable 概念。

---

## 8. compile 输入设计

### 8.1 ATT 内部统一 compile inputs
ATT 内部统一生成 compile inputs，再分别传给 inductor/tf。

建议结构：

```cpp
struct TilingCompileInputs {
  std::vector<std::string> source_files;
  std::vector<std::string> include_dirs;
  std::vector<std::string> static_libs;
  std::vector<std::string> extra_flags;
  std::string entry_source;
  std::string cache_key_suffix;
};
```

### 8.2 第一阶段注入内容
在原有 compile inputs 基础上新增：

#### include_dirs 增加
```cpp
cache_dir/common_src/<stable_version>/solver/include
```

#### static_libs 增加
```cpp
cache_dir/common_src/<stable_version>/solver/lib/libatt_tiling_solver_stable.a
```

#### cache_key_suffix 增加
```cpp
stable_version
```

### 8.3 场景兼容原则
- inductor/tf 仍然只看到原有非stable文件协议
- stable 只作为额外 include/lib 注入
- 场景方不负责等待锁、不负责判断 stable 是否 ready

---

## 9. 跨进程构建机制

### 9.1 锁文件
```cpp
state/build.lock
```

### 9.2 成功标记
```cpp
state/stable.ready
```
写入时机：
- stable solver 文件已生成
- `libatt_tiling_solver_stable.a` 已成功生成
- `stable.meta.json` 已写完

### 9.3 失败标记
```cpp
state/stable.failed
```
写入失败摘要与时间。

### 9.4 等待逻辑
等待者阻塞等待，释放锁后重新检查：
- 若 `stable.ready` 存在 -> 成功继续
- 若 `stable.failed` 存在 -> 直接失败返回

---

## 10. 第一阶段实施步骤

### Step 1
新增 stable 相关 4 组文件：
- context
- manifest
- solver_codegen
- artifact_manager

### Step 2
实现 stable version、目录布局和 manifest

### Step 3
实现 stable solver 文件生成（先不接编译）

### Step 4
实现 stable solver `.a` 编译与 ready/failed 状态管理

### Step 5
在 `gen_tiling_impl.cpp` 接入 `EnsureSolverStableReady`

### Step 6
让 ATT 当前非stable生成结果改为引用 stable solver 头，不再重复生成 solver 实现

### Step 7
在 compile inputs 中注入 stable include/lib/version

### Step 8
验证：
- 单进程首次编译
- 单进程复用
- 多进程并发
- 普通 JIT / inductor / tf 场景兼容

---

## 11. 验证要求

### 11.1 功能验证
1. 首次编译会生成 stable solver 产物
2. 后续算子复用 stable solver `.a`
3. 非stable 文件协议不变

### 11.2 并发验证
1. 多进程并发时只有一个进程真正 build stable solver
2. 其他进程等待 ready/failed

### 11.3 场景验证
1. 普通 ATT JIT 可编
2. inductor 可编
3. tf 可编

### 11.4 性能验证
1. 执行性能不回退
2. 第二个算子开始，编译开销下降

---

## 12. 非目标
第一阶段明确不做：
- cache stable 化
- math/common/runtime stable 编译复用
- `TilingData/TilingDataCopy` stable 化
- shape-count 常量下沉
- 改 ATT 自身工程源码的 stable 分层

---

## 13. 后续阶段展望
第二阶段可扩展：
- `tiling_cache_types.h`
- `tiling_cache_common.h`
- `tiling_cache_context.h`

第三阶段可扩展：
- `tiling_math_common.h`
- `tiling_runtime_context.h`
- 其他公共 stable 头

但均建立在第一阶段 solver stable 化验证通过的基础上。
