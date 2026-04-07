# PGO 静态 Shape 编译加速流程分析

> 本文档分析 AutoFuse 在 Inductor 场景下，静态 Shape 的在线编译加速能力，重点围绕 `GenConstTilingData` 线索函数，反向追溯 PGO (Profile-Guided Optimization) 流程下静态 Shape 的 codegen、tiling、编译完整流程，并对比正常（动态 Shape）流程的差异。

---

## 1. 总体流程对比概览

```
┌──────────────────────────────────────────────────────────────────────────────────┐
│                          正常流程（动态 Shape）                                   │
│                                                                                  │
│  Codegen → 生成动态 TilingData 结构体 + 动态 GetTilingData() 函数 + Kernel        │
│  编译 → 一次编译 → 产出 .so                                                     │
│  运行时 → 每次 launch 前调 GetTilingData() 计算 tiling 参数 → 传入 kernel 执行     │
└──────────────────────────────────────────────────────────────────────────────────┘

┌──────────────────────────────────────────────────────────────────────────────────┐
│                     PGO 静态 Shape 流程                                          │
│                                                                                  │
│  Codegen → 生成动态 TilingData + GetTilingData() + GenConstTilingData() + Kernel │
│  第一次编译 → 产出包含 tiling 函数的 .so                                          │
│  PGO 调优（可选）→ 搜索最优 tiling 配置 → 写入 config.txt                         │
│  调用 GenConstTilingData() → 生成 const TilingData 头文件                        │
│  修改 kernel 源码 → 将 GET_TILING_DATA 替换为 const 结构体                        │
│  第二次编译 → tiling 数据内联为编译期常量 → 产出优化后 .so                         │
│  运行时 → 无需计算 tiling，kernel 直接使用内联常量                                 │
└──────────────────────────────────────────────────────────────────────────────────┘
```

---

## 2. 静态 Shape 判定机制

### 2.1 判定条件

**C++ 层判定** (`common/common_utils.cpp:183`):

```cpp
bool IsStaticSchedResult(const ascir::FusedScheduledResult& fused_schedule_result) {
  for (auto &var : fused_schedule_result.origin_vars) {
    if (!var.IsConstExpr()) {
      return false;  // 只要有一个符号变量不是常量表达式，就是动态 shape
    }
  }
  return true;  // 所有符号变量都是常量 → 静态 shape
}
```

核心逻辑：遍历 `FusedScheduledResult` 中的所有 `origin_vars`（源自 HintGraph 中 `CreateSize()` 创建的符号变量），若全部为常量表达式（`IsConstExpr() == true`），则判定为静态 Shape。

### 2.2 导出函数

Codegen 会生成一个导出的检查函数，编译进 .so 中 (`codegen/codegen_tiling.cpp:2837`):

```cpp
extern "C" bool AutofuseIsStaticShape() {
  return true;  // 或 false，取决于 IsStaticSchedResult 结果
}
```

Python 编译脚本通过 `ctypes` 加载 .so 并调用该函数来运行时判定。

---

## 3. Codegen 阶段差异

### 3.1 正常流程 Codegen 产出

| 产物 | 内容 |
|------|------|
| `autofuse_tiling_data.h` | `struct AutofuseTilingData { ... };` 包含动态字段 |
| `*_tiling_func.cpp` | `GetTilingData()` 函数：运行时根据输入 shape 计算 tiling |
| `*_op_kernel.cpp` | Kernel 函数：通过 `GET_TILING_DATA(t, tiling)` 从 GM 读取 tiling |

### 3.2 静态 Shape 流程额外 Codegen 产出

当 `IsStaticSchedResult` 为 true 时，Codegen 会额外生成以下内容：

#### (a) `GenConstTilingData()` 函数

在 `codegen_tiling_data.cpp:485` 的 `TilingData::GenerateConst()` 中生成，嵌入到 tiling_func.cpp 中：

```cpp
// 全局变量：存储 tiling 计算结果
std::string tiling_data_const_gen_result;
AutofuseTilingData TilingDataValue;

// 生成的 GenConstTilingData 函数
extern "C" const char* GenConstTilingData(char* config_file, int aiv_num, int ub_size) {
    uint32_t workspace_size;
    uint32_t block_dim;
    ResLimit limit;
    limit.aiv_num = aiv_num;
    limit.ub_size = ub_size - 256;
    
    // ① 调用 AutofuseTilingWithConfig 计算 tiling（利用 PGO 配置或默认策略）
    (void)AutofuseTilingWithConfig(config_file, &TilingDataValue, 
                                    &workspace_size, &block_dim, &limit);
    
    // ② 基于计算结果，生成常量版本的 TilingData 头文件字符串
    //    模板中的动态字段被替换为实际计算值
    tiling_data_const_gen_result = R"(
        // 原 TilingData 结构体定义，但字段值被替换为 const 常量
        ...
    )";
    
    // ③ 替换模板中的占位符为实际数值
    replaceSubstring(tiling_data_const_gen_result, "placeholder", actual_value);
    
    return tiling_data_const_gen_result.c_str();
}
```

**关键设计**：`GenerateConst` 方法在 `const_mode_ = true` 下重新生成整个 TilingData 结构体定义，但将所有动态字段替换为 `const` 声明并内联常量值。

#### (b) `AutofuseIsStaticShape()` 函数

返回 `true`，供 Python 编译脚本判断是否执行静态 shape 编译优化。

#### (c) `GetTilingKeyForStatic()` (GE 路径)

静态 shape 下可在编译期确定 tiling_key，避免运行时查找：

```cpp
extern "C" int64_t GetTilingKeyForStatic() {
    // 返回编译期确定的 tiling_key
}
```

---

## 4. `GenConstTilingData` 调用链反向分析

### 4.1 从 Python 编译脚本到 GenConstTilingData

```
static_shape_compile()  (Python)
  │
  ├─ [Inductor 路径] ascendc_compile.py:245
  │   │
  │   ├─ lib = ctypes.CDLL(so_path)                    加载第一次编译的 .so
  │   ├─ is_static = lib.AutofuseIsStaticShape()        判定是否静态 shape
  │   │
  │   └─ if is_static:
  │       ├─ ascendc_clean(temp_dir)                    清理构建缓存
  │       ├─ static_shape_kernel_proc(args, temp_dir)   修改 kernel 源码
  │       │   └─ 将 kernel 参数 `AutofuseTilingData t` → `AutofuseTilingData param`
  │       │      插入 `const AutofuseTilingData t;`    使 tiling 变为栈上 const 对象
  │       │
  │       ├─ result = lib.GenConstTilingData(config_file)  ← 核心：调用 .so 中的函数
  │       │   │
  │       │   └─ 内部流程:
  │       │       ├─ 从 config_file 读取 PGO 调优结果（如有）
  │       │       ├─ 调用 AutofuseTilingWithConfig() 计算 tiling
  │       │       ├─ 生成常量版 TilingData 头文件字符串
  │       │       └─ 返回字符串
  │       │
  │       ├─ 备份原 autofuse_tiling_data.h
  │       ├─ 用 const_tiling_data 覆写 autofuse_tiling_data.h
  │       └─ 重新编译（cmake + make） → 产出优化后 .so
  │
  └─ [GE 路径] asc_codegen_compile.py:286
      │
      ├─ ascbc_host_compile(...)                         先编译 host .so
      ├─ lib = ctypes.CDLL(host_so)
      ├─ lib.GenConstTilingData(pgo_config_path, aiv_num, ub_size)
      │   └─ GE 路径多传两个参数：aiv_num 和 ub_size（从平台信息获取）
      │
      ├─ 可选：lib.GetTilingKeyForStatic()              获取编译期 tiling_key
      ├─ 可选：lib.GetTilingKeyKernelTypeForStatic()    获取 kernel type
      └─ static_shape_kernel_proc(...)                   修改 kernel 源码
```

### 4.2 GenConstTilingData 内部核心调用链

```
GenConstTilingData()  [生成代码，运行在第一次编译的 .so 中]
  │
  ├─ AutofuseTilingWithConfig(config_file, &TilingDataValue, ...)
  │   │
  │   ├─ [PGO 启用] PGOGetTilingKey(config_file, *tiling)
  │   │   │  从 config_file 读取 PGO 调优后的最优 tiling 配置
  │   │   │  格式: 第一行=flag(0/1), 第二行=tiling_data 以 int32 序列化
  │   │   └─ 若成功读取 → 直接 memcpy 到 tiling_data, 跳过 GetTiling
  │   │
  │   ├─ [PGO 未启用或无配置] optiling::GetTiling(*tiling)
  │   │   └─ 使用默认调度策略计算 tiling
  │   │
  │   └─ 返回计算好的 TilingDataValue
  │
  ├─ Generate(fused_schedule_result)   [const_mode_ = true]
  │   │  重新生成 TilingData 结构体定义
  │   │  在 const 模式下，每个字段生成为:
  │   │    const uint32_t field_name = <value>;
  │   │  而非:
  │   │    TILING_DATA_FIELD_DEF_T(uint32_t, field_name);
  │   │
  │   └─ 生成原始字符串模板(R"(...)")，其中动态值用占位符
  │
  ├─ replaceSubstring(...)             将占位符替换为实际计算值
  │
  └─ return const 版 TilingData 头文件字符串
```

---

## 5. PGO 调优完整流程（GE 路径）

### 5.1 PGO 整体流程

PGO 在静态 shape 场景中进一步优化 tiling 策略，通过实际 profiling 找到最优的 tiling 配置。

```
┌─────────────────────────────────────────────────────────────────────────────┐
│  PGO 调优流程 (asc_codegen_compile.py: asc_pgo_exec)                       │
│                                                                             │
│  前置条件:                                                                  │
│    ● AUTOFUSE_FLAGS 包含 autofuse_enable_pgo=true                           │
│    ● 静态 shape (IsStaticSchedResult == true)                               │
│    ● 非 parallel_compile, 非 list_tensor_desc                              │
│                                                                             │
│  ① CompileKernelForPGO                                                      │
│     pgo_kernel_compile() → 编译动态版 kernel .o + .json                     │
│     拷贝产物到 pgo/ 目录                                                    │
│                                                                             │
│  ② GenerateForPGO                                                           │
│     code_gen.pgo_code_generator() → 生成 {graph}_pgo.cpp                    │
│     PGO 程序代码：包含调用 PgoTilingSearch 的主函数                           │
│                                                                             │
│  ③ CompilePGO                                                                │
│     g++ 编译 pgo 程序 (链接 ascendcl, runtime, mspti)                        │
│                                                                             │
│  ④ RunForPGO (首次调优)                                                     │
│     pgo_program_exec(exec_type=0) → 执行 PGO 程序                           │
│     ├─ PgoTilingSearch() 搜索多组 tiling 配置                                │
│     ├─ 对每组 tiling 配置在 NPU 上 profiling                                 │
│     ├─ SavePGOSearchTilingData → 保存到 {graph}_search.txt                  │
│     └─ SavePGOConfigTilingData → 保存最优到 {graph}_config.txt              │
│                                                                             │
│  ⑤ SecondOptimizeForPGO (二次调优)                                           │
│     pgo_second_optimization()                                                │
│     ├─ 从 search.txt 取 Top-N 结果                                          │
│     ├─ 对每个 Top-N 结果:                                                   │
│     │   ├─ 写入 config.txt                                                  │
│     │   ├─ static_shape_compile() → 编译常量内联版 kernel                    │
│     │   ├─ ascbc_kernel_compile() → 编译 .o                                 │
│     │   └─ pgo_program_exec(exec_type=1) → profiling                        │
│     ├─ 对原始解也做一次 profiling                                            │
│     └─ pgo_generate_config() → 从所有结果中选最优写入 config.txt             │
│                                                                             │
│  ⑥ static_shape_compile()                                                   │
│     使用最终 config.txt 中的最优 tiling 执行常量内联编译                       │
└─────────────────────────────────────────────────────────────────────────────┘
```

### 5.2 PGO 搜索策略

PGO 支持两种搜索算法 (`codegen_tiling.cpp:1962-1989`)：

```
PgoTilingSearch()
  │
  ├─ AUTOFUSE_DFX_FLAGS 包含 "autofuse_pgo_algo=pruning"
  │   └─ PgoTilingSearchPGO()    剪枝搜索算法
  │
  └─ 默认
      └─ PgoTilingSearchByCoreNum()   按核数搜索算法
          ├─ 获取 max_block_dim
          ├─ 遍历 PgoConfig 中的阈值列表
          │   └─ PGOByCoreNumSearchTilingKey() 生成候选 tiling 配置
          ├─ 对所有候选做 profiling
          ├─ SavePGOSearchTilingData() → 保存到 search.txt
          └─ SavePGOConfigTilingData() → 选最优保存到 config.txt
```

### 5.3 PGO 配置文件格式

**`{graph_name}_config.txt`**:
```
1                          # flag: 0=每次读文件, 1=首次读后缓存
12 34 56 78 ...            # tiling_data 以 int32 十进制空格分隔, 可选 #time 后缀
```

**`{graph_name}_search.txt`**:
```
12 34 56 78 ... #0.00123   # 候选1: tiling数据 #耗时
12 34 56 79 ... #0.00145   # 候选2
...
12 34 56 80 ... #0.00200   # 最后一行: 原始解
```

---

## 6. Inductor 路径 vs GE 路径 静态 Shape 编译差异

| 维度 | Inductor 路径 | GE 路径 |
|------|--------------|---------|
| **入口** | `ascendc_compile.py:static_shape_compile` | `asc_codegen_compile.py:static_shape_compile` |
| **GenConstTilingData 参数** | 仅 `config_file` | `config_file, aiv_num, ub_size` |
| **PGO 支持** | 通过 `--config_file` 参数传入 | 完整 PGO 流程 (搜索+profiling+二次调优) |
| **tiling_key 优化** | 不支持 | 支持 `GetTilingKeyForStatic()` 编译期确定 |
| **kernel_type 优化** | 不支持 | 支持 `GetTilingKeyKernelTypeForStatic()` |
| **Kernel 修改方式** | 参数 `AutofuseTilingData t` → 插入 `const AutofuseTilingData t;` | `GET_TILING_DATA(t, gm)` → `const AutofuseTilingData t;` |
| **编译工具** | CMake 直接编译 | ascbc_kernel_compile (TBE compile_op) |
| **编译次数** | 2 次 (初次+常量内联) | 2 次 Host + 1 次 Device (PGO 时更多) |
| **Cube 融合** | 不支持 | 支持 (CV Fusion 模板选择) |

---

## 7. 静态 Shape 编译加速的核心优化点

### 7.1 编译期常量内联

**Before (动态 shape)**:
```cpp
extern "C" __global__ __aicore__ void kernel(GM_ADDR input0, ..., AutofuseTilingData t) {
    GET_TILING_DATA(t, tiling);  // 运行时从 GM 读取 tiling
    uint32_t block_dim = t.block_dim;  // 运行时变量
    for (uint32_t i = 0; i < t.axis0_size; i++) { ... }  // 循环边界是变量
}
```

**After (静态 shape)**:
```cpp
// autofuse_tiling_data.h — 所有字段变为 const 常量
const uint32_t block_dim = 8;
const uint32_t axis0_size = 1024;
...

extern "C" __global__ __aicore__ void kernel(GM_ADDR input0, ..., AutofuseTilingData param) {
    const AutofuseTilingData t;  // 栈上 const 对象，值在编译期确定
    // block_dim = 8（编译器可常量折叠）
    // axis0_size = 1024（编译器可展开循环/优化）
}
```

### 7.2 优化收益

| 优化点 | 说明 |
|--------|------|
| **消除 GM 读取** | 无需从 Global Memory 读取 tiling_data，减少访存延迟 |
| **编译器优化** | 常量传播、常量折叠、循环展开、死代码消除 |
| **消除运行时 tiling 计算** | Host 端不再需要调 GetTilingData()，减少 launch 延迟 |
| **tiling_key 编译期确定** | (GE 路径) 编译期确定 tiling_key，消除运行时分支选择 |

### 7.3 PGO 的额外收益

| PGO 步骤 | 收益 |
|----------|------|
| **多配置搜索** | 尝试不同 block_dim/tile_size 组合 |
| **NPU Profiling** | 实际测量各配置的执行耗时 |
| **二次调优** | 编译常量内联版后再次 profiling（内联本身可能改变最优解） |
| **最优配置固化** | 将 profiling 最优结果写入 config.txt，后续编译直接使用 |

---

## 8. 数据流全景图

```
                   Codegen 阶段
                   ═══════════
                       │
        ┌──────────────┴──────────────┐
        │                             │
        ▼                             ▼
  GenerateKernel()            GenerateTiling()
  → op_kernel.cpp             → tiling_func.cpp
  (含 GET_TILING_DATA)            │
                                  ├─ GetTilingData() / AutofuseTiling()
                                  ├─ AutofuseTilingWithConfig()     ← PGO 入口
                                  ├─ GenConstTilingData()           ← 静态 shape 核心
                                  ├─ AutofuseIsStaticShape()        ← 静态判定
                                  ├─ [PGO] PGOGetTilingKey()        ← 读取 PGO 配置
                                  ├─ [PGO] PgoTilingSearch()        ← PGO 搜索
                                  └─ [静态] GetTilingKeyForStatic() ← 编译期 tiling_key
                       │
        GenerateTilingData()
        → autofuse_tiling_data.h (动态版)
                       │
                   编译阶段
                   ═══════
                       │
        ┌──────────────┴──────────────┐
        │                             │
    第一次编译                     [PGO 调优 - 可选]
    cmake + make                      │
        │                     PgoTilingSearch()
        ▼                     在 NPU 上 profiling
    lib*.so (动态版)          选择最优 tiling
        │                     写入 config.txt
        │                             │
        └──────────┬──────────────────┘
                   │
            static_shape_compile()
                   │
        ┌──────────┴──────────┐
        │                     │
    GenConstTilingData()   static_shape_kernel_proc()
    → const 版              → 修改 kernel 源码
      tiling_data.h           GET_TILING_DATA → const
        │                     │
        └──────────┬──────────┘
                   │
            第二次编译 (cmake + make)
                   │
                   ▼
            lib*.so (优化版)
            ● tiling 数据内联为常量
            ● 编译器可做常量折叠/循环展开
            ● 运行时零 tiling 计算开销
```

---

## 9. 关键文件索引

| 文件 | 用途 |
|------|------|
| `codegen/codegen_tiling_data.cpp` | `TilingData::GenerateConst()` — 生成 GenConstTilingData 函数 |
| `codegen/codegen_tiling.cpp` | `TilingLib::GenerateForInductor()` / `Generate()` — 触发 GenerateConst |
| `codegen/codegen_tiling.cpp` | `GenPgoTilingFunc()` / `GenPGOGetTilingKey()` — PGO tiling 相关函数生成 |
| `codegen/codegen_tiling.cpp` | `GenCheckStaticShapeFunc()` — 生成 AutofuseIsStaticShape |
| `common/common_utils.cpp` | `IsStaticSchedResult()` — 静态 shape 判定逻辑 |
| `compiler/python/ascendc_compile.py` | `static_shape_compile()` — Inductor 路径静态编译 |
| `compiler/python/asc_codegen_compile.py` | `static_shape_compile()` / `asc_pgo_exec()` — GE 路径静态编译+PGO |
| `compiler/python/compile_adapter.py` | `get_pgo_env_flag()` / `pgo_generate_config()` — PGO 配置管理 |
| `compiler/python/compile_adapter.py` | `jit_compile()` — Inductor 编译入口 |

---

## 10. 环境变量

| 环境变量 | 说明 |
|---------|------|
| `AUTOFUSE_FLAGS=autofuse_enable_pgo=true` | 启用 PGO 调优 |
| `AUTOFUSE_DFX_FLAGS=autofuse_pgo_algo=pruning` | PGO 搜索算法切换为剪枝模式 |
| `AUTOFUSE_DFX_FLAGS=codegen_compile_debug=true` | 保留编译临时目录 |
| `AUTOFUSE_DFX_FLAGS=replace_kernel=<path>` | 替换 kernel 源码路径 |
