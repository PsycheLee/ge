# AutoFuse Inductor 场景下的 Codegen、编译与执行流程

> 本文档梳理在 PyTorch Inductor 场景中，通过 AutoFuse Python API 调用 schedule → codegen → jit_compile 的完整数据流和执行流程。

---

## 1. 总体流程概览

```
┌─────────────────────────────────────────────────────────────────────┐
│                    Inductor / 外部调用方 (Python)                     │
│                                                                     │
│  1. 构造 HintGraph (ASCIR 计算描述)                                  │
│  2. fuser.schedule(hint_graph) → FusedScheduledResult               │
│  3. fuser.codegen(result)      → (tiling_data, tiling, kernel)      │
│  4. jit_compile(tiling_data, tiling, kernel, argv)                  │
│              ↓ 编译产出 .so                                          │
│  5. 运行时加载 .so 并执行 kernel                                     │
└─────────────────────────────────────────────────────────────────────┘
```

### 1.1 关键 Python API 接口

```python
from autofuse.pyautofuse import ascir, Autofuser, AutofuserOptions
from autofuse.compile_adapter import jit_compile

# ① 创建选项和 Autofuser 实例
options = AutofuserOptions()
fuser = Autofuser(options)

# ② 构建 HintGraph
hint_graph = ascir.HintGraph("my_kernel")
# ... 添加 SizeVar, Axis, 算子节点 ...

# ③ Schedule: HintGraph → FusedScheduledResult
schedule_result = fuser.schedule(hint_graph)

# ④ Codegen: FusedScheduledResult → 三段源代码
tiling_data, host_tiling, op_kernel = fuser.codegen(schedule_result)

# ⑤ JIT 编译: 源代码 → .so 文件
jit_compile(tiling_data, host_tiling, op_kernel,
            ["--graph_name", "my_kernel", "--output_file", dst, "--soc_version", "Ascend910B"])
```

也可以使用一体化接口 `autofuse_backend`:
```python
tiling_data, host_tiling, op_kernel = fuser.autofuse_backend(hint_graph)
```

---

## 2. 核心数据结构与上下文

### 2.1 数据流全景

```
                ┌──────────────┐
                │  HintGraph   │  用户用 ascir.ops.xxx 构建的计算语义图
                │  (AscGraph)  │  包含: SizeVar, Axis, 算子节点, tensor 属性
                └──────┬───────┘
                       │ fuser.schedule()
                       ▼
           ┌───────────────────────┐
           │  Optimizer::Optimize  │  C++ 层
           │                       │
           │  1. CompleteApiInfo   │  补全 dtype / stride 信息
           │  2. GraphPass         │  图优化 (ScalarBroadcast优化等)
           │  3. MergeContinuousAxis│  连续轴合并
           │  4. AutoScheduler     │  自动调度 (切分策略、Tiling 决策)
           │  5. BufQueAlloc       │  Buf/Que 内存分配
           └───────────┬───────────┘
                       │
                       ▼
           ┌───────────────────────┐
           │ FusedScheduledResult  │  调度结果
           │                       │
           │ ● fused_graph_name   │  融合图名称
           │ ● input_nodes        │  输入节点列表
           │ ● output_nodes       │  输出节点列表
           │ ● workspace_nodes    │  工作空间节点列表
           │ ● origin_vars        │  原始符号变量
           │ ● node_idx_to_       │  调度结果数组
           │   scheduled_results  │    └→ ScheduledResult[]
           │     └→ schedule_     │         └→ ScheduleGroup[]
           │        groups        │              └→ ImplGraph[]
           └───────────┬───────────┘
                       │ fuser.codegen()
                       ▼
           ┌───────────────────────┐
           │  Codegen 模块 (C++)   │
           │                       │
           │  GenerateForInductor  │
           │  ├─ GenerateKernel    │  → AscendC 设备端内核代码
           │  ├─ GenerateTilingData│  → TilingData 结构体定义
           │  └─ GenerateTiling    │  → Host 端 Tiling 计算函数
           └───────────┬───────────┘
                       │
                       ▼
           ┌───────────────────────────────────────┐
           │  CodegenResult                         │
           │                                        │
           │  tiling_data: "struct AutofuseTiling   │  ← TilingData 头文件
           │                Data { ... };"          │
           │  tiling:      "void GetTilingData(...) │  ← Host 端 tiling 函数
           │                { ... }"                │
           │  kernel:      "extern \"C\" __global__ │  ← AscendC 内核函数
           │                void kernel(...){...}"  │
           └───────────────────────────────────────┘
                       │ jit_compile()
                       ▼
           ┌───────────────────────┐
           │  编译阶段 (Python)     │
           │                       │
           │  1. 写入 4 个源文件    │
           │  2. 生成 CMakeLists   │
           │  3. cmake + make      │
           │  4. 静态 shape 优化   │
           │  5. 输出 .so 文件     │
           └───────────┬───────────┘
                       │
                       ▼
           ┌───────────────────────┐
           │  运行时执行            │
           │                       │
           │  dlopen .so           │
           │  获取 kernel 入口     │
           │  在 NPU 上执行        │
           └───────────────────────┘
```

### 2.2 核心类型定义

| 类型 | 定义位置 | 说明 |
|------|---------|------|
| `ascir::HintGraph` | `ascir/meta/ascir.h` → `ge::AscGraph` | 用户描述计算语义的图，不含调度决策 |
| `ascir::ImplGraph` | `ascir/meta/ascir.h` → `ge::AscGraph` | 包含完整调度信息的图，可直接用于代码生成 |
| `ascir::FusedScheduledResult` | `common/schedule_result.h` | 融合图的调度结果，包含多组 ScheduledResult |
| `ascir::ScheduledResult` | `common/schedule_result.h` | 单张图的调度结果，包含多个 ScheduleGroup |
| `ascir::ScheduleGroup` | `common/schedule_result.h` | 一组 ImplGraph + 打分函数 |
| `codegen::CodegenResult` | `codegen/codegen.h` | Codegen 输出：tiling_data + tiling + kernel |

---

## 3. Schedule 阶段详解

### 3.1 Python → C++ 调用链

```
Python: fuser.schedule(hint_graph)
  │
  ▼
pyautofuse.cpp: Autofuser::Schedule()           (行 202-248)
  │
  ├─ 输入类型判断:
  │   ├─ HintGraph → 直接调用 optimizer->Optimize(hint_graph, result)
  │   └─ FusedGraph → 先 autofuser->Fuse(graph), 再 optimizer->Optimize(graph, result)
  │
  ▼
optimize.cpp: Optimizer::Optimize(AscGraph&, FusedScheduledResult&)   (行 792-810)
  │
  ├─ 1. AppendOriginalSizeVar          收集原始符号变量
  ├─ 2. OptimizeForHintGraph            主优化流程
  ├─ 3. BufQueAllocator::AllocBufQue   Buf/Que 内存分配
  ├─ 4. TryEnableGroupParallel          尝试开启分组并行
  └─ 5. ExecSeqAdvancedOfLoad           Load 执行顺序优化
```

### 3.2 OptimizeForHintGraph 子流程

```
OptimizeForHintGraph()                           (行 724-769)
  │
  ├─ NormalizeAxisIds                  轴 ID 归一化
  ├─ SetGraphType(kImplGraph)          标记为实现图
  ├─ CompleteApiInfo                   补全算子信息 (dtype, stride 推导)
  │
  ├─ CopyFrom → optimize_graph        复制原图用于优化
  │
  ├─ DtypeConsistency                  dtype 一致性检查，插入必要 Cast
  ├─ GraphPass                         图级优化 Pass
  │   └─ 包含 ScalarBroadcastOptimizationPass 等
  ├─ CompleteApiInfo                   再次补全
  ├─ TopologicalSorting                拓扑排序
  ├─ RemoveAllZeroStrideLoopAxis       删除全零 stride 的轴
  ├─ MergeContinuousAxis               合并连续轴
  │
  ├─ ScheduleTaskGenerator::GenerateTasks  生成调度任务
  │   └─ 返回 ScheduleTask[]，每个包含 optimize_graph + grouped_graphs
  │
  └─ 对每个 ScheduleTask:
      └─ AutoScheduler()               自动调度
          └─ 返回 ScheduledResult[]，包含 ScheduleGroup[] → ImplGraph[]
```

### 3.3 Schedule 输出结构

```
FusedScheduledResult
├── fused_graph_name: "my_kernel"
├── input_nodes: [Data_0, Data_1, ...]
├── output_nodes: [Output_0, ...]
├── workspace_nodes: [Workspace_0, ...]
├── origin_vars: [var_N, var_M, ...]              // 原始符号变量
└── node_idx_to_scheduled_results:
    └── [0]:  ScheduledResult[]
              └── [0]:
                    schedule_groups:
                    └── [0]: ScheduleGroup
                             impl_graphs:
                             └── [0]: ImplGraph    // 包含完整调度信息的 ASCIR 图
                                      ├── 节点拓扑 (Data→Load→Compute→Store→Output)
                                      ├── 每个节点的 sched.axis (调度轴)
                                      ├── 每个 tensor 的 axis, repeats, strides
                                      ├── 每个 tensor 的 que/buf 分配信息
                                      └── 轴切分信息 (block_dim, tile_size 等)
                             graph_name_to_score_funcs:
                             └── {"graph_name": "score_func_name"}
```

---

## 4. Codegen 阶段详解

### 4.1 Python → C++ 调用链

```
Python: fuser.codegen(schedule_result)
  │
  ▼
pyautofuse.cpp: Autofuser::Codegen()             (行 250-271)
  │
  └─ codegen->GenerateForInductor(fused_schedule_result, result)
     返回 Py_BuildValue("sss", tiling_data, tiling, kernel)
```

### 4.2 GenerateForInductor 内部流程

```
codegen.cpp: Codegen::GenerateForInductor()      (行 133-145)
  │
  ├─ GenerateKernel(result, is_inductor=true)
  │   │
  │   ├─ Kernel::IncludeAndDefines()             生成 #include 和宏定义
  │   ├─ Kernel::GenKernelFuncByTilingKey()      按 tiling_key 生成内核函数
  │   │   │
  │   │   ├─ 遍历每个 ScheduleGroup 的每个 ImplGraph:
  │   │   │   ├─ Kernel::ParseGraph(impl_graph)  解析 ASCIR 图 → Kernel 内部表示
  │   │   │   │   ├─ 解析 tensor → TPipe.tensors
  │   │   │   │   ├─ 解析算子   → ApiCall 对象 (通过 ApiCallFactory)
  │   │   │   │   ├─ 解析 tiling → Tiler.axis_map
  │   │   │   │   └─ 构建循环树 → Loop 层级结构
  │   │   │   │
  │   │   │   └─ Kernel::Generate()              生成该 ImplGraph 的代码
  │   │   │       ├─ KernelFuncDeclare()         extern C void kernel_name(GM_ADDR..., TilingData)
  │   │   │       ├─ TilingData 解包             uint32_t block_dim = t.block_dim; ...
  │   │   │       ├─ GlobalTensorInit/Define     GlobalTensor<half> gm_in(input0, size);
  │   │   │       ├─ LocalTensorQueBufAlloc      TQue/TBuf 分配
  │   │   │       └─ Loop::Generate()            嵌套循环 + ApiCall 代码生成
  │   │   │           ├─ GenerateLoop()           for(i=0; i<axis_size; i++) { ... }
  │   │   │           └─ GenerateBody()
  │   │   │               └─ ApiCall::Generate()  具体算子代码
  │   │   │                   ├─ PreProcess()     同步等前处理
  │   │   │                   ├─ Generate()       如 Add(y, x1, x2, size)
  │   │   │                   └─ PostProcess()    标量值提取等后处理
  │   │   │
  │   │   └─ (多个 tiling_key 生成 switch-case 分支)
  │   │
  │   └─ GenKernelFuncCallForInductor()          生成统一入口函数调用
  │
  ├─ GenerateTilingData(result)
  │   └─ TilingData("Autofuse").Generate()       生成 struct AutofuseTilingData { ... };
  │
  └─ GenerateTilingForInductor(result)
      └─ tiling_lib_.GenerateForInductor()       通过动态库生成 tiling 计算函数
         └─ CombineTilings()                     多个 tiling 文件合并为单一字符串
```

### 4.3 Codegen 核心类协作关系

```
┌─────────────────────────────────────────────────────────────┐
│  Codegen (入口协调器)                                        │
│  codegen.h / codegen.cpp                                    │
│                                                             │
│  持有: TilingLib (动态加载 tiling 生成库)                      │
│  调度: GenerateKernel / GenerateTilingData / GenerateTiling  │
└────────┬───────────────────────────────────────────┬────────┘
         │                                           │
         ▼                                           ▼
┌────────────────────┐                    ┌────────────────────┐
│  Kernel            │                    │  TilingData        │
│  codegen_kernel.h  │                    │  codegen_tiling_   │
│                    │                    │  data.h            │
│  ● Tiler (切分)    │                    │                    │
│  ● TPipe (流水线)  │                    │  生成 struct       │
│  ● Loop  (循环)    │                    │  AutofuseTiling    │
│  ● ApiCall (算子)  │                    │  Data { ... };     │
└────────┬───────────┘                    └────────────────────┘
         │
    ┌────┴────────────────────────────┐
    │                                 │
    ▼                                 ▼
┌──────────────┐              ┌──────────────────────┐
│  Tiler       │              │  TPipe               │
│              │              │                      │
│  ● axis_map  │              │  ● tensors (Tensor)  │
│  ● block_dim │              │  ● ques (TQue)       │
│  ● Size()    │              │  ● bufs (TBuf)       │
│  ● Offset()  │              │  ● Alloc()           │
└──────────────┘              └──────────────────────┘
                                       │
                                       ▼
                              ┌──────────────────────┐
                              │  Tensor              │
                              │                      │
                              │  ● dtype, alloc_type │
                              │  ● axis, axis_size   │
                              │  ● is_ub_scalar      │
                              │  ● is_constant       │
                              │  ● SetGlobalBuffer() │
                              └──────────────────────┘

┌──────────────────────────────────────────────────┐
│  Loop (循环层级结构)                               │
│                                                   │
│  root_loop                                        │
│  ├── body[0]: ApiCall* (Load)                     │
│  ├── body[1]: Loop*   (inner_loop)                │
│  │            ├── body[0]: ApiCall* (Add)          │
│  │            └── body[1]: ApiCall* (Store)        │
│  └── ...                                          │
│                                                   │
│  ConstructFromNodes(): ASCIR 节点 → 循环树          │
│  Generate(): 循环树 → for 循环代码                  │
└──────────────────────────────────────────────────┘

┌──────────────────────────────────────────────────┐
│  ApiCall (算子代码生成 - 工厂模式)                  │
│                                                   │
│  ApiCallFactory::Create(class_name, api_name)     │
│  ├─ LoadApiCall       → DataCopy / DataCopyPad    │
│  ├─ StoreApiCall      → DataCopy (UB→GM)          │
│  ├─ UnaryApiCall      → Sqrt / Exp / Sin / ...    │
│  ├─ BinaryApiCall     → Add / Mul / Div / ...     │
│  ├─ BroadcastApiCall  → Broadcast / Duplicate     │
│  ├─ ReduceApiCall     → ReduceSum / ReduceMax     │
│  ├─ CompareApiCall    → Compare / CompareScalar   │
│  ├─ TransposeApiCall  → Transpose                 │
│  ├─ ConcatApiCall     → Concat                    │
│  ├─ GatherApiCall     → Gather                    │
│  └─ ... (共 65+ 个具体实现文件)                     │
└──────────────────────────────────────────────────┘
```

### 4.4 生成的代码结构示例

Codegen 产出三个字符串，分别对应三个概念上的文件：

#### (a) tiling_data — TilingData 结构体头文件

```cpp
// autofuse_tiling_data.h
struct AutofuseTilingData {
    uint32_t block_dim;
    uint32_t corenum;
    uint32_t axis0_size;
    uint32_t axis1_size;
    uint32_t input0_size;
    uint32_t output0_size;
    uint32_t ub_size;
    // ... 更多 tiling 参数
};
```

#### (b) host_tiling — Host 端 Tiling 计算函数

```cpp
// {graph_name}_tiling_func.cpp
#include "autofuse_tiling_data.h"

extern "C" bool GetTilingData(const AutofuseInputData &input_data,
                              AutofuseTilingData &tiling_data) {
    tiling_data.block_dim = 8;
    tiling_data.corenum = 8;
    tiling_data.axis0_size = compute_tile_size(input_data.shape[0]);
    // ... 根据输入 shape 计算 tiling 参数
    return true;
}

extern "C" uint32_t GetTilingDataSize() {
    return sizeof(AutofuseTilingData);
}

extern "C" bool AutofuseIsStaticShape() {
    return false;  // 或 true
}
```

#### (c) op_kernel — AscendC 设备端内核

```cpp
// {graph_name}_op_kernel.cpp
#include "kernel_operator.h"

extern "C" __global__ __aicore__ void autofuse_my_kernel(
    GM_ADDR input0, GM_ADDR input1, GM_ADDR output0,
    GM_ADDR workspace, GM_ADDR tiling) {

    GET_TILING_DATA(t, tiling);
    
    // 1. 全局 Tensor 初始化
    AscendC::GlobalTensor<half> gm_input0;
    gm_input0.SetGlobalBuffer((__gm__ half*)input0, t.input0_size);
    AscendC::GlobalTensor<half> gm_output0;
    gm_output0.SetGlobalBuffer((__gm__ half*)output0, t.output0_size);
    
    // 2. TPipe & 本地缓存分配
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> que_input0;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> que_output0;
    pipe.InitBuffer(que_input0, 1, t.ub_size * sizeof(half));
    pipe.InitBuffer(que_output0, 1, t.ub_size * sizeof(half));
    
    // 3. 主计算循环
    for (uint32_t block_idx = AscendC::GetBlockIdx();
         block_idx < t.block_dim; block_idx++) {
        uint32_t offset = block_idx * t.axis0_size;
        
        // Load: GM → UB
        AscendC::LocalTensor<half> ub_in0 = que_input0.AllocTensor<half>();
        AscendC::DataCopy(ub_in0, gm_input0[offset], t.axis0_size);
        que_input0.EnQue(ub_in0);
        
        // Compute
        AscendC::LocalTensor<half> ub_in0_r = que_input0.DeQue<half>();
        AscendC::LocalTensor<half> ub_out0 = que_output0.AllocTensor<half>();
        AscendC::Add(ub_out0, ub_in0_r, ub_in1_r, t.axis0_size);
        que_output0.EnQue(ub_out0);
        
        // Store: UB → GM
        AscendC::LocalTensor<half> ub_out0_r = que_output0.DeQue<half>();
        AscendC::DataCopy(gm_output0[offset], ub_out0_r, t.axis0_size);
        que_output0.FreeTensor(ub_out0_r);
    }
}
```

---

## 5. JIT 编译阶段详解

### 5.1 jit_compile 入口

**文件**: `compiler/python/compile_adapter.py`

```
jit_compile(tiling_def, host_tiling, op_kernel, argv)
  │
  ├─ parse_compile_args(argv)           解析参数: graph_name, output_file, soc_version 等
  │
  ├─ (若指定 output_path) → compile_inner() 到指定目录
  └─ (否则) → tempfile 创建临时目录 → compile_inner()
              (若 AUTOFUSE_DFX_FLAGS 含 codegen_compile_debug=true, 则保留临时目录)
```

### 5.2 compile_inner 流程

```
compile_inner(tiling_def, host_tiling, op_kernel, temp_dir, argv)
  │
  ├─ 1. 创建目录结构:
  │      temp_dir/build/host/
  │      temp_dir/build/device/
  │
  ├─ 2. 写入 4 个源文件:
  │      build/host/autofuse_tiling_data.h          ← tiling_def
  │      build/host/{graph_name}_tiling_func.cpp    ← host_tiling
  │      build/device/autofuse_tiling_data.h        ← tiling_def (同一份)
  │      build/device/{graph_name}_op_kernel.cpp    ← op_kernel
  │
  └─ 3. ascendc_compile.main(argv, temp_dir)
```

### 5.3 ascendc_compile 编译流程

**文件**: `compiler/python/ascendc_compile.py`

```
ascendc_compile.main(argv, temp_dir)
  │
  ├─ 1. generate_cmake_lists(args) → 生成 CMakeLists.txt
  │      │
  │      ├─ cmake_minimum_required(VERSION 3.16.0)
  │      ├─ find_package(ASC)                          ← 查找 CANN 编译工具链
  │      ├─ target: {kernel_name}_kernel (STATIC)      ← AscendC 设备代码编译
  │      │   ├─ 源文件: {graph_name}_op_kernel.cpp
  │      │   ├─ 编译选项: --npu-arch={soc_type} -O2 -DAUTO_FUSE_DEVICE=1
  │      │   └─ 链接: AscendC 编译器内部库
  │      └─ target: {kernel_name} (SHARED)             ← Host 端共享库
  │          ├─ 源文件: {graph_name}_tiling_func.cpp
  │          ├─ 编译选项: -O2 -std=c++17 -DHAVE_TILING
  │          └─ 链接: -Wl,--whole-archive {kernel_name}_kernel
  │                   c_sec, ascendalog, platform, tiling_api,
  │                   graph_base, register, error_manager
  │
  ├─ 2. cmake -S . -B ./build ...                     ← CMake 配置
  │
  ├─ 3. make -C ./build -j{nproc}                     ← 编译
  │      产出: build/lib{kernel_name}.so
  │
  ├─ 4. shutil.copy(src, dst)                          ← 复制 .so 到目标路径
  │
  └─ 5. static_shape_compile(args, temp_dir, so)       ← 静态 shape 优化 (可选)
         │
         ├─ 加载 .so, 调用 AutofuseIsStaticShape()
         ├─ 若为静态 shape:
         │   ├─ 调用 GenConstTilingData() 生成常量 tiling
         │   ├─ 修改内核源码: 将 GET_TILING_DATA 替换为 const 结构体
         │   └─ 重新编译 → 产生优化后的 .so
         └─ 否则跳过
```

### 5.4 SOC 版本映射

| SOC Version | NPU Architecture |
|-------------|-----------------|
| Ascend910B* | dav-2201 |
| Ascend950* | dav-3510 |

### 5.5 编译产物

```
目标路径/
└── lib{kernel_name}.so           # 包含 Host tiling 函数 + Device 内核的共享库
    │
    ├── 导出符号:
    │   ├── GetTilingData()        # Host: 计算 tiling 参数
    │   ├── GetTilingDataSize()    # Host: 返回 tiling 数据大小
    │   ├── AutofuseIsStaticShape()# Host: 是否静态 shape
    │   └── autofuse_{name}()      # Device: AscendC 内核入口
    │
    └── (静态 shape 优化后, tiling 数据被内联为常量)
```

---

## 6. 运行时执行流程

编译产出的 `.so` 在运行时被加载和执行:

```
1. dlopen("lib{kernel_name}.so")

2. Host 端: 调用 GetTilingData(input_data, tiling_data)
   → 根据实际输入 shape 计算 block_dim, tile_size 等

3. 将 tiling_data 传输到设备

4. 启动 kernel:
   autofuse_{name}<<<block_dim, 1, stream>>>(
       gm_input0, gm_input1, ..., gm_output0, ...,
       gm_workspace, gm_tiling_data
   )

5. 等待 kernel 完成, 读取输出
```

---

## 7. ASCIR 算子系统 (ascir.ops)

### 7.1 算子注册

**文件**: `ascir/generator/ascir_builtin_ops.cpp`
**生成位置**: `build/ascir_builtin_ops/ascir_ops.h`

共注册 **102 种**内置算子，每个算子通过 `REG_ASC_IR` 宏注册:

```cpp
REG_ASC_IR(Add)
    .Input("x1", "T")
    .Input("x2", "T")
    .Output("y", "T")
    .DataType("T", TensorType{DT_INT8, DT_UINT8, ..., DT_FLOAT16, DT_FLOAT})
    .ComputeType(ge::ComputeType::kComputeElewise)
    .Impl(soc_versions, { AscIrAttImpl, AscIrCodegenImpl, supported_dtypes });
```

### 7.2 算子分类

| 类别 | 算子 | ComputeType |
|------|------|-------------|
| **数据搬运** | Data, Output, Load, Store, Workspace | kComputeLoad / kComputeStore |
| **标量** | Scalar, IndexExpr | kComputeLoad |
| **逐元素一元** | Abs, Exp, Sqrt, Relu, Sigmoid, Tanh, Cast, Neg, Log, Sin, Cos, ... | kComputeElewise |
| **逐元素二元** | Add, Sub, Mul, Div, Pow, Minimum, Maximum, LogicalAnd/Or, ... | kComputeElewise |
| **逐元素三元** | Where, Select, ClipByValue, Fma | kComputeElewise |
| **比较** | Eq, Ne, Gt, Lt, Ge, Le | kComputeElewise |
| **广播** | Broadcast | kComputeBroadcast |
| **规约** | Sum, Max, Min, Mean, Prod, Any, All | kComputeReduce |
| **数据重组** | Concat, Split, Gather, Transpose | 各自类型 |
| **矩阵** | MatMul, BatchMatMul | kComputeCube |

### 7.3 Python 侧 HintGraph 构建示例

```python
from autofuse.pyautofuse import ascir

# 创建图
g = ascir.HintGraph("elementwise_add")

# 创建符号化尺寸
N = g.CreateSize(1024)
M = g.CreateSize(2048)

# 创建计算轴
axis_n = g.CreateAxis("n", N)
axis_m = g.CreateAxis("m", M)

# 构建算子链: Data → Load → Add → Store → Output
data0 = ascir.ops.Data("input0")
data1 = ascir.ops.Data("input1")

load0 = ascir.ops.Load("load0")
load0.x = data0.y         # 连边
load0.y.axis = [axis_n, axis_m]

load1 = ascir.ops.Load("load1")
load1.x = data1.y
load1.y.axis = [axis_n, axis_m]

add = ascir.ops.Add("add")
add.x1 = load0.y
add.x2 = load1.y
add.y.axis = [axis_n, axis_m]

store = ascir.ops.Store("store")
store.x = add.y

output = ascir.ops.Output("output")
output.x = store.y

# 将算子添加到图
for op in [data0, data1, load0, load1, add, store, output]:
    g.AddNode(op)
```

---

## 8. 两条编译路径对比

AutoFuse 存在两条编译路径，适用于不同的集成场景:

| 维度 | Inductor 路径 | GE (图引擎) 路径 |
|------|--------------|-----------------|
| **入口** | `Autofuser.codegen()` → `jit_compile()` | `asc_codegen_compile()` |
| **触发方式** | Python 直接调用 | GE 编译器流程中自动触发 |
| **代码生成** | `GenerateForInductor()` — 合并为单文件 | `Generate()` — 拆分多文件 |
| **编译工具** | `ascendc_compile.py` (CMake 直接编译) | `ascbc_kernel_compile.py` (TBE compile_op) |
| **产出** | 单个 `.so` 文件 | `.o` + `.json` + `.so` |
| **Tiling** | 合并到 `.so` 内 | 独立 Host `.so` |
| **IO 参数** | 展开式 (每个 IO 独立参数) | IO ≥ 64 时使用 ListTensorDesc |
| **PGO 支持** | 无 | 支持 (通过 AUTOFUSE_FLAGS) |
| **静态 shape** | 支持 (编译时常量内联) | 支持 (更完整的优化) |

---

## 9. 关键文件索引

| 文件 | 用途 |
|------|------|
| `compiler/py_module/pyautofuse.cpp` | Python 绑定: Autofuser, Schedule, CodeGen 类 |
| `compiler/py_module/pyascir_types.h` | Python 类型定义: HintGraph, FusedGraph, Operator 等 |
| `compiler/python/ascir_api.py` | ASCIR Python API |
| `compiler/python/compile_adapter.py` | `jit_compile()` 入口 |
| `compiler/python/ascendc_compile.py` | CMake 编译流程 |
| `compiler/python/asc_codegen_compile.py` | GE 路径完整编译流程 |
| `compiler/python/ascbc_kernel_compile.py` | TBE 内核编译 |
| `optimize/optimize.h/cpp` | Optimizer 类: Schedule 主流程 |
| `optimize/autoschedule/autoschedule.h` | AutoScheduler 自动调度 |
| `optimize/buffer_allocate/buf_que_allocator.h` | Buf/Que 内存分配 |
| `optimize/task_generator/schedule_task_generator.h` | 调度任务生成 |
| `codegen/codegen.h/cpp` | Codegen 入口: GenerateForInductor |
| `codegen/codegen_kernel.h/cpp` | Kernel 类: 内核代码生成 (~4900 行) |
| `codegen/codegen_tiling.h/cpp` | TilingLib: tiling 函数生成 |
| `codegen/codegen_tiling_data.h/cpp` | TilingData: 结构体定义生成 |
| `codegen/api_call/` | 65+ 个算子的 AscendC API 代码生成 |
| `common/schedule_result.h` | FusedScheduledResult 等数据结构 |
| `ascir/meta/ascir.h` | ASCIR 类型别名定义 |
| `ascir/generator/ascir_builtin_ops.cpp` | 102 个内置算子注册 |

---

## 10. 环境变量

| 环境变量 | 说明 |
|---------|------|
| `AUTOFUSE_DFX_FLAGS` | 诊断标志，如 `codegen_compile_debug=true` (保留临时目录) |
| `AUTOFUSE_FLAGS` | 功能标志，如 `autofuse_enable_pgo=true` |
| `ASCEND_HOME_PATH` | CANN 安装路径 |
| `ASCEND_OPP_PATH` | OPP 路径 |
