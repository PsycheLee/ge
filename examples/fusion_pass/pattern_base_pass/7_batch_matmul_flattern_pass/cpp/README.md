# BatchMatMul展平融合Pass样例使用指导

## 功能描述

本样例为BatchMatMul展平融合Pass自定义pass样例，将BatchMatMul转换为Reshape+MatMul+Reshape结构，**支持静态shape和动态shape两种场景**，提供在线推理与atc工具离线编译模型两种方式演示框架如何调用自定义pass完成图优化。本样例使用eager style api和融合接口实现。

## 融合原理

将BatchMatMul（批量矩阵乘法）转换为 **Reshape + MatMul + Reshape** 的组合结构，将批次维度合并到行维度，使计算变为单个大矩阵乘法。

```
原始结构:
  输入A: [b, m, k]   (b个batch，每个是m×k的矩阵)
  输入B: [k, n]      (权重矩阵，所有batch共享)
  输出C: [b, m, n]   (b个batch，每个是m×n的矩阵)
  
融合后结构（静态shape）:
  A → Reshape → [b*m, k] → MatMul → [b*m, n] → Reshape → [b, m, n]
  B → [k, n] ↗                     ↑ Const(shape=[b*m, k])
                                   ↑ Const(shape=[b, m, n])

融合后结构（动态shape）:
  A → Shape → Slice → Mul → Concat → Reshape → MatMul → Concat → Reshape → C
  ↑         ↓       ↓      ↓         ↓ [b*m,k]             ↓ [b,m,n]
  │      batch值  batch×m  ↑                       ↑
  │                  Const(m)                  Const(m,n)
  │                            batch值复用
```

**数学等价性验证**：
```python
# 原始BatchMatMul
C_original = A @ B  # A: [4, 3, 5], B: [5, 2] → C: [4, 3, 2]

# 融合后的计算
A_flat = A.reshape(4*3, 5)  # [12, 5]
C_flat = A_flat @ B         # [12, 2]
C_fused = C_flat.reshape(4, 3, 2)  # [4, 3, 2]

# 结果完全一致！
```

## 适用条件

| 条件 | 说明 |
|------|------|
| A是3维 | A的维度数为3，必须有batch维度 |
| B是2维 | B的维度数为2，权重矩阵，所有batch共享 |
| transpose属性 | adj_x1和adj_x2都为false |
| 维度动态支持 | **支持b/m/k/n全动态（16种组合）**，k动态时运行时验证 |

## 目录结构

```
├── src
│   ├── batch_matmul_flatten_pass.cpp  // pass实现文件（支持静态和动态shape）
├── CMakeLists.txt                     // 编译脚本
├── data
│   ├── gen_static_onnx_combination0.py      // 生成静态shape ONNX（组合0）
│   ├── gen_batch_dynamic_onnx_combination1.py // 生成batch动态ONNX（组合1）
│   ├── gen_all_dynamic_onnx_combination15.py  // 生成全动态ONNX（组合15）
│   ├── verify_math_equivalence.py           // 数学等价性验证脚本
│   ├── verify_graph_topology.py             // 图拓扑结构验证脚本
│   ├── verify_npu_precision.py              // NPU精度验证脚本
│   ├── run_online_inference.py              // 在线推理演示脚本
├── gen_es_api
│   ├── CMakeLists.txt                 // 生成eager style api的编译脚本
```

## 环境要求

- 编译器：GCC >= 7.3.x
- 使用python及其依赖库版本：python>=3.9 、pytorch>=2.1
- 已完成[环境准备](../../../../../docs/build.md#1-环境准备)。

## 实现步骤

1. 定义类`BatchMatmulFlattenPass`继承`PatternFusionPass`。
2. 重写基类`PatternFusionPass`中的3个函数：
   - `Patterns`定义匹配模板，用于在整图中获取与该模板相同的拓扑，同时支持BatchMatMul和BatchMatMulV2。
   - `MeetRequirements`检查融合条件，包括维度检查、transpose属性检查，支持全动态场景（16种组合）。
   - `Replacement`定义替换部分，通过BuildUnifiedReplacement统一函数智能处理静态/动态场景。
3. **重要：AfterInferShape阶段需要显式调用`GeUtils::InferShape()`**进行shape推导。
4. 注册`BatchMatmulFlattenPass`为自定义融合pass，执行阶段为AfterInferShape。

## 关键实现适配点

### ⚠️ Shape算子数据类型匹配（重要）

```cpp
// 动态shape场景必须显式指定dtype=DT_INT64
auto get_shape = es::Shape(input_a, ge::DT_INT64);  // 正确
// auto get_shape = es::Shape(input_a);             // 错误！默认DT_INT32会导致Concat报错
```

**原因**：Shape算子默认输出DT_INT32，而CreateConst创建的是DT_INT64，Concat算子要求输入类型一致。

### 命名空间冲突处理

```cpp
// 使用ge::Shape类时必须显式指定命名空间
ge::Shape shape0 = input0_desc.GetShape();  // 正确
// Shape shape0 = input0_desc.GetShape();    // 错误！名称冲突
```

## 程序编译

假设CANN软件包的安装目录为INSTALL_PATH，例如`/home/HwHiAiUser/Ascend/`。

1. 配置环境变量。

   运行软件包中设置环境变量脚本，命令如下：

   ```
   source ${ASCEND_PATH}/set_env.sh
   ```

   `${ASCEND_PATH}`为CANN软件包安装目录下的cann路径。请替换相关软件包的实际安装路径，例如`${INSTALL_PATH}/cann`。

2. 根据实际情况修改**CMakeLists.txt**文件中的如下信息。

   - ASCEND_PATH：可以设置默认的软件包路径，如果通过set_env.sh设置了`$ASCEND_HOME_PATH`，无需修改。

   - PASS_SO_DIR：可以设置自定义融合pass动态库安装目录名，默认为`pass_so_dir`。

3. 执行如下命令 生成eager style api

   依次执行:

   ```
   mkdir build && cd build
   cmake ..
   ```
   执行后，在**build**目录下产生的es_all_build/generated_code目录中包含es构图api的头文件及源码。

4. 执行make命令编译自定义pass so，成功编译后通过make install将动态库文件libbatch_matmul_flatten_pass.so安装到自定义融合pass目录下。

```
   make -j$(nproc) batch_matmul_flatten_pass
   make install
   ```

### ⚠️ 编译注意事项（重要）

**编译时间说明**：
- **es_all库编译时间较长**：约**5~10分钟**（包含1927个算子的单文件编译）
- **单文件编译特性**：es_all_all_in_one.cpp是一个聚合文件，包含所有算子实现，编译器需要较长时间处理
- **内存需求**：编译过程内存需求正常（测试环境：177Gi空闲内存足够）

> **实现策略说明**：采用BuildUnifiedReplacement统一函数，内部智能判断处理静态/动态场景

**实现架构**：
- 统一入口：BuildUnifiedReplacement函数（代码169-290行）
- 内部判断：根据all_static标志智能选择路径
- 静态路径：5节点（Reshape + MatMul + Reshape + Const）
- 动态路径：10~17节点（Shape + Slice + Mul + Concat + Reshape + MatMul）
- 优势：代码简化、逻辑清晰、统一维护

**⭐ 编译超时问题解决（关键）**：

**问题原因**：
```
工具默认timeout：120秒（2分钟）
实际编译时长：5~10分钟
冲突：120秒 < 5~10分钟 → 进程被强制Terminated
```

**解决方案（必须设置timeout）**：

| 编译方式 | timeout设置 | 示例命令 |
|---------|------------|---------|
| **手动shell** | 无限制（自然等待） | `make -j4` |
| **自动化工具** | 必须设置**≥600000ms（10分钟）** | `make -j4`（timeout=600000） |
| **CI/CD流水线** | 必须设置**≥600秒** | CI配置timeout: 600s |

**正确的编译命令示例**：

```bash
# ✅ 方式1：手动编译（推荐，无timeout限制）
cd build
cmake ..
make -j4  # 自然等待5~10分钟

# ✅ 方式2：自动化工具（必须设置长timeout）
# 示例：bash工具、CI流水线等
timeout=600000  # 10分钟（单位：毫秒）
make -j4
```

**编译过程监控**：
```bash
# 监控编译进程（不要中途杀掉）
ps aux | grep make | grep -v grep

# 监控编译日志
tail -f build/make.log

# 检查编译进度（预计耗时）
ls -lh build/gen_es_api/libes_all.so  # es_all库编译完成后会生成此文件
```

**编译成功标志**：
```bash
ls -lh build/*.so
-rwxr-xr-x libbatch_matmul_flatten_pass.so  # 1.4M，主pass库
-rwxr-xr-x gen_es_api/libes_all.so          # 7.9M，es_all库

# 编译日志最后几行
tail -10 build/make.log
[100%] Built target batch_matmul_flatten_pass
```

**常见编译问题及解决方案**：

| 问题 | 原因 | 解决方案 |
|------|------|---------|
| **编译进程被Terminated** | 编译超时或手动杀掉进程 | **不要中途杀掉进程**，耐心等待5~10分钟 |
| **es_all.so未生成** | es_all编译未完成 | 等待编译完成，检查`build/gen_es_api/libes_all.so` |
| **编译卡住不动** | 正常现象（单文件编译时间长） | 继续等待，监控进程数`ps aux | grep make` |
| **内存不足** | 极少出现（需要大量内存编译） | 检查`free -h`，确保有足够空闲内存 |

**编译建议**：
1. ✅ **耐心等待**：编译es_all库需要5~10分钟，不要中途中断
2. ✅ **使用-j4或-j8**：合理使用并行编译，避免过度并行（建议-j4）
3. ✅ **监控编译日志**：使用`tail -f build/make.log`观察进度
4. ✅ **检查进程状态**：编译进程数为0表示编译结束（成功或失败）
5. ❌ **不要手动杀进程**：中途杀掉进程会导致编译失败，需要重新开始

**重新编译**（如果必须）：
```bash
# 清理编译产物（谨慎操作）
cd build
rm -rf *

# 重新编译（耐心等待）
cmake ..
make -j4  # 预计5~10分钟，不要中断
```

**编译验证脚本**（检查编译结果）：
```bash
#!/bin/bash
# 检查编译是否成功
if [ -f "build/libbatch_matmul_flatten_pass.so" ] && [ -f "build/gen_es_api/libes_all.so" ]; then
    echo "✅ 编译成功"
    ls -lh build/libbatch_matmul_flatten_pass.so
    ls -lh build/gen_es_api/libes_all.so
else
    echo "❌ 编译未完成或失败，请继续等待或检查日志"
    tail -20 build/make.log
fi
```

---

## 程序运行

### 静态shape场景测试

1. 配置环境变量(如已执行，跳过)。

   ```
   source ${ASCEND_PATH}/set_env.sh
   ```

2. 使用ATC离线推理（静态batch）。

   - 设置环境变量，dump出编译过程中的模型图：
     ```
     export DUMP_GE_GRAPH=1  # 完整版dump（包含连边关系和数据信息）
     ```
   - 进入data目录执行.py文件导出onnx：
     ```
     python gen_static_onnx_combination0.py
     ```
   - 执行结束后，在data目录下生成.onnx格式的模型文件，名称为model.onnx。
   - 执行ATC工具命令，`soc_version`请根据实际环境修改：
     ```
     atc --model=./model.onnx --framework=5 --soc_version=Ascend910B3 --output=./model
     ```
- 日志中出现如下打印：
       ```
       Define pattern for BatchMatmulFlattenPass
       Dimension analysis:
         batch: 4 (dynamic=0)
         m: 3 (dynamic=0)
         k: 5 (dynamic=0)
         n: 2 (dynamic=0)
       Estimated nodes: 5
       Conditions OK, allow fusion
       BuildUnifiedReplacement: all_static=true
       All static: pre-compute shape (5 nodes)
       InferShape success
       Created node: Reshape
       Created node: MatMul
       Created node: Reshape
       ```

### 动态shape场景测试

1. 使用ATC离线推理（动态batch）。

   - 设置环境变量：
     ```
     export DUMP_GE_GRAPH=1  # 完整版dump
     ```

   - 进入data目录执行.py文件导出动态batch onnx：
     ```
     python gen_batch_dynamic_onnx_combination1.py
     ```
   - 执行ATC工具命令，**必须指定input_shape范围**：
     ```
     atc --model=./model_dynamic.onnx --framework=5 --soc_version=Ascend910B3 \
         --output=./model_dynamic --input_shape="x:-1,3,5;w:5,2"
     ```
- 日志中出现如下打印：
       ```
       Define pattern for BatchMatmulFlattenPass
       Dimension analysis:
         batch: -1 (dynamic=1)
         m: 3 (dynamic=0)
         k: 5 (dynamic=0)
         n: 2 (dynamic=0)
       Estimated nodes: 10
       Conditions OK, allow fusion
       BuildUnifiedReplacement: all_static=false, batch_dyn=true
       Dynamic path: smart Shape generation
       InferShape success
       Created node: Shape
       Created node: Slice
       Created node: Mul
       Created node: Concat
       Created node: Reshape
       Created node: MatMul
       ```

2. 验证动态shape融合效果。

   - 运行验证脚本：
     ```
     python verify_graph_topology.py
     ```
   - 检查是否包含完整的形状计算链：
     ```
     ✓ Shape: 1 个节点
     ✓ Slice: 1 个节点
     ✓ Mul: 1 个节点
     ✓ Concat: 2 个节点
     ✓ Reshape: 2 个节点
     ✓ MatMul: 1 个节点
     ✅ 动态Shape融合Pass验证成功！
     ```

### 在线推理测试

1. 设置环境变量，dump出编译过程中的模型图：
   ```
   export DUMP_GE_GRAPH=1  # 完整版dump
   ```
2. 进入data目录执行.py文件进行在线推理（在线推理请确保已安装torch_npu插件）：
   ```
   python run_online_inference.py
   ```

### 查看运行结果

1. 查看dump图结构（需要设置DUMP_GE_GRAPH=1）：

   执行完成后，目录下生成一系列.pbtxt文件。
   对比以下dump图：
    - `ge_onnx_xxxxx_PreRunBegin.pbtxt`执行前dump图
    - `ge_onnx_xxxxx_RunCustomPass_AfterInferShape.pbtxt`执行InferShape后的自定义pass dump图

   验证节点类型：
   ```bash
   # 静态场景：Reshape → MatMul → Reshape
   grep "op_type:" ge_onnx_xxxxx_RunCustomPass_AfterInferShape.pbtxt | sort | uniq
   
   # 动态场景：Shape → Slice → Mul → Concat → Reshape → MatMul
   grep "op_type:" ge_onnx_xxxxx_RunCustomPass_AfterInferShape.pbtxt | sort | uniq
   ```

2. 若未获得预期结果，可设置如下环境变量（如使用atc命令，还需添加参数`--log=debug`）让日志打印到屏幕，来定位原因。
   ```bash
   export ASCEND_SLOG_PRINT_TO_STDOUT=1
   export ASCEND_GLOBAL_LOG_LEVEL=0
   ```

## 完整验证流程

本章节详细说明如何对三种典型场景进行完整验证，包括：Pass日志校验、dump图节点检查、推理结果检查。

### 验证准备

#### 1. 验证工具清单

| 工具类型 | 文件路径 | 作用说明 |
|---------|---------|---------|
| **ONNX生成工具** | `data/gen_static_onnx_combination0.py` | 生成组合0（全静态）ONNX模型 |
| | `data/gen_batch_dynamic_onnx_combination1.py` | 生成组合1（batch动态）ONNX模型 |
| | `data/gen_all_dynamic_onnx_combination15.py` | 生成组合15（全动态）ONNX模型 |
| **验证脚本** | `data/verify_math_equivalence.py` | 验证数学等价性（CPU计算） |
| | `data/verify_graph_topology.py` | 验证dump图拓扑结构 |
| | `data/verify_npu_precision.py` | 验证NPU推理精度（需要NPU环境） |
| | `data/run_online_inference.py` | 在线推理演示（需要torch_npu） |

#### 2. 环境要求

```bash
# 2.1 基础环境（所有验证都需要）
source ${ASCEND_HOME_PATH}/set_env.sh

# 2.2 编译Pass动态库（首次验证需要）
cd build
cmake ..
make -j8                    # 编译约10分钟（包含es_all）
make install                # 安装到CANN目录

# 2.3 Python依赖（验证脚本需要）
pip install torch onnx numpy  # CPU验证
pip install torch_npu torchair  # NPU验证（可选）

# 2.4 dump图环境变量（ATC编译时需要）
export DUMP_GE_GRAPH=1       # 启用dump图生成
```

#### 3. 验证流程概览

```mermaid
flowchart TB
    subgraph prepare["准备阶段"]
        P1["编译Pass动态库"]
        P2["设置环境变量"]
    end
    
    subgraph combo0["组合0验证（全静态）"]
        A1["生成ONNX"]
        A2["ATC编译"]
        A3["日志校验"]
        A4["dump图检查"]
        A5["数学等价性验证"]
    end
    
    subgraph combo1["组合1验证（batch动态）"]
        B1["生成ONNX"]
        B2["ATC编译<br/>指定input_shape"]
        B3["日志校验"]
        B4["dump图检查"]
        B5["多batch精度验证"]
    end
    
    subgraph combo15["组合15验证（全动态）"]
        C1["生成ONNX"]
        C2["ATC编译<br/>全动态input_shape"]
        C3["日志校验"]
        C4["dump图检查<br/>Mul双动态"]
        C5["精度验证"]
    end
    
    prepare --> combo0 --> combo1 --> combo15
    
    style prepare fill:#f5f5f5
    style combo0 fill:#e8f5e9
    style combo1 fill:#fff3e0
    style combo15 fill:#ffebee
```

---

### 验证流程概述

```mermaid
flowchart LR
    A[生成ONNX] --> B[ATC编译]
    B --> C[Pass日志校验]
    C --> D[dump图检查]
    D --> E[推理结果验证]
    
    style A fill:#e1f5fe
    style B fill:#fff9c4
    style C fill:#c8e6c9
    style D fill:#fff3e0
    style E fill:#ffebee
```

---

### 一、组合0验证（全静态场景）

#### 1.1 生成ONNX模型

```bash
cd data
python3 gen_static_onnx_combination0.py
```

**预期输出**：
```
Generated static ONNX: model.onnx
Parameters: batch=4, m=3, k=5, n=2
```

**验证检查**：
```bash
# 检查ONNX文件生成
ls -lh model.onnx
# 预期：model.onnx (约145 bytes)

# 检查ONNX结构
python3 -c "import onnx; model = onnx.load('model.onnx'); print(model.graph.input)"
# 预期：x: [4, 3, 5], w: [5, 2]（静态shape）
```

#### 1.2 ATC编译与Pass日志校验

```bash
export DUMP_GE_GRAPH=1
atc --model=model.onnx --framework=5 --soc_version=Ascend910B3 \
    --output=model_combination0 --output_type=FP16 --log=info
```

**Pass日志校验要点**（使用表格逐项检查）：

| 校验项 | 预期输出 | 实际输出 | 状态 |
|-------|---------|---------|------|
| **Pass触发** | `Define pattern for BatchMatmulFlattenPass` | ___ | ⬜ 待检查 |
| **维度识别** | `batch: 4, m: 3, k: 5, n: 2` | ___ | ⬜ 待检查 |
| **动态标志** | `(dynamic=0)` 所有维度 | ___ | ⬜ 待检查 |
| **节点估算** | `Estimated nodes: 5` | ___ | ⬜ 待检查 |
| **条件通过** | `Conditions OK, allow fusion` | ___ | ⬜ 待检查 |
| **细粒度判断** | `reshape1_static=1, reshape2_static=1` | ___ | ⬜ 待检查 |
| **shape预计算** | `reshape1_shape: Const([12, 5])` | ___ | ⬜ 待检查 |
| **节点创建** | `Reshape + MatMul + Reshape` | ___ | ⬜ 待检查 |
| **InferShape** | `InferShape success` | ___ | ⬜ 待检查 |

**完整日志示例**（参考对比）：
```
Define pattern for BatchMatmulFlattenPass
Dimension analysis:
  batch: 4 (dynamic=0)
  m: 3 (dynamic=0)
  k: 5 (dynamic=0)
  n: 2 (dynamic=0)
Estimated nodes: 5
Conditions OK, allow fusion
BuildReplacement: batch=4, m=3, k=5, n=2
reshape1_static=1, reshape2_static=1
reshape1_shape: Const([12, 5])
reshape2_shape: Const([4, 3, 2])
InferShape success
Created node: Reshape
Created node: MatMul
Created node: Reshape
Created node: NetOutput
InferShapeAndCheckSupport success
ATC run success
```

#### 1.3 dump图节点检查

**步骤1：查找dump文件**

```bash
# 查找Pass执行后的dump文件
ls -lh ge_onnx_*_RunCustomPass_AfterInferShape.pbtxt

# 如果找不到，检查DUMP_GE_GRAPH环境变量
echo $DUMP_GE_GRAPH  # 应输出：1
```

**步骤2：检查节点类型**

```bash
# 统计节点类型和数量
grep "op_type:" ge_onnx_*_RunCustomPass_AfterInferShape.pbtxt | sort | uniq -c

# 预期输出（组合0）：
#   2 Reshape    # reshape1和reshape2
#   1 MatMul     # 核心计算
#   2 Const      # reshape1_shape和reshape2_shape
#   1 NetOutput  # 输出节点
```

**步骤3：检查节点总数**

```bash
# 统计核心节点数（不含Const和Data）
grep "op_type:" ge_onnx_*_RunCustomPass_AfterInferShape.pbtxt | \
  grep -v "Const\|Data\|NetOutput" | wc -l
# 预期：5（Reshape + MatMul + Reshape）
```

**步骤4：检查reshape shape值**

```bash
# 检查reshape1_shape是否预计算为[12, 5]
grep -A 5 "name: \"reshape1_shape\"" ge_onnx_*_RunCustomPass_AfterInferShape.pbtxt

# 预期：
#   name: "reshape1_shape"
#   op_type: "Const"
#   attr {
#     key: "value"
#     value {
#       int_val: 12
#       int_val: 5
#     }
#   }
```

#### 1.4 推理结果验证（数学等价性）

```bash
python3 verify_math_equivalence.py
```

**验证原理**：
- **原始方法**：逐batch计算 `C[i] = A[i] @ B`
- **融合方法**：展平计算 `C_flat = A.reshape(b*m, k) @ B`
- **等价性**：`C_original == C_fused.reshape(b, m, n)`

**预期输出**：
```
=== 数学等价性验证 ===
Batch size: 4, m: 3, k: 5, n: 2
原始方法计算：
  C[0] = A[0] @ B  -> shape [3, 2]
  C[1] = A[1] @ B  -> shape [3, 2]
  ...

融合方法计算：
  A_flat = A.reshape(12, 5)  -> shape [12, 5]
  C_flat = A_flat @ B        -> shape [12, 2]
  C_fused = C_flat.reshape(4, 3, 2)  -> shape [4, 3, 2]

Maximum difference: 0.0
✅ Verification passed! Fusion is mathematically equivalent.
```

**验证检查表**：

| 检查项 | 预期结果 | 状态 |
|-------|---------|------|
| A_flat shape | [12, 5] (batch*m, k) | ⬜ |
| C_flat shape | [12, 2] (batch*m, n) | ⬜ |
| C_fused shape | [4, 3, 2] (batch, m, n) | ⬜ |
| max_diff | 0.0（完全一致） | ⬜ |

---

### 二、组合1验证（batch动态场景）

#### 2.1 生成ONNX模型

```bash
cd data
python3 gen_batch_dynamic_onnx_combination1.py
```

**预期输出**：
```
Generated dynamic batch ONNX: model.onnx
Parameters: batch=-1（动态）, m=3, k=5, n=2
```

**验证检查**：
```bash
# 检查ONNX动态shape
python3 -c "import onnx; model = onnx.load('model.onnx'); print(model.graph.input[0].type.tensor_type.shape.dim)"
# 预期：batch_dim.param_value=-1（动态），m/k/n固定值
```

#### 2.2 ATC编译与Pass日志校验

```bash
export DUMP_GE_GRAPH=1
atc --model=model.onnx --framework=5 --soc_version=Ascend910B3 \
    --output=model_combination1 --output_type=FP16 \
    --input_shape="x:-1,3,5;w:5,2" --log=info
```

**⚠️ 关键参数说明**：
- `--input_shape="x:-1,3,5;w:5,2"`：指定输入shape范围
  - `x:-1,3,5`：输入x的batch=-1（动态），m=3，k=5
  - `w:5,2`：权重w的shape固定为[5, 2]

**Pass日志校验要点**：

| 校验项 | 预期输出 | 实际输出 | 状态 |
|-------|---------|---------|------|
| **Pass触发** | `Define pattern for BatchMatmulFlattenPass` | ___ | ⬜ |
| **维度识别** | `batch: -1, m: 3, k: 5, n: 2` | ___ | ⬜ |
| **动态标志** | `batch: -1 (dynamic=1)` | ___ | ⬜ |
| **节点估算** | `Estimated nodes: 10` | ___ | ⬜ |
| **细粒度判断** | `reshape1_static=0, reshape2_static=0` | ___ | ⬜ |
| **shape构建** | `reshape1_shape: Mul + Concat` | ___ | ⬜ |
| **节点创建** | `Shape + Slice + Mul + Concat + Reshape + MatMul` | ___ | ⬜ |
| **节点总数** | 10个核心节点 | ___ | ⬜ |

**完整日志示例**：
```
Define pattern for BatchMatmulFlattenPass
Dimension analysis:
  batch: -1 (dynamic=1)
  m: 3 (dynamic=0)
  k: 5 (dynamic=0)
  n: 2 (dynamic=0)
Estimated nodes: 10
Conditions OK, allow fusion
BuildReplacement: batch=-1, m=3, k=5, n=2
reshape1_static=0, reshape2_static=0
reshape1_shape: Mul + Concat
reshape2_shape: Concat
InferShape success
Created node: Shape
Created node: Slice
Created node: Mul
Created node: Concat
Created node: Concat
Created node: Reshape
Created node: MatMul
Created node: Reshape
Created node: NetOutput
InferShapeAndCheckSupport success
ATC run success
```

#### 2.3 dump图节点检查

**步骤1：统计节点类型**

```bash
grep "op_type:" ge_onnx_*_RunCustomPass_AfterInferShape.pbtxt | sort | uniq -c

# 预期输出（组合1）：
#   1 Shape      # 获取A的shape [batch, m, k]
#   1 Slice      # 取出batch值
#   1 Mul        # 计算 batch * m
#   2 Concat     # 拼接 [batch*m, k] 和 [batch, m, n]
#   2 Reshape    # reshape1和reshape2
#   1 MatMul     # 核心计算
#   1 NetOutput  # 输出节点
```

**步骤2：运行拓扑验证脚本**

```bash
python3 verify_graph_topology.py
```

**预期输出**：
```
=== 动态Shape节点检查 ===
✓ Shape: 1 个节点 - [Shape_0]
✓ Slice: 1 个节点 - [Slice_1]
✓ Mul: 1 个节点 - [Mul_2]
✓ Concat: 2 个节点 - [Concat_3, Concat_4]
✓ Reshape: 2 个节点 - [Reshape_5, Reshape_6]
✓ MatMul: 1 个节点 - [MatMul_7]

=== 拓扑连接验证 ===
✓ Shape → Slice 连接正确: Shape_output → Slice_input
✓ Slice → Mul 连接正确: Slice_output → Mul_input[0]
✓ Mul → Concat 连接正确: Mul_output → Concat_input

✅ 动态Shape融合Pass验证成功！
```

**拓扑检查表**：

| 连接 | 预期关系 | 状态 |
|------|---------|------|
| Shape(A) → Slice | Shape输出为Slice输入 | ⬜ |
| Slice → Mul | Slice(batch)为Mul输入0 | ⬜ |
| Mul输入1 | Const(m=3)或Slice(m) | ⬜ |
| Mul → Concat | Mul输出为Concat输入 | ⬜ |
| Concat → Reshape1 | Concat输出为reshape1_shape | ⬜ |

#### 2.4 推理结果验证（多batch测试）

**方法1：NPU精度验证（推荐）**

```bash
python3 verify_npu_precision.py
```

**预期输出**：
```
=== 验证动态shape场景（组合1） ===
测试batch_size=2:
  CPU计算: shape [2, 3, 2]
  NPU推理: shape [2, 3, 2]
  ✅ batch=2验证通过，max_diff=...
测试batch_size=4:
  ✅ batch=4验证通过，max_diff=...
测试batch_size=8:
  ✅ batch=8验证通过，max_diff=...
测试batch_size=16:
  ✅ batch=16验证通过，max_diff=...

✅ 动态shape精度验证全部通过！支持batch=[2, 4, 8, 16]
```

**方法2：在线推理测试**

```bash
python3 run_online_inference.py
```

**预期输出**：
```
Running online inference on NPU...
Input: x.shape=[4, 3, 5], w.shape=[5, 2]
Output: result.shape=[4, 3, 2]
✅ Online inference success!
```

---

### 三、组合15验证（全动态场景）

#### 3.1 生成ONNX模型

```bash
cd data
python3 gen_all_dynamic_onnx_combination15.py
```

**预期输出**：
```
Generated all-dynamic ONNX: model.onnx
Parameters: batch=-1, m=-1, k=-1, n=-1（全动态）
```

**验证检查**：
```bash
# 检查所有维度都是动态
python3 -c "import onnx; model = onnx.load('model.onnx'); \
  for dim in model.graph.input[0].type.tensor_type.shape.dim: \
    print(f'dim={dim.dim_value}, dynamic={dim.dim_param}')"
# 预期：所有维度dim_param不为空（动态）
```

#### 3.2 ATC编译与Pass日志校验

```bash
export DUMP_GE_GRAPH=1
atc --model=model.onnx --framework=5 --soc_version=Ascend910B3 \
    --output=model_combination15 --output_type=FP16 \
    --input_shape="x:-1,-1,-1;w:-1,-1" --log=info
```

**⚠️ 关键参数**：
- `--input_shape="x:-1,-1,-1;w:-1,-1"`：全动态输入
  - `x:-1,-1,-1`：输入x的batch/m/k全部动态
  - `w:-1,-1`：权重w的k/n全部动态

**Pass日志校验要点**：

| 校验项 | 预期输出 | 实际输出 | 状态 |
|-------|---------|---------|------|
| **维度识别** | `batch=-1, m=-1, k=-1, n=-1` | ___ | ⬜ |
| **动态标志** | `(dynamic=1)` 所有维度 | ___ | ⬜ |
| **节点估算** | `Estimated nodes: 12` | ___ | ⬜ |
| **细粒度判断** | `reshape1_static=0, reshape2_static=0` | ___ | ⬜ |
| **shape构建** | `reshape1_shape: Mul + Concat` | ___ | ⬜ |
| **Mul双动态** | `Created node: Mul`（两个Slice输入） | ___ | ⬜ |
| **节点总数** | 12个核心节点 | ___ | ⬜ |

**完整日志示例**：
```
Define pattern for BatchMatmulFlattenPass
Dimension analysis:
  batch: -1 (dynamic=1)
  m: -1 (dynamic=1)
  k: -1 (dynamic=1)
  n: -1 (dynamic=1)
Estimated nodes: 12
Conditions OK, allow fusion
BuildReplacement: batch=-1, m=-1, k=-1, n=-1
reshape1_static=0, reshape2_static=0
reshape1_shape: Mul + Concat
reshape2_shape: Concat
InferShape success
Created node: Shape        # Shape(A)
Created node: Slice        # Slice(batch)
Created node: Slice        # Slice(m)
Created node: Slice        # Slice(k)
Created node: Shape        # Shape(B)
Created node: Slice        # Slice(n)
Created node: Mul          # Mul(batch, m) 双动态！
Created node: Concat       # Concat([batch*m, k])
Created node: Concat       # Concat([batch, m, n])
Created node: Reshape      # Reshape1
Created node: MatMul       # MatMul（k动态）
Created node: Reshape      # Reshape2
Created node: NetOutput
InferShapeAndCheckSupport success
ATC run success
```

#### 3.3 dump图节点检查

**步骤1：统计节点类型**

```bash
grep "op_type:" ge_onnx_*_RunCustomPass_AfterInferShape.pbtxt | sort | uniq -c

# 预期输出（组合15）：
#   2 Shape      # Shape(A) + Shape(B)
#   4 Slice      # Slice(b), Slice(m), Slice(k), Slice(n)
#   1 Mul        # Mul(batch, m)
#   2 Concat     # Concat reshape shapes
#   2 Reshape    # reshape1 + reshape2
#   1 MatMul     # 核心计算（k动态）
| 错误现象 | 原因 | 解决方法 |
|---------|------|---------|
| reshape1_static=0（应该是1） | ONNX生成时batch=-1 | 修改ONNX生成脚本 |
| reshape1_static=0（应该是1） | ATC未指定input_shape | 添加`--input_shape="x:4,3,5"` |
| batch显示为None | ONNX缺少shape信息 | 检查torch.onnx.export参数 |

#### 5.3 dump图节点数不符合预期

**症状**：节点数多于预期

**排查步骤**：

```bash
# 步骤1：检查reshape1_static日志
grep "reshape1_static" atc输出

# 步骤2：如果reshape1_static=0但应该是1
# 说明有维度未正确识别为静态，检查：
grep "dynamic=" atc输出 | grep "1"

# 步骤3：检查是否创建了多余Const节点
grep "op_type: \"Const\"" ge_onnx_*.pbtxt | wc -l

# 步骤4：检查节点连接关系
grep "input:" ge_onnx_*.pbtxt | head -20
```

**预期节点数参考**：

| 组合 | reshape1_static | reshape2_static | 预期节点数 |
|------|----------------|----------------|-----------|
| 组合0 | 1 | 1 | **5**（Reshape + MatMul + Reshape + Const） |
| 组合1 | 0 | 0 | **10**（Shape + Slice + Mul + Concat + Reshape + MatMul） |
| 组合15 | 0 | 0 | **12**（Shape(2) + Slice(4) + Mul + Concat + Reshape + MatMul） |

#### 5.4 推理精度验证失败


# 步骤3：检查Mul计算顺序
# 正确：Mul(batch, m)
# 错误：Mul(m, batch)
grep -A 5 "Mul" ge_onnx_*.pbtxt

# 步骤4：检查NPU环境
echo $ASCEND_HOME_PATH
npu-smi info  # 检查NPU状态
```

**精度问题分类**：

| 现象 | 原因 | 解决方法 |
|------|------|---------|
| 数学等价性失败 | 融合逻辑错误 | 检查BuildReplacement代码 |
| NPU精度失败（CPU正常） | NPU算子精度问题 | 检查FP16精度损失 |
| 多batch部分失败 | 动态shape处理错误 | 检查GetDimValue逻辑 |

#### 5.5 dump文件未生成

**症状**：找不到pbtxt文件

**排查步骤**：

```bash
# 步骤1：检查环境变量
echo $DUMP_GE_GRAPH
# 预期：1（已设置）

# 步骤2：如果未设置
export DUMP_GE_GRAPH=1

# 步骤3：重新执行ATC
atc --model=model.onnx ...

# 步骤4：查找dump文件（可能在/tmp或当前目录）
find . -name "ge_onnx_*.pbtxt" -mmin -10
find /tmp -name "ge_onnx_*.pbtxt" -mmin -10
```

---

### 六、验证成功标准

当所有验证项都通过时，应满足以下标准：

#### 6.1 Pass日志验证标准

- ✅ 所有维度正确识别（静态dynamic=0，动态dynamic=1）
- ✅ reshape1_static和reshape2_static判断正确
- ✅ 节点数估算与实际一致
- ✅ InferShape success

#### 6.2 dump图验证标准

- ✅ 核心节点数符合预期
- ✅ 静态场景：Const直接存储shape
- ✅ 动态场景：Shape→Slice→Mul→Concat链路完整
- ✅ Mul双动态场景：两个Slice输入

#### 6.3 推理验证标准

- ✅ 数学等价性：max_diff=0.0（CPU计算）
- ✅ NPU精度：max_diff < 1e-5（FP16精度）
- ✅ 多batch验证：batch=[2,4,8,16]全部通过

---
```