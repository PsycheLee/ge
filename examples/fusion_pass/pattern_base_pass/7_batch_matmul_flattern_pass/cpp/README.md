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
| m/k/n静态 | m、k、n维度值已知（非-1），**batch可静态或动态** |

## 目录结构

```
├── src
│   ├── batch_matmul_flatten_pass.cpp  // pass实现文件（支持静态和动态shape）
├── CMakeLists.txt                     // 编译脚本
├── data
│   ├── torch_gen_onnx.py              // torch脚本用于导出静态batch ONNX
│   ├── torch_gen_dynamic_onnx.py      // torch脚本用于导出动态batch ONNX
│   ├── torch_forward.py               // torch脚本用于在线推理
│   ├── verify_equivalence.py          // 数学等价性验证脚本
│   ├── verify_dynamic_pass.py         // 动态shape融合验证脚本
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
   - `MeetRequirements`检查融合条件，包括维度检查、transpose属性检查、静态维度检查。
   - `Replacement`定义替换部分，根据batch是否动态选择静态或动态shape实现。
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
     python torch_gen_onnx.py
     ```
   - 执行结束后，在data目录下生成.onnx格式的模型文件，名称为model.onnx。
   - 执行ATC工具命令，`soc_version`请根据实际环境修改：
     ```
     atc --model=./model.onnx --framework=5 --soc_version=Ascend910B2 --output=./model
     ```
   - 日志中出现如下打印：
      ```
      Define pattern for BatchMatmulFlattenPass
      Conditions OK: batch=4 (dynamic=0), m=3, k=5, n=2
      BuildStaticReplacement: batch=4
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
     python torch_gen_dynamic_onnx.py
     ```
   - 执行ATC工具命令，**必须指定input_shape范围**：
     ```
     atc --model=./model_dynamic.onnx --framework=5 --soc_version=Ascend910B2 \
         --output=./model_dynamic --input_shape="x:-1,3,5;w:5,2"
     ```
   - 日志中出现如下打印：
      ```
      Define pattern for BatchMatmulFlattenPass
      Conditions OK: batch=-1 (dynamic=1), m=3, k=5, n=2
      BuildDynamicReplacement: m=3, k=5, n=2
      InferShape success
      Created node: Shape
      Created node: Slice
      Created node: Mul
      Created node: Concat
      Created node: Reshape
      ```

2. 验证动态shape融合效果。

   - 运行验证脚本：
     ```
     python verify_dynamic_pass.py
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
   python torch_forward.py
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

## AfterInferShape阶段的重要说明

**在AfterInferShape阶段执行pass需要显式调用InferShape**：

```cpp
// 关键代码：在Replacement中调用InferShapeAndCheckSupport
bool InferShapeAndCheckSupport(const GNode &matched_node, const Graph &graph) {
  // 1. 获取原始节点的输入shape
  std::vector<ge::Shape> input_shapes;
  for (size_t i = 0; i < matched_node.GetInputsSize(); i++) {
    TensorDesc tensor_desc;
    matched_node.GetInputDesc(i, tensor_desc);
    input_shapes.emplace_back(tensor_desc.GetShape());
  }

  // 2. 对新创建的节点进行shape推导
  if (GeUtils::InferShape(graph, input_shapes) != SUCCESS) {
    return false;
  }
  return true;
}
```

这与BeforeInferShape阶段不同：BeforeInferShape阶段框架会自动推导shape，而AfterInferShape阶段需要手动调用。

## 验证结果示例

### 静态shape场景验证

**ATC编译日志**：
```
Define pattern for BatchMatmulFlattenPass
Conditions OK: batch=4 (dynamic=0), m=3, k=5, n=2
BuildStaticReplacement: batch=4
InferShape success
Created node: Reshape
Created node: MatMul
Created node: Reshape
Created node: NetOutput
InferShapeAndCheckSupport success
ATC run success, welcome to the next use.
```

**中间产物校验**：
| 文件类型 | 文件名 | 大小 | 说明 |
|---------|--------|------|------|
| ONNX模型 | model.onnx | 145字节 | 包含MatMul节点 |
| OM模型 | model.om | 29K | 静态shape编译产物 |
| dump文件 | *.pbtxt | 13个 | DUMP_GE_GRAPH=1生成 |
| 融合节点 | - | 5个 | 2 Const + 1 MatMul + 2 Reshape |

**融合节点统计**：
```
op_type统计:
  Const: 2
  Data: 2
  MatMul: 1
  Reshape: 2
  NetOutput: 1
```

### 动态shape场景验证

**ATC编译日志**：
```
Define pattern for BatchMatmulFlattenPass
Conditions OK: batch=-1 (dynamic=1), m=3, k=5, n=2
BuildDynamicReplacement: m=3, k=5, n=2
InferShape success
Created node: Shape
Created node: Slice
Created node: Mul
Created node: Concat
Created node: Reshape
Created node: MatMul
Created node: Concat
Created node: Reshape
Created node: NetOutput
InferShapeAndCheckSupport success
ATC run success, welcome to the next use.
```

**中间产物校验**：
| 文件类型 | 文件名 | 大小 | 说明 |
|---------|--------|------|------|
| ONNX模型 | model_dynamic.onnx | 166字节 | batch_size参数动态 |
| OM模型 | model_dynamic_linux_aarch64.om | 98M | 动态shape编译产物 |
| dump文件 | *.pbtxt | 13个 | DUMP_GE_GRAPH=1生成 |
| 融合节点 | - | 17个 | 完整Shape计算链 |

**融合节点统计**：
```
op_type统计:
  Concat: 2
  Const: 6
  Data: 2
  MatMul: 1
  Mul: 1
  NetOutput: 1
  Reshape: 2
  Shape: 1
  Slice: 1
```

**验证脚本输出**：
```
分析文件: ge_onnx_00000004_graph_0_RunCustomPass_AfterInferShape.pbtxt

总节点数: 17
节点类型统计:
  Concat: 2
  Const: 6
  Data: 2
  MatMul: 1
  Mul: 1
  NetOutput: 1
  Reshape: 2
  Shape: 1
  Slice: 1

=== 动态Shape节点检查 ===
✓ Shape: 1 个节点
✓ Slice: 1 个节点
✓ Mul: 1 个节点
✓ Concat: 2 个节点
✓ Reshape: 2 个节点
✓ MatMul: 1 个节点

=== 拓扑连接验证 ===
✓ Shape → Slice 连接正确
✓ Slice → Mul 连接正确

✅ 动态Shape融合Pass验证成功！
```

### 验证完整性对比

| 验证项 | 静态shape | 动态shape | 说明 |
|--------|-----------|-----------|------|
| batch判断 | dynamic=0 | dynamic=1 | 正确识别动态/静态 |
| 融合路径 | BuildStaticReplacement | BuildDynamicReplacement | 调用正确路径 |
| ONNX大小 | 145字节 | 166字节 | 动态维度增加参数描述 |
| OM大小 | 29K | 98M | 动态shape需要更多运行时信息 |
| 融合节点数 | 5个 | 17个 | 动态场景包含Shape计算链 |
| InferShape | ✓ 成功 | ✓ 成功 | AfterInferShape阶段调用 |
| ATC编译 | ✓ 成功 | ✓ 成功 | om文件生成正常 |
| 验证脚本 | - | ✓ 通过 | 所有节点检查通过 |

## 常见问题排查

| 问题 | 可能原因 | 解决方案 |
|------|----------|----------|
| Concat dtype不匹配 | Shape算子默认DT_INT32 | 指定`dtype=ge::DT_INT64` |
| Shape名称冲突 | ge::Shape类和es::Shape函数冲突 | 使用`ge::Shape`显式指定命名空间 |
| 无pbtxt文件 | DUMP_GE_GRAPH未设置 | `export DUMP_GE_GRAPH=1`（完整版dump）|
| 动态shape ATC失败 | 未指定input_shape范围 | 添加`--input_shape="x:-1,3,5"` |
| InferShape失败 | 新节点shape未推导 | 调用`GeUtils::InferShape(graph, input_shapes)` |
| 验证脚本找不到文件 | 正则表达式匹配错误 | 使用`.*`替代`*`：`ge_onnx_.*_graph_.*_RunCustomPass_AfterInferShape.pbtxt` |

## 完整性验证检查项

验证过程中需要校验以下中间产物：

### 编译阶段
- ✓ cmake生成成功（eager style api）
- ✓ make编译成功（libbatch_matmul_flatten_pass.so）
- ✓ make install成功（so文件安装到正确位置）
- ✓ so文件大小：1.4M

### 静态shape场景
- ✓ ONNX文件生成（model.onnx，145字节）
- ✓ ONNX内容校验（包含MatMul节点，输入输出正确）
- ✓ ATC编译成功（日志输出BuildStaticReplacement）
- ✓ om文件生成（model.om，29K）
- ✓ pbtxt文件生成（13个dump文件）
- ✓ 融合节点正确（2Const+1MatMul+2Reshape）

### 动态shape场景
- ✓ ONNX文件生成（model_dynamic.onnx，166字节）
- ✓ ONNX内容校验（batch_size参数动态）
- ✓ ATC编译成功（日志输出BuildDynamicReplacement）
- ✓ om文件生成（model_dynamic_linux_aarch64.om，98M）
- ✓ pbtxt文件生成（13个dump文件，关键文件112K）
- ✓ 融合节点正确（Shape→Slice→Mul→Concat完整链，17节点）
- ✓ 验证脚本通过（所有检查项✓）

### 关键日志校验
每次验证都需要检查以下关键日志输出：
```
Define pattern for BatchMatmulFlattenPass
Conditions OK: batch=X (dynamic=Y)
BuildXXXReplacement
InferShape success
Created node: [节点序列]
InferShapeAndCheckSupport success
ATC run success
```