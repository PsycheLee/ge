# BatchMatMul展平融合Pass样例使用指导

## 功能描述

本样例为BatchMatMul展平融合Pass自定义pass样例，将BatchMatMul转换为Reshape+MatMul+Reshape结构，提供在线推理与atc工具离线编译模型两种方式演示框架如何调用自定义pass完成图优化。本样例使用eager style api和融合接口实现。

## 融合原理

将BatchMatMul（批量矩阵乘法）转换为 **Reshape + MatMul + Reshape** 的组合结构，将批次维度合并到行维度，使计算变为单个大矩阵乘法。

```
原始结构:
  输入A: [b, m, k]   (b个batch，每个是m×k的矩阵)
  输入B: [k, n]      (权重矩阵，所有batch共享)
  输出C: [b, m, n]   (b个batch，每个是m×n的矩阵)
  
融合后结构:
  A → Reshape → [b*m, k] → MatMul → [b*m, n] → Reshape → [b, m, n]
  B → [k, n] ↗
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
| m/k/n静态 | m、k、n维度值已知（非-1），batch可动态 |

## 目录结构

```
├── src
│   ├── batch_matmul_flatten_pass.cpp  // pass实现文件
├── CMakeLists.txt                     // 编译脚本
├── data
│   ├── torch_gen_onnx.py              // torch脚本用于导出onnx
│   ├── torch_forward.py               // torch脚本用于在线推理
│   ├── verify_equivalence.py          // 数学等价性验证脚本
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

1. 配置环境变量(如已执行，跳过)。

   ```
   source ${ASCEND_PATH}/set_env.sh
   ```

2. 使用ATC离线推理。

   - 设置环境变量，dump出编译过程中的模型图：
     ```
     export DUMP_GE_GRAPH=1
     ```
   - 进入data目录执行.py文件导出onnx：
     ```
     python torch_gen_onnx.py
     ```
   - 执行结束后，在data目录下生成.onnx格式的模型文件，名称为model.onnx。
   - 执行ATC工具命令，`soc_version`请根据实际环境修改：
     ```
     atc --model=./model.onnx --framework=5 --soc_version=xxx --output=./model
     ```
   - 日志中出现如下打印：
      ```
      Define pattern for BatchMatmulFlattenPass
      Conditions OK: batch=4, m=3, k=5, n=2
      Define replacement for BatchMatmulFlattenPass
      InferShape success
      ```

3. 在线推理

   - 设置环境变量，dump出编译过程中的模型图：
      ```
      export DUMP_GE_GRAPH=1
      ```
   - 进入data目录执行.py文件进行在线推理（在线推理请确保已安装torch_npu插件）：
      ```
      python torch_forward.py
      ```

4. 查看运行结果

   - 执行完成后，目录下生成一系列.pbtxt文件。
     对比以下dump图：
      - `ge_onnx_xxxxx_PreRunBegin.pbtxt`执行前dump图
      - `ge_onnx_xxxxx_RunCustomPass_AfterInferShape.pbtxt`执行InferShape后的自定义pass dump图

     可以发现模型已按预期优化，即BatchMatMul被Reshape+MatMul+Reshape替换。

   - 若未获得预期结果，可设置如下环境变量（如使用atc命令，还需添加参数`--log=debug`）让日志打印到屏幕，来定位原因。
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
  std::vector<Shape> input_shapes;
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