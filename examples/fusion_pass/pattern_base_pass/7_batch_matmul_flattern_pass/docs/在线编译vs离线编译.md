# 在线编译 vs 离线编译 - Pass适用场景说明

## 编译方式对比

| 编译方式 | 工具 | 配置文件 | Pass适用性 | BatchMatMul生成 |
|---------|------|---------|-----------|----------------|
| **在线编译** | torch.compile + torchair | ❌ 无配置文件 | ❌ 不适用 | ❌ 直接生成MatMul |
| **离线编译** | ATC (ONNX → OM) | ✓ 融合开关文件 | ✓ 适用 | ✓ 生成BatchMatMulV2 |

## 在线编译（torch.compile + torchair）

### 特点

1. **编译流程**：
   ```
   PyTorch模型 → torch.compile → torchair → GE图 → 动态执行
   ```

2. **没有ATC编译器参与**：
   - 不生成OM文件
   - 不使用融合开关配置文件
   - torchair有自己的优化流程

3. **算子生成逻辑不同**：
   ```python
   # PyTorch代码
   y = torch.matmul(x, w)  # x: [4,3,5], w: [5,2]
   
   # torchair解析后 → 直接生成MatMul算子
   # 不会生成BatchMatMul算子
   ```

### 为什么不生成BatchMatMul？

torchair的解析逻辑：
- `torch.matmul` → 直接映射为GE的`MatMul`算子
- 不经过ONNX Parser，不触发BatchMatMul逻辑
- 优化路径：PyTorch → GE MatMul（跳过BatchMatMul）

### 在线编译验证结果

我们之前的验证：
```
torch.matmul(x, w)  # 期望生成BatchMatMul
→ dump图显示：MatMul算子（不是BatchMatMul）
→ Pass未触发（因为没有BatchMatMul算子）
```

**结论**：在线编译不会生成BatchMatMul算子，Pass不适用。

## 离线编译（ATC）

### 特点

1. **编译流程**：
   ```
   ONNX模型 → ATC编译器 → GE优化 → OM模型
   ```

2. **使用ATC编译器**：
   - 生成OM文件
   - 支持融合开关配置文件
   - 应用GE的融合Pass库

3. **算子生成逻辑不同**：
   ```python
   # ONNX模型定义
   node = onnx.helper.make_node('MatMul', inputs=['x', 'w'], outputs=['y'])
   
   # ONNX Parser解析 → 生成BatchMatMulV2算子
   # 然后GE优化（包括我们的Pass）
   ```

### 为什么生成BatchMatMulV2？

ONNX Parser的解析逻辑：
- ONNX `MatMul`节点 → 映射为GE的`BatchMatMulV2`算子
- 这是ONNX Parser的标准行为
- 后续GE优化Pass可以处理（包括我们的BatchMatmulFlattenPass）

### 离线编译验证结果

我们的验证：
```
ONNX MatMul节点
→ ATC编译 → BatchMatMulV2算子（dump图验证）
→ Pass触发 → MatMul + Reshape（融合生效）
→ OM模型优化成功
```

**结论**：离线编译生成BatchMatMulV2算子，Pass适用。

## 融合开关配置文件的作用域

### 仅适用于离线编译（ATC）

```bash
# ATC编译时使用配置文件
atc --model=model.onnx --output=model.om \
    --fusion_switch_file=disable_batch_matmul_fusion.cfg
```

配置文件控制ATC编译器中的GE融合Pass：
- GraphFusion（图融合）
- OpFusion（算子融合）

### 不适用于在线编译（torch.compile）

```python
# torch.compile不使用配置文件
model = torch.compile(model, backend="torchair")
# 没有--fusion_switch_file的概念
```

torchair有自己的优化控制：
- 通过Python API控制
- 不读取cfg配置文件

## 为什么我们的Pass设计针对离线场景？

### Pass注册位置

```cpp
// batch_matmul_flatten_pass.cpp
REG_FUSION_PASS(BatchMatmulFlattenPass)
    .Stage(CustomPassStage::kAfterInferShape);
```

这个Pass注册在GE的融合Pass库中，由ATC编译器调用。

### Pass执行时机

**离线编译**：
```
ONNX → ATC → Parser → BatchMatMulV2 → 
  ↓ Pass执行（AfterInferShape阶段）
MatMul + Reshape → OM模型
```

**在线编译**：
```
PyTorch → torchair → MatMul（直接）→ 
  ↓ Pass不执行（无BatchMatMul算子）
动态执行（无OM）
```

## 验证方法对比

| 验证场景 | 验证方法 | BatchMatMul生成 | Pass触发 |
|---------|---------|----------------|---------|
| **在线编译** | torch.compile + dump图 | ❌ 直接MatMul | ❌ 不触发 |
| **离线编译** | ATC + dump图 | ✓ BatchMatMulV2 | ✓ 触发 |

### 在线验证失败原因

我们之前的尝试：
```python
# 期望：torch.matmul → BatchMatMul → Pass融合
# 实际：torch.matmul → MatMul（直接）
# 结果：Pass未触发
```

这不是Pass的问题，而是torchair的解析逻辑与ONNX Parser不同。

### 离线验证成功原因

我们验证的流程：
```bash
# ONNX → ATC → BatchMatMulV2 → Pass → MatMul+Reshape ✓
python3 gen_onnx.py  # ONNX MatMul节点
atc --model=model.onnx --output=model.om  # ATC编译
# dump图：BatchMatMulV2 → MatMul+Reshape ✓
```

## 总结

### Pass适用场景

| 场景 | Pass适用性 | 原因 |
|------|-----------|------|
| **离线模型优化** | ✓ 适用 | ONNX Parser生成BatchMatMulV2 |
| **在线推理优化** | ❌ 不适用 | torchair直接生成MatMul |

### 编译工具差异

| 工具 | 配置文件 | 算子生成 |
|------|---------|---------|
| **torch.compile** | ❌ 无 | MatMul（直接） |
| **ATC** | ✓ 有 | BatchMatMulV2 |

### 正确验证方法

**离线场景验证**（推荐）：
```bash
# 1. 生成ONNX模型
python3 gen_onnx.py

# 2. ATC编译
export BATCH_MATMUL_FUSION_ENABLE=1
atc --model=model.onnx --output=model.om --dump_model=1

# 3. dump图验证
grep "BatchMatMul" ge_onnx_*AfterInferShape.pbtxt
# 预期：BatchMatMul消失，MatMul+Reshape出现 ✓
```

**在线场景验证**（不推荐）：
```python
# torch.compile不会生成BatchMatMul，Pass不触发
# 不适合验证本Pass
```

---

**关键结论**：

1. ✅ **融合开关配置文件仅用于ATC离线编译**
2. ✅ **在线编译没有配置文件的概念**
3. ✅ **Pass适用于离线优化，不适用于在线推理**
4. ✅ **这是算子生成逻辑差异，不是Pass设计问题**
