# ArgMax 算子端到端测试用例

## 测试用例结构

```
argmax_test/
├── CMakeLists.txt                      # CMake 构建配置
├── argmax_backend_generate.cpp         # 代码生成测试
└── test_e2e_argmax_expect_kernel.cpp   # 端到端功能测试
```

## 修改的文件

### 1. share_graph.h
- 添加了 `ArgMaxFusedGraph` 声明

### 2. share_graph.cc
- 添加了 `CreateArgMaxAscGraph` 函数：构建 ArgMax 的 AscGraph
- 添加了 `ArgMaxFusedGraph` 函数：创建完整的计算图

### 3. 主 CMakeLists.txt
- 添加了 `add_subdirectory(argmax_test)`

## 测试用例说明

### 测试配置
- **输入**: 3D tensor [s0, s1, s2]，数据类型 float32
- **输出**: 2D tensor [s0, s1]，数据类型 int64（最大值的索引）
- **Reduce 轴**: 最后一个维度 (axis=2)
- **测试形状**:
  - [32, 16, 16]
  - [32, 16, 32]
  - [16, 32, 64]

### AscGraph 结构
```
data0 (float32)
  ↓
load1 (加载到本地内存)
  ↓
argmax (沿最后一个维度找最大值索引)
  ↓
store1 (存储到全局内存)
  ↓
output (int64)
```

### 关键属性
- `keep_dims = false`: reduce 后维度减少
- `tmp_buffers`: 包含两个临时 buffer（生命周期 -1 和 0）
- 输出数据类型: DT_INT32

## 编译和运行

### 编译
```bash
cd E:\AAA_Code\ge_argMax\tests\autofuse\st\backend_e2e
mkdir build && cd build
cmake ..
make argmax_test -j
```

### 运行
```bash
./argmax_test --gtest_filter="*ArgMax*"
```

## 验证逻辑

测试用例会：
1. 生成随机输入数据
2. 在 CPU 上计算期望的 ArgMax 结果
3. 在 NPU 上运行 ArgMax 算子
4. 比较两个结果，确保完全一致

## 注意事项

1. **TmpBuffer**: ArgMax 需要临时 buffer 用于计算，测试中分配了 8192 字节
2. **输出类型**: ArgMax 输出的是索引，类型为 int64
3. **数据对齐**: 所有 GM 内存分配都加了 32 字节对齐

## 相关文件

- ArgMax R 轴分核实现文档: `argmax_r_axis_multicore.md`
- 算子注册: `ascir/generator/ascir_builtin_ops.cpp`
- Codegen 实现: `ascir/generator/v1_ascir_codegen_impl.h`
- 优化调度: `optimize/task_generator/reduce_schedule_case_generator.cpp`
