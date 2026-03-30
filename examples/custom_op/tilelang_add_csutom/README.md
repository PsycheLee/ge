# torch注册NPU自定义算子入GE图样例

## 概述

本样例演示如何将使用 aclnn API 实现的 NPU 自定义算子注册到 GE 图中，实现以下三个设计目标：

1. **目标1**：使用 `aclnnAdd` 实现 NPU 侧加法算子，注册到 `PrivateUse1`（昇腾）dispatch key，使 NPU 张量可在 Python eager 模式下调用
2. **目标2**：`AddCustom` 类（GE 算子执行类）内部通过 **libtorch Dispatcher** 调用 `tilelang_op::tilelang_add`，而非直接调用函数，保持与 PyTorch 算子体系的一致性
3. **目标3**：Python 测试脚本使用 `torch.compile(fullgraph=True)` + torchair NPU backend 进行**图模式**端到端验证

## 算子描述

- 算子功能：两个张量逐元素相加，数学表达式为 `z = x + y`

- 算子规格：
  <table>
  <tr><td rowspan="1" align="center">算子类型(OpType)</td><td colspan="4" align="center">AddCustom</td></tr>
  <tr><td rowspan="3" align="center">算子输入</td><td align="center">name</td><td align="center">shape</td><td align="center">data type</td><td align="center">format</td></tr>
  <tr><td align="center">x</td><td align="center">8 * 2048</td><td align="center">float32</td><td align="center">ND</td></tr>
  <tr><td align="center">y</td><td align="center">8 * 2048</td><td align="center">float32</td><td align="center">ND</td></tr>
  <tr><td rowspan="1" align="center">算子输出</td><td align="center">z</td><td align="center">8 * 2048</td><td align="center">float32</td><td align="center">ND</td></tr>
  </table>

## 关键设计点

### 1. 两个 dispatch key 注册（`tilelang_add_impl.cpp`）

同一个算子 `tilelang_op::tilelang_add` 注册两个 dispatch key，分别服务不同调用场景：

| dispatch key | 调用场景 | 实现逻辑 |
|---|---|---|
| `PrivateUse1` | GE `AddCustom::Execute` 和 Python eager 模式 | 使用 aclnnAdd 在 NPU 上执行加法 |
| `Meta` | `torch.compile(fullgraph=True)` 图捕获阶段形状推导 | 返回与输入同形状的空张量 |

```cpp
// PrivateUse1 key：供 Python eager 模式 NPU tensor 调用
TORCH_LIBRARY_IMPL(tilelang_op, PrivateUse1, m) {
    m.impl("tilelang_add", TORCH_FN(tilelang_op::tilelang_add_npu_impl));
}

// Meta key：torchair / torch.compile 图模式形状推导
TORCH_LIBRARY_IMPL(tilelang_op, Meta, m) {
    m.impl("tilelang_add", [](const at::Tensor& x, const at::Tensor& y) -> at::Tensor {
        return at::empty_like(x);
    });
}
```

### 2. AddCustom 通过 Dispatcher 调用自定义算子（`custom_op.cpp`）

`AddCustom::Execute` 不直接调用计算函数，而是通过 `torch::Dispatcher` 在运行时查找并调用 `tilelang_op::tilelang_add`，体现 libtorch 算子调度机制的使用：

```
gert::Tensor (NPU)
  │  torch::from_blob → NPU at::Tensor
  │  Dispatcher::findSchemaOrThrow("tilelang_op::tilelang_add")
  │  op.call(npu_tensor)  ← 自动 dispatch 到 PrivateUse1 key
  ▼
gert::Tensor output (NPU)
```

`Meta` key 的注册是 `fullgraph=True` 能成功捕获完整 FX 图的前提——缺少 Meta 实现时 dynamo 无法推导输出形状，会触发 graph break 并报错。

### 3. torchair converter 与图模式调用链（`tilelang_add_test.py`）

Python 图模式下，torchair 捕获 FX 图后，converter 将 `tilelang_op.tilelang_add` FX 节点转换为 GE `AddCustom` 算子节点：

```python
@register_fx_node_ge_converter(torch.ops.tilelang_op.tilelang_add.default)
def convert_tilelang_op_tilelang_add(x: Tensor, y: Tensor, meta_outputs: TensorSpec = None):
    return torchair.ge.custom_op(
        "AddCustom",
        inputs={"x": x, "y": y},
        outputs=["z"],
    )
```

完整图模式调用链：

```
torch.compile(fullgraph=True) + torchair NPU backend
  → dynamo 捕获完整 FX 图（Meta key 提供形状推导）
  → torchair converter 生成 GE AddCustom 节点
  → GE 执行 AddCustom::Execute
  → Dispatcher(PrivateUse1 key) → tilelang_add_npu_impl → aclnnAdd
```

## 编译运行

- 安装 CANN 软件，通过[安装指导](../../../docs/build.md#2-安装软件包)正确安装 toolkit 和 ops 包，并正确配置环境变量

- 安装 PyTorch 及昇腾扩展（torch-npu、torchair）：
  参考 [Ascend Extension for PyTorch](https://gitcode.com/Ascend/pytorch)，完成 `torch`、`torch-npu`、`torchair` 的安装

- 安装前置依赖

  ```bash
  pip3 install expecttest
  ```

- 编译并运行样例

  在 `tilelang_add_csutom` 目录下执行：

  ```bash
  cd tilelang_add_kernel && mkdir -p build && cd build && cmake .. && make -j
  cd ../tilelang_add_ge_codegen && mkdir -p build && cd build && cmake .. && make -j
  cd ../../script && python3 tilelang_add_test.py
  ```

  屏幕上若显示如下内容则表示用例执行成功：

  ```
  Ran 1 tests in **s
  OK
  ```

## 生成产物

- `libtilelang_add_stub.so`：自定义算子共享库，加载后完成 `TORCH_LIBRARY` 注册
  路径：`${tilelang_add_csutom}/tilelang_add_kernel/build/libtilelang_add_stub.so`

- `libtilelang_add_ge_codegen.so`：GE 算子注册库
  路径：`${tilelang_add_csutom}/tilelang_add_ge_codegen/build/libtilelang_add_ge_codegen.so`

## 目录结构

```
tilelang_add_csutom
├── tilelang_add_kernel
│   └── tilelang_add_impl.cpp    // NPU 加法实现，注册 PrivateUse1 / Meta dispatch key
├── tilelang_add_ge_codegen
│   └── custom_op.cpp             // GE AddCustom 算子，通过 Dispatcher 调用 tilelang_op::tilelang_add
├── script
│   └── tilelang_add_test.py      // 测试脚本：torch.compile 图模式
└── README.md
```
