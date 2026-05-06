# Third Class Where Custom Sample

本 sample 演示三类自定义算子在 `EagerExecuteOp` 动态执行场景中的基本写法。

`WhereLikeCustom` 输入 `bool[N]`，输出 `int64[true_count, 1]`。编译期只能得到输出上界 `[N, 1]`，实际 `true_count` 由 device kernel 执行后写回 shape buffer。

关键代码点：

- `ge/infershape.cpp` 使用 `IMPL_OP(WhereLikeCustom).OutputShapeDependOnCompute({0})` 标记第 0 个输出依赖计算结果。
- `ge/custom_op.cpp` 只继承 `EagerExecuteOp` 和 `CompilableOp`，总动态图在线编译场景不走 `PortableOp` 的 `Serialize/Deserialize`。
- `ge/custom_op.cpp` 使用 `ctx->MallocOutputTensorByMaxShape(0, max_shape, format, DT_INT64)` 按最大 shape 预分配输出。
- `ge/custom_op.cpp` 使用 `ctx->GetOutputShapeWriteBuffer(0)` 获取输出 shape 写回 buffer，并作为 kernel 入参下发。
- `ge/where_like_custom_kernel.asc` 写 `shape[0] = (1ULL << 31U) | 2U`、`shape[1] = true_count`、`shape[2] = 1U`，表示实际输出 shape 为 `[true_count, 1]`。

运行方式：

```bash
source ${ASCEND_HOME_PATH}/set_env.sh
cd examples/custom_op/third_class_where_custom
bash run.sh
```

执行链路：

1. CMake 构建 `libcust_opapi.so`、`third_class_where_graph_build`、`third_class_where_model_exec`。
2. `third_class_where_graph_build` 生成 `output/single_where_like.air`。
3. `atc` 把 AIR 转成 `output/single_where_like.om`。
4. `third_class_where_model_exec` 输入 `[true, false, true, false, true, false, false, true]`，期望实际输出 shape 为 `[4, 1]`，输出数据为 `0 2 4 7`。
