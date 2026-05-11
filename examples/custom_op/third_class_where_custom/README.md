# Third Class Where Custom Sample

本 sample 演示三类自定义算子在 `EagerExecuteOp` 动态执行场景中的基本写法，以及非离线模型场景下直接 `Session::RunGraph` 走 hybrid/RT2 执行链路。

`WhereLikeCustom` 输入 `bool[N]`，输出 `int64[true_count, 1]`。编译期只能得到输出上界 `[N, 1]`，实际 `true_count` 由 device kernel 执行后写回 shape buffer。

关键代码点：

- `ge/infershape.cpp` 使用 `IMPL_OP(WhereLikeCustom).OutputShapeDependOnCompute({0})` 标记第 0 个输出依赖计算结果。
- `ge/custom_op.cpp` 只继承 `EagerExecuteOp` 和 `CompilableOp`，总动态图在线编译场景不走 `PortableOp` 的 `Serialize/Deserialize`。
- `ge/custom_op.cpp` 使用 `ctx->MallocOutputTensor(0, max_shape, format, DT_INT64)` 按最大 shape 预分配输出。
- `ge/custom_op.cpp` 使用第一次 `ctx->MallocWorkSpace(26 * sizeof(uint64_t))` 申请 shape buffer，并作为 kernel 入参下发；该槽位数需与 `runtime/v2/engine/custom/kernel/custom_op_kernel.cc` 中的三类 CustomOp 协议保持一致。
- `ge/where_like_custom_kernel.asc` 写 `shape[0] = (1ULL << 31U) | 2U`、`shape[1] = true_count`、`shape[2] = 1U`，表示实际输出 shape 为 `[true_count, 1]`。
- `session_run/main.cc` 在进程内构图后直接 `GEInitialize + Session::AddGraph + Session::RunGraph`，不经过 `AIR -> ATC -> OM -> aclmdlExecute` 的离线模型链路。
- `session_run/main.cc` 将 `Data` 和 `WhereLikeCustom` 的图描述 shape 设为 `-1` 未知维，保证整图被识别为 `unknown graph`，从而进入带 shape update 后处理的 hybrid/RT2 执行链路。

运行方式：

```bash
source ${ASCEND_HOME_PATH}/set_env.sh
cd examples/custom_op/third_class_where_custom
bash run.sh
```

执行链路：

1. CMake 构建 `libcust_opapi.so` 和 `third_class_where_session_run`。
2. 设置 `ASCEND_CUSTOM_OPP_PATH` 指向当前 sample 的 `output/`，让 GE 在运行时能找到自定义算子交付件和 kernel 源文件。
3. `third_class_where_session_run` 在进程内构图并直接调用 `Session::RunGraph`。
4. `WhereLikeCustom::Compile()` 在线编译 `where_like_custom_kernel.asc`，随后 `WhereLikeCustom::Execute()` 申请最大输出、第一次 workspace 申请 shape buffer、执行 kernel。
5. 输入 `[true, false, true, false, true, false, false, true]`，期望实际输出 shape 为 `[4, 1]`，输出数据为 `0 2 4 7`。
