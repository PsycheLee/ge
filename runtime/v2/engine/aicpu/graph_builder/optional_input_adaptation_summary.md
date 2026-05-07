# OptionalInput 适配总结

## 背景

这次适配的核心问题是：AICPU 算子存在 OptionalInput 时，lowering 阶段拿到的 `input_addrs` 是按实际 fed 输入压紧后的地址数组；但 AICPU runtime 更新 `io_addr` 时，要求按算子完整输入槽位写入地址。若中间 OptionalInput 缺失，后续输入地址会左移，导致 runtime 看到的输入位次错误。

同时，输出地址分配和 ref/inplace 复用逻辑依赖的又是实际 fed 输入顺序，不能直接改成带 `nullptr` 占位的全槽位数组。

因此这次适配把 `input_addrs` 的两种语义拆开处理：

- runtime `io_addr` 更新：需要完整槽位语义，缺失 OptionalInput 需要补 `nullptr`
- 输出复用/内存分配：需要 fed 输入语义，不能被 `nullptr` 占位打乱

## 适配函数与适配点

### 1. `ExpandAicpuOptionalInputAddrs`

文件：`ge/runtime/v2/engine/aicpu/graph_builder/bg_launch.cc`

适配点：

- 新增 builder helper `ExpandAicpuOptionalInputAddrs`
- 输入为压紧后的 `input_addrs`
- 输出为按 `GetAllInputsSize()` 对齐的地址数组
- 缺失的 OptionalInput 槽位补 `nullptr`

适配原因：

- 给 runtime 侧更新 `io_addr` 时，需要完整输入位次，而不是 fed 顺序

### 2. `ExpandAicpuOptionalInputAddrs` runtime kernel

文件：`ge/runtime/v2/engine/aicpu/kernel/aicpu_launch_kernel.cc`

适配点：

- 新增同名 runtime kernel
- 根据 `ComputeNodeInfo` 的输入 instance 信息判断某个输入槽位是否实际存在实例
- 对缺失实例的槽位输出 `nullptr`
- 以 `context->GetOutputNum()` 作为总槽位数，而不是仅依赖 `GetIrInputsNum()`

适配原因：

- `GetIrInputsNum()` 与 `GetAllInputsSize()` 可能不一致
- builder 侧已经按完整输入槽位创建输出，因此 runtime 侧必须以输出数为准

### 3. `UpdateOutputShapeAndAddr`

文件：`ge/runtime/v2/engine/aicpu/converter/aicpu_node_converter.cc`

适配点：

- 保持 `GetOutputShapeAndAddr` 仍使用原始 `lower_input.input_addrs`
- 在 `node->GetOpDescBarePtr()->GetOpKernelLibName() == ge::kEngineNameAiCpu` 时，才在 `UpdateAicpuIoAddr` 之前调用 `ExpandAicpuOptionalInputAddrs`
- 给扩展节点和 `update_holder` 之间补执行依赖

适配原因：

- `GetOutputShapeAndAddr` 后续会进入输出地址分配和 ref 复用逻辑，这里依赖 fed 输入顺序，不能过早扩展
- `UpdateAicpuIoAddr` 是真正把输入地址写入 runtime 参数区的地方，必须看到完整槽位
- 扩展节点先产出地址 holder，再由 `UpdateAicpuIoAddr` 消费，因此需要显式依赖

### 4. `LoweringAiCpuCCNode`

文件：`ge/runtime/v2/engine/aicpu/converter/aicpu_node_converter.cc`

适配点：

- `io_num` 按 `GetAllInputsSize() + GetAllOutDataAnchorsSize()` 计算

适配原因：

- CC AICPU 参数区中的输入输出总数应基于完整输入槽位计算，OptionalInput 也要占位

### 5. `LoweringHostAiCpuNode`

文件：`ge/runtime/v2/engine/aicpu/converter/aicpu_node_converter.cc`

适配点：

- `io_num` 同样改成 `GetAllInputsSize() + GetAllOutDataAnchorsSize()`
- 不再在这里提前扩展 `lower_input.input_addrs`
- 保持传给 `AicpuHostCompute` 的 `input_addrs` 仍为原始 fed 顺序

适配原因：

- Host AICPU 同样需要完整 `io_num`
- 但如果在 `LoweringHostAiCpuNode` 过早扩展，会影响 `AllocHostCpuOutputsMemory` 的输出复用分配

### 6. `AicpuHostCompute`

文件：`ge/runtime/v2/engine/aicpu/graph_builder/bg_launch.cc`

适配点：

- 先使用原始 `io_info.input_addrs` 调用 `AllocHostCpuOutputsMemory`
- 输出地址分配完成后，再局部构造 `compute_io_info.input_addrs = ExpandAicpuOptionalInputAddrs(...)`
- 扩展后的地址只用于后续 `AicpuHostExecFuncProcess` / `AicpuHostComputeByCpuKernel`
- 扩展节点与 `compute_holder` 之间补执行依赖

适配原因：

- Host 路径也需要完整槽位地址供执行阶段写 `io_addr`
- 但输出分配和复用阶段仍必须依赖 fed 顺序地址
- 因此扩展时机必须下沉到输出地址分配之后

## 为什么 `GetOutputShapeAndAddr` 不做 OptionalInput 扩展

文件：`ge/runtime/v2/engine/aicpu/converter/aicpu_callback.cc`

结论：这里不应该直接扩展 `lower_input.input_addrs`。

原因如下：

- `GetOutputShapeAndAddr` 普通分支最终会调用 `AllocOutputMemory`
- `AllocOutputMemory` 的 `input_addrs` 语义是“实际 fed 输入地址表”
- 输出 ref 输入时，会直接根据 ref 映射去索引 `input_addrs`

对应实现：

- `ge/runtime/v2/graph_builder/bg_memory.cc` 中 `GetNodeInputName2InputIndex`
- 当存在 unfed OptionalInput 时，会把 meta input index 压缩映射为 fed index
- `GetNodeRefMap` 最终拿到的是 output -> fed input index 的映射
- `AllocOutputMemory` 再据此复用 `input_addrs[ref_input_index]`

如果这里改成全槽位扩展数组，ref 输出就可能复用到错误的输入地址。

## 复用分配语义

### 1. device 侧输出分配

文件：`ge/runtime/v2/graph_builder/bg_memory.cc`

语义：

- 若输出 ref 输入，则直接复用对应输入地址
- 若输出 ref 变量，则复用变量地址
- 否则新分配内存

结论：

- 这里的 `input_addrs` 必须保持 fed 顺序
- 不能使用带 OptionalInput `nullptr` 占位的扩展数组

### 2. host 侧输出分配

文件：`ge/runtime/v2/engine/aicpu/graph_builder/bg_launch.cc`

语义：

- `AllocHostCpuOutputsMemory` 与 device 侧一致，也支持输出 ref 输入复用
- 小 shape host node 的独立分支也基于 `ref_input_index` 从 `io_info.input_addrs` 取地址

结论：

- 这里同样必须使用原始 fed 顺序输入地址
- 这也是 Host 路径把扩展时机下沉到 `AicpuHostCompute` 内部的根本原因

## 依赖关系适配

### 1. CC 路径

文件：`ge/runtime/v2/engine/aicpu/converter/aicpu_node_converter.cc`

适配点：

- `expanded_input_addrs_holder -> update_holder`

原因：

- `UpdateAicpuIoAddr` 必须等待扩展后的地址生成完成

### 2. Host 路径

文件：`ge/runtime/v2/engine/aicpu/graph_builder/bg_launch.cc`

适配点：

- `expanded_input_addrs_holder -> compute_holder`

原因：

- Host compute 执行阶段会消费扩展后的完整输入地址表

说明：

- `ValueHolder::AddDependency` 是节点级依赖，不需要对同一扩展节点的所有输出逐个重复建依赖

## 测试覆盖

### 1. runtime helper UT

文件：`ge/tests/ge/ut/ge/runtime/fast_v2/engine/aicpu/aicpu_kernel_launch_unittest.cc`

覆盖点：

- 中间 OptionalInput 缺失但后续输入仍需保持位次
- `GetAllInputsSize()` 大于 `GetIrInputsNum()` 时，按总槽位补 `nullptr`

### 2. converter UT

文件：`ge/tests/ge/ut/ge/runtime/fast_v2/engine/aicpu/aicpu_node_converter_unittest.cc`

覆盖点：

- CC lowering 图中插入 `ExpandAicpuOptionalInputAddrs`

## 最终结论

这次 OptionalInput 适配最终建立了一个清晰边界：

- 需要更新 runtime `io_addr` 的路径，使用扩展后的完整槽位地址表
- 需要做输出地址分配、ref 复用、inplace 复用的路径，继续使用原始 fed 顺序地址表

其中最关键的落点是：

- CC 路径在 `UpdateAicpuIoAddr` 前扩展
- Host 路径在 `AllocHostCpuOutputsMemory` 之后、真正 compute 之前扩展
- `GetOutputShapeAndAddr` / `AllocOutputMemory` / `AllocHostCpuOutputsMemory` 都不应过早扩展