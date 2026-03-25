# ATC 自定义算子生成 OMC 完整设计方案（最终版）

## 1. 背景与目标

目标：让带自定义 Sinkable 算子的 AIR/ONNX 图在 ATC 编译阶段生成可被 OMC 正确消费的 `ModelTaskDef.task.kernel`，确保 OMC 产物正确。

## 2. 已冻结约束

1. 自定义 so 路径来自环境变量加载。
2. `PrepareExecute` 任一失败 => 编译直接失败（fail-fast）。
3. OMC 消费 `ModelTaskDef.task.kernel`，且 `args_size==0` 会被跳过。
4. `PrepareExecute` 必须先于 custom task 的完整 `kernel_def` 填充。
5. 调用粒度：**每节点一次**。
6. `SinkableOpExecutionContext` 内 kernel bin 采用 **addr+size**（不使用 `vector<uint8_t>`）。
7. `workspace_addr_` 取第一次 `MallocWorkSpace` 返回地址用于 args 拼装。
8. args 排布顺序：**output -> input -> workspace**。

---

## 3. 关键代码事实

- 当前 custom task 只填最小字段：`compiler/engines/custom_engine/custom_ops_kernel_builder.cc:52`
- Task 由 TaskGenerator 按节点调用 builder 生成：`compiler/graph/build/task_generator.cc:522`
- OMC 转换读取 `ModelTaskDef`：`base/common/helper/mobile_model_helper.cc:478`
- `args_size==0` 会被跳过：`base/common/helper/mobile_model_helper.cc:484`
- OMC 依赖 `kernel.context.args_format`：`base/common/helper/mobile_model_helper.cc:461`
- `SinkableExecuteOp::PrepareExecute` 接口：`inc/graph_metadef/external/graph/custom_op.h:41`
- `SinkableOpExecutionContext` 有标准布局约束：`inc/graph_metadef/external/exe_graph/runtime/sinkable_op_execution_context.h:176`

---

## 4. 核心设计

### 4.1 编译期调用时序（每节点一次）

在 `CustomOpsKernelBuilder::GenerateTask` 内按以下顺序执行：

1. 识别目标节点为 custom sinkable。
2. `CustomOpFactory::CreateCustomOp(op_type)` 创建实例。
3. 构造编译期 `SinkableOpExecutionContext`。
4. 调 `PrepareExecute(ctx)`。
5. 从 `ctx` 读取并校验：
   - `block_dim_`
   - `kernel_bin_addr_ + kernel_bin_size_`
   - `workspace_addr_`（首次）
6. 组装 `kernel_def`（含 args/stub/context.args_format 等）。
7. `args_size==0` 立即失败。
8. push task 到 `tasks`。

### 4.2 `SinkableOpExecutionContext` 变更

文件：`inc/graph_metadef/external/exe_graph/runtime/sinkable_op_execution_context.h`

新增成员：

- `uint32_t block_dim_{0};`
- `void *workspace_addr_{nullptr};`
- `const uint8_t *kernel_bin_addr_{nullptr};`
- `uint32_t kernel_bin_size_{0};`

新增接口（建议）：

- `graphStatus SetBlockDim(uint32_t block_dim);`
- `graphStatus SetKernelBin(const void *data, uint32_t size);`
- `void *GetWorkspaceAddr() const;`
- `uint32_t GetBlockDim() const;`
- `const uint8_t *GetKernelBinAddr() const;`
- `uint32_t GetKernelBinSize() const;`

`MallocWorkSpace` 行为补充：
- 第一次成功分配时写 `workspace_addr_`。
- 后续多次分配不覆盖 `workspace_addr_`（但仍进入内存管理列表）。

### 4.3 自定义算子侧约定

在 `PrepareExecute` 中：

1. `ctx->SetBlockDim(...)`
2. 读取 kernel 文件到可持续内存（建议成员缓冲区）
3. `ctx->SetKernelBin(buf, size)`
4. 按需 `ctx->MallocWorkSpace(...)`

### 4.4 生命周期与所有权

- `kernel_bin` 原始内存所有者：**自定义算子**。
- GE 在 `GenerateTask` 内读取后**立刻深拷贝**，不长期持有外部指针。
- 外部指针至少保证到本节点 `GenerateTask` 完成。

### 4.5 kernel_def 组包规则

在 `CustomOpsKernelBuilder::GenerateTask` 填充：

- `kernel_def.context.op_index = node_id`
- `kernel_def.block_dim = ctx.block_dim_`
- `kernel_def.stub_func = <node_name/约定符号>`
- `kernel_def.context.args_format = <与 args 排布一致>`
- `kernel_def.args / args_size`：按 8 字节对齐写入地址序列，顺序固定 **output -> input -> workspace**。

并做强校验：
- `args_size > 0`
- `kernel_bin_size_ > 0`（若本方案要求必填）
- `block_dim_ > 0`（若要求必填）

---

## 5. 时序图

```mermaid
sequenceDiagram
    participant TG as TaskGenerator
    participant CKB as CustomOpsKernelBuilder
    participant COF as CustomOpFactory
    participant OP as SinkableExecuteOp
    participant CTX as SinkableOpExecutionContext
    participant MTD as ModelTaskDef
    participant MMH as MobileModelHelper

    TG->>CKB: GenerateTask(node_i)
    CKB->>COF: CreateCustomOp(op_type)
    COF-->>CKB: custom_op

    CKB->>OP: PrepareExecute(CTX)
    OP->>CTX: SetBlockDim(...)
    OP->>CTX: SetKernelBin(addr,size)
    OP->>CTX: MallocWorkSpace(...)

    alt PrepareExecute failed
      CKB-->>TG: FAILED (fail-fast)
    else success
      CKB->>CKB: deep-copy kernel_bin
      CKB->>CKB: build kernel_def(args: out->in->ws)
      CKB->>MTD: append task
      CKB-->>TG: SUCCESS
    end

    TG->>MMH: ConvertTaskDef(ModelTaskDef)
    MMH->>MMH: consume kernel args/args_format
```

---

## 6. UT / ST 验证清单

### 6.1 UT

1. **每节点一次调用**：同 op type 两节点，`PrepareExecute` 调用计数=2。
2. **失败即失败**：任一节点失败，编译失败并可定位节点。
3. **context 字段传递**：`SetBlockDim/SetKernelBin/MallocWorkSpace` 值可被 builder 读取。
4. **workspace 首次地址规则**：多次 `MallocWorkSpace` 时取第一次地址。
5. **args 排布规则**：`kernel_def.args` 顺序为 output->input->workspace。
6. **零 args 防护**：`args_size==0` 立即失败。
7. **标准布局约束不破坏**：`static_assert` 继续成立。

### 6.2 ST

1. ONNX/AIR + 自定义 sinkable（多节点同 type 不同 shape）编译成功，OMC 可解析。
2. `PrepareExecute` 人为失败，ATC 立即失败。
3. 环境变量 custom so 路径正常/异常分支验证。
4. 回归验证：无 custom / 非 sinkable 模型不受影响。

---

## 7. 验收标准（DoD）

满足以下即通过：

- OMC 不再因 `args_size==0` 跳过 custom task。
- custom 节点 `kernel_def` 关键字段完整可用。
- 每节点 `PrepareExecute` 可追踪。
- 失败路径明确、可定位节点。
- 非目标场景零回归。
