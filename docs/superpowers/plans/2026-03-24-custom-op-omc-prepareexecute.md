# ATC 自定义 Sinkable 算子 OMC Task 生成 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 让 ATC 在编译期对每个自定义 Sinkable 节点执行 `PrepareExecute`，并产出可被 OMC 正确消费的 `ModelTaskDef.task.kernel`（避免 `args_size==0` 被跳过）。

**Architecture:** 在 `CustomOpsKernelBuilder::GenerateTask` 内引入编译期 `SinkableOpExecutionContext` 构建、`CustomOpFactory::CreateCustomOp`、`PrepareExecute` 调用与 fail-fast 校验；随后基于 `RunContext + OpDesc offset` 组包 `kernel.args`（output->input->workspace）并同步 `context.args_format`。同时扩展 `SinkableOpExecutionContext` 提供 `block_dim/kernel_bin/workspace_addr` 承载能力，GE 侧仅短期读取并深拷贝外部 kernel bin。

**Tech Stack:** C++17, GE Compiler (`custom_engine`), graph_metadef runtime context, GTest（`ut_libge_multiparts_utest`、`ut_exe_graph`）。

---

## Scope Check

本次仅覆盖一个子系统：**ATC 编译期 custom task 生成链路**（context 扩展 + builder 组包 + UT + 定向 ST 验证）。不拆分成多份计划。

---

## 文件结构与职责（先锁定边界）

- Modify: `inc/graph_metadef/external/exe_graph/runtime/sinkable_op_execution_context.h`
  - 增加 `block_dim_ / workspace_addr_ / kernel_bin_addr_ / kernel_bin_size_` 成员与 getter/setter 接口。
- Modify: `graph_metadef/exe_graph/runtime/sinkable_op_execution_context.cc`
  - 实现 setter/getter；在 `MallocWorkSpace` 首次分配成功后写入 `workspace_addr_`。
- Modify: `compiler/engines/custom_engine/custom_ops_kernel_builder.cc`
  - 引入编译期 `PrepareExecute` 调用、fail-fast、`kernel_def` 完整填充、args/args_format 组包。
- Modify: `compiler/engines/custom_engine/custom_ops_kernel_builder.h`
  - 增加仅服务当前文件的私有 helper 声明（避免把复杂逻辑塞进单函数）。
- Create: `tests/graph_metadef/ut/exe_graph/sinkable_op_execution_context_unittest.cc`
  - 覆盖 context 新增接口与“workspace 首次地址”规则。
  - 说明：`tests/graph_metadef/ut/exe_graph/CMakeLists.txt` 通过 `file(GLOB_RECURSE ... *.cc)` 自动收录，无需手工注册。
- Create: `tests/ge/ut/ge/common/ge_custom_ops_kernel_builder_unittest.cc`
  - 覆盖 builder 编译期调用/失败路径/args 排布/args_size 防护。
  - 说明：该文件为新建 UT 文件，需在 `tests/ge/ut/ge/CMakeLists.txt` 注册后参与 `ut_libge_multiparts_utest`。
- Modify: `tests/ge/ut/ge/CMakeLists.txt`
  - 将 `common/ge_custom_ops_kernel_builder_unittest.cc` 加入 `MULTI_PARTS_TEST_FILES`。
- Modify: `tests/ge/st/testcase/test_ge_ir_build.cc`
  - 补充/复用定向 ST case：覆盖 `ASCEND_CUSTOM_OPP_PATH` 正常/异常分支，以及 `PrepareExecute` 失败的编译 fail-fast 场景（支持 gtest_filter 定向执行）。

参考设计文档：`docs/superpower/spc/custom-op-omc-prepareexecute/design.md`

---

### Task 1: 扩展 SinkableOpExecutionContext 数据面

**Files:**
- Modify: `inc/graph_metadef/external/exe_graph/runtime/sinkable_op_execution_context.h`
- Modify: `graph_metadef/exe_graph/runtime/sinkable_op_execution_context.cc`
- Test: `tests/graph_metadef/ut/exe_graph/sinkable_op_execution_context_unittest.cc`

- [ ] **Step 1: 先写失败 UT（接口 + 首次 workspace 地址规则）**

```cpp
TEST_F(SinkableOpExecutionContextUT, SetBlockDimAndKernelBinAndWorkspaceAddr) {
  auto context = holder_.GetContext<SinkableOpExecutionContext>();
  ASSERT_NE(context, nullptr);

  EXPECT_EQ(context->SetBlockDim(8U), ge::GRAPH_SUCCESS);
  EXPECT_EQ(context->GetBlockDim(), 8U);

  const uint8_t bin[] = {0x11, 0x22, 0x33};
  EXPECT_EQ(context->SetKernelBin(bin, sizeof(bin)), ge::GRAPH_SUCCESS);
  EXPECT_EQ(context->GetKernelBinAddr(), bin);
  EXPECT_EQ(context->GetKernelBinSize(), sizeof(bin));

  auto first = context->MallocWorkSpace(64U);
  auto second = context->MallocWorkSpace(128U);
  ASSERT_NE(first, nullptr);
  ASSERT_NE(second, nullptr);
  EXPECT_EQ(context->GetWorkspaceAddr(), first); // 只记录首次
}
```

- [ ] **Step 2: 运行测试验证失败**

Run: `bash tests/run_test.sh --ut=rt`
Expected: FAIL（缺少 `SetBlockDim/SetKernelBin/GetWorkspaceAddr` 等符号，或行为断言失败）。

- [ ] **Step 3: 最小实现通过测试**

```cpp
// sinkable_op_execution_context.h
private:
  uint32_t block_dim_{0};
  void *workspace_addr_{nullptr};
  const uint8_t *kernel_bin_addr_{nullptr};
  uint32_t kernel_bin_size_{0};

public:
  ge::graphStatus SetBlockDim(uint32_t block_dim);
  ge::graphStatus SetKernelBin(const void *data, uint32_t size);
  void *GetWorkspaceAddr() const;
  uint32_t GetBlockDim() const;
  const uint8_t *GetKernelBinAddr() const;
  uint32_t GetKernelBinSize() const;
```

```cpp
// sinkable_op_execution_context.cc
void *SinkableOpExecutionContext::MallocWorkSpace(size_t size) {
  ...
  auto p = allocator->Malloc("custom op malloc", size);
  GE_ASSERT_NOTNULL(p);
  if (workspace_addr_ == nullptr) {
    workspace_addr_ = p;
  }
  (void)memory_vec->emplace_back(p);
  return p;
}

ge::graphStatus SinkableOpExecutionContext::SetKernelBin(const void *data, uint32_t size) {
  GE_ASSERT_NOTNULL(data);
  GE_ASSERT_TRUE(size > 0U, "kernel bin size must be > 0");
  kernel_bin_addr_ = reinterpret_cast<const uint8_t *>(data);
  kernel_bin_size_ = size;
  return ge::GRAPH_SUCCESS;
}
```

- [ ] **Step 4: 重新运行测试验证通过**

Run: `bash tests/run_test.sh --ut=rt`
Expected: PASS（新增 UT 通过，`static_assert(std::is_standard_layout<...>)` 仍成立）。

- [ ] **Step 5: Commit**

```bash
git add inc/graph_metadef/external/exe_graph/runtime/sinkable_op_execution_context.h \
        graph_metadef/exe_graph/runtime/sinkable_op_execution_context.cc \
        tests/graph_metadef/ut/exe_graph/sinkable_op_execution_context_unittest.cc
git commit -m "feat: extend sinkable context for compile-time custom task preparation"
```

---

### Task 2: 在 CustomOpsKernelBuilder 接入编译期 PrepareExecute（每节点一次）

**Files:**
- Modify: `compiler/engines/custom_engine/custom_ops_kernel_builder.h`
- Modify: `compiler/engines/custom_engine/custom_ops_kernel_builder.cc`
- Reference: `inc/graph_metadef/common/opskernel/ops_kernel_info_types.h`
- Reference: `inc/graph_metadef/graph/op_desc.h`
- Reference: `inc/graph_metadef/graph/custom_op_factory.h`

- [ ] **Step 1: 先写失败 UT（调用路径 + fail-fast）**

```cpp
class TestSinkableOp : public ge::SinkableExecuteOp {
 public:
  static inline int prepare_count = 0;
  static inline ge::graphStatus prepare_ret = ge::GRAPH_SUCCESS;
  ge::graphStatus PrepareExecute(gert::SinkableOpExecutionContext *ctx) override {
    ++prepare_count;
    if (prepare_ret != ge::GRAPH_SUCCESS) return prepare_ret;
    (void)ctx->SetBlockDim(16U);
    static const uint8_t kBin[] = {0xAA, 0xBB};
    (void)ctx->SetKernelBin(kBin, sizeof(kBin));
    (void)ctx->MallocWorkSpace(64U);
    return ge::GRAPH_SUCCESS;
  }
  ge::graphStatus Execute(gert::EagerOpExecutionContext *) override { return ge::GRAPH_SUCCESS; }
};
```

```cpp
TEST_F(CustomOpsKernelBuilderUT, PrepareExecuteFailShouldFailFast) {
  TestSinkableOp::prepare_ret = ge::GRAPH_FAILED;
  EXPECT_EQ(builder_.GenerateTask(*node_, run_context_, tasks_), ge::FAILED);
}
```

- [ ] **Step 2: 运行测试验证失败**

Run: `bash tests/run_test.sh --ut=ge_common`
Expected: FAIL（当前 builder 未调用 `PrepareExecute`，断言不满足）。

- [ ] **Step 3: 最小实现（调用 + fail-fast + 每节点一次）**

```cpp
Status CustomOpsKernelBuilder::GenerateTask(const Node &node, RunContext &context,
                                            std::vector<domi::TaskDef> &tasks) {
  auto op_desc = node.GetOpDesc();
  GE_ASSERT_NOTNULL(op_desc);

  auto custom_op = ge::CustomOpFactory::CreateCustomOp(op_desc->GetType().c_str());
  GE_ASSERT_NOTNULL(custom_op);

  auto holder = BuildSinkableContext(node, context); // helper: 组 input/output tensor + allocator/stream + outputs
  auto *sink_ctx = reinterpret_cast<gert::SinkableOpExecutionContext *>(holder.context_);
  GE_ASSERT_NOTNULL(sink_ctx);

  GE_ASSERT_SUCCESS(custom_op->PrepareExecute(sink_ctx)); // fail-fast
  ...
}
```

- [ ] **Step 4: 重新运行测试验证通过**

Run: `bash tests/run_test.sh --ut=ge_common`
Expected: PASS（`prepare_count` 与节点数量一致，失败路径返回 FAILED）。

- [ ] **Step 5: Commit**

```bash
git add compiler/engines/custom_engine/custom_ops_kernel_builder.h \
        compiler/engines/custom_engine/custom_ops_kernel_builder.cc \
        tests/ge/ut/ge/common/ge_custom_ops_kernel_builder_unittest.cc \
        tests/ge/ut/ge/CMakeLists.txt
git commit -m "feat: call custom PrepareExecute per node during custom task generation"
```

---

### Task 3: 完整填充 kernel_def（args + args_format + block_dim + 校验）

**Files:**
- Modify: `compiler/engines/custom_engine/custom_ops_kernel_builder.cc`
- Reference: `inc/graph_metadef/external/graph/utils/args_format_desc_utils.h`
- Reference: `compiler/engines/hccl_engine/hcom_graph_adaptor/proto/task.proto`

- [ ] **Step 1: 先写失败 UT（args 顺序/args_size 防护/block_dim+kernel_bin 必填）**

```cpp
TEST_F(CustomOpsKernelBuilderUT, KernelArgsShouldBeOutputInputWorkspaceOrder) {
  ASSERT_EQ(builder_.GenerateTask(*node_, run_context_, tasks_), ge::SUCCESS);
  const auto &kernel = tasks_.back().kernel();
  ASSERT_GT(kernel.args_size(), 0U);

  std::vector<uint64_t> args(kernel.args_size() / sizeof(uint64_t));
  memcpy_s(args.data(), kernel.args_size(), kernel.args().data(), kernel.args_size());

  EXPECT_EQ(args[0], expected_output_addr_0);
  EXPECT_EQ(args[1], expected_input_addr_0);
  EXPECT_EQ(args.back(), expected_workspace_addr_0);
  EXPECT_FALSE(kernel.context().args_format().empty());
}

TEST_F(CustomOpsKernelBuilderUT, ZeroArgsShouldReturnFailed) {
  // 构造无 input/output/workspace 地址的场景
  EXPECT_EQ(builder_.GenerateTask(*empty_addr_node_, run_context_, tasks_), ge::FAILED);
}

TEST_F(CustomOpsKernelBuilderUT, MissingBlockDimShouldReturnFailed) {
  TestSinkableOp::skip_set_block_dim = true;
  EXPECT_EQ(builder_.GenerateTask(*node_, run_context_, tasks_), ge::FAILED);
}

TEST_F(CustomOpsKernelBuilderUT, MissingKernelBinShouldReturnFailed) {
  TestSinkableOp::skip_set_kernel_bin = true;
  EXPECT_EQ(builder_.GenerateTask(*node_, run_context_, tasks_), ge::FAILED);
}
```

- [ ] **Step 2: 运行测试验证失败**

Run: `bash tests/run_test.sh --ut=ge_common`
Expected: FAIL（当前 `kernel_def` 未填充完整）。

- [ ] **Step 3: 最小实现（字段填充 + 强校验）**

```cpp
// 1) 地址收集：output -> input -> workspace
std::vector<uint64_t> io_addrs;
AppendOutputAddrs(op_desc, context, io_addrs);
AppendInputAddrs(op_desc, context, io_addrs);
AppendWorkspaceAddrs(op_desc, context, sink_ctx, io_addrs); // 首次 workspace 从 sink_ctx->GetWorkspaceAddr()

// 2) args + args_size
GE_ASSERT_TRUE(!io_addrs.empty(), "custom kernel args must not be empty");
kernel_def->set_args(reinterpret_cast<const void *>(io_addrs.data()), io_addrs.size() * sizeof(uint64_t));
kernel_def->set_args_size(static_cast<uint32_t>(io_addrs.size() * sizeof(uint64_t)));

// 3) args_format
std::vector<ge::ArgDesc> arg_descs;
for (size_t i = 0; i < op_desc->GetOutputsSize(); ++i) ge::ArgsFormatDescUtils::Append(arg_descs, ge::AddrType::OUTPUT, i);
for (size_t i = 0; i < op_desc->GetInputsSize(); ++i)  ge::ArgsFormatDescUtils::Append(arg_descs, ge::AddrType::INPUT, i);
for (size_t i = 0; i < workspace_cnt; ++i)             ge::ArgsFormatDescUtils::Append(arg_descs, ge::AddrType::WORKSPACE, i);
kernel_def->mutable_context()->set_args_format(ge::ArgsFormatDescUtils::Serialize(arg_descs));

// 4) 其他字段 + 强校验（本方案视 block_dim/kernel_bin 为必填）
kernel_def->set_block_dim(sink_ctx->GetBlockDim());
kernel_def->set_stub_func(node.GetName());
kernel_def->mutable_context()->set_op_index(op_desc->GetId());
GE_ASSERT_TRUE(kernel_def->args_size() > 0U, "args_size must be > 0");
GE_ASSERT_TRUE(sink_ctx->GetBlockDim() > 0U, "block_dim must be > 0");
GE_ASSERT_TRUE(sink_ctx->GetKernelBinAddr() != nullptr, "kernel_bin addr must not be null");
GE_ASSERT_TRUE(sink_ctx->GetKernelBinSize() > 0U, "kernel_bin size must be > 0");
```

- [ ] **Step 4: 重新运行测试验证通过**

Run: `bash tests/run_test.sh --ut=ge_common`
Expected: PASS（args 顺序正确、`args_size > 0`、`context.args_format` 非空）。

- [ ] **Step 5: Commit**

```bash
git add compiler/engines/custom_engine/custom_ops_kernel_builder.cc \
        tests/ge/ut/ge/common/ge_custom_ops_kernel_builder_unittest.cc
git commit -m "feat: populate custom kernel_def args and args_format for OMC consumption"
```

---

### Task 4: 增强 builder 单测覆盖（每节点一次 + 失败定位 + 回归边界）

**Files:**
- Test: `tests/ge/ut/ge/common/ge_custom_ops_kernel_builder_unittest.cc`
- Modify: `tests/ge/ut/ge/CMakeLists.txt`

- [ ] **Step 1: 增加失败优先测试集合**

```cpp
TEST_F(CustomOpsKernelBuilderUT, PrepareExecuteShouldBeCalledPerNode) {
  // 同 op type 两节点
  EXPECT_EQ(builder_.GenerateTask(*node_a_, run_context_, tasks_), ge::SUCCESS);
  EXPECT_EQ(builder_.GenerateTask(*node_b_, run_context_, tasks_), ge::SUCCESS);
  EXPECT_EQ(TestSinkableOp::prepare_count, 2);
}

TEST_F(CustomOpsKernelBuilderUT, PrepareExecuteFailureStopsCompilation) {
  TestSinkableOp::prepare_ret = ge::GRAPH_FAILED;
  EXPECT_EQ(builder_.GenerateTask(*node_a_, run_context_, tasks_), ge::FAILED);
  EXPECT_TRUE(tasks_.empty());
}
```

- [ ] **Step 2: 运行测试验证失败**

Run: `bash tests/run_test.sh --ut=ge_common`
Expected: FAIL（直到全部边界条件覆盖并实现完成）。

- [ ] **Step 3: 修正测试构造与断言（不改需求语义，覆盖失败可定位）**

```cpp
// 测试基座统一初始化
run_context_.dataMemBase = data_mem_.data();
run_context_.dataMemSize = data_mem_.size();
run_context_.weightMemBase = weight_mem_.data();
run_context_.weightMemSize = weight_mem_.size();

op_desc_->SetInputOffset({64});
op_desc_->SetOutputOffset({128});
op_desc_->SetWorkspace({192});
op_desc_->SetWorkspaceBytes({64});

// 失败定位：校验错误日志/错误信息包含 node name 或 op type
EXPECT_THAT(GetLastErrorMessage(), testing::HasSubstr(node_a_->GetName()));
EXPECT_THAT(GetLastErrorMessage(), testing::HasSubstr(op_desc_->GetType()));
```

- [ ] **Step 4: 重新运行测试验证通过**

Run: `bash tests/run_test.sh --ut=ge_common`
Expected: PASS（新增 custom builder 用例稳定通过）。

- [ ] **Step 5: Commit**

```bash
git add tests/ge/ut/ge/common/ge_custom_ops_kernel_builder_unittest.cc \
        tests/ge/ut/ge/CMakeLists.txt
git commit -m "test: cover custom builder per-node PrepareExecute and fail-fast behavior"
```

---

### Task 5: 端到端验证与回归门禁

**Files:**
- Verify: `docs/superpower/spc/custom-op-omc-prepareexecute/design.md`
- Verify: 当前变更文件全集
- Verify/Modify(if needed): `tests/ge/st/testcase/test_ge_ir_build.cc`

- [ ] **Step 1: 执行 UT 回归（RT + GE Common）**

Run:
- `bash tests/run_test.sh --ut=rt`
- `bash tests/run_test.sh --ut=ge_common`

Expected: PASS；无新增 crash/内存错误。

- [ ] **Step 2: 执行定向 ST 验证（按场景给出可复现实例）**

Run:
- 全量 ge common st：`bash tests/run_test.sh --st=ge_common`
- 定向 custom so 路径异常分支（已有用例）：
  - `./build_st/tests/ge/st/testcase/graph_engine_test --gtest_filter=GeIrBuildTest.ir_build_so_in_om_multi_customize_priroity`
- 定向 runtime2 custom ops 回归：
  - `./build_st/tests/ge/st/testcase/fast_runtime_v2/st_fast_runtime2_test --gtest_filter=*custom*`
- 必做：PrepareExecute 失败分支 ST（需新增或明确复用现有 case 名称并可定向执行）：
  - `./build_st/tests/ge/st/testcase/graph_engine_test --gtest_filter=*PrepareExecute*Fail*`

Expected:
- `ASCEND_CUSTOM_OPP_PATH` 异常路径分支返回预期失败；
- custom runtime2 场景可执行且无异常跳过；
- PrepareExecute 失败时编译阶段 fail-fast（返回失败且可定位节点）。

- [ ] **Step 3: 核对关键验收点（DoD，逐条留证据）**

```text
1) custom task 的 kernel.args_size > 0（UT 断言 + 日志/模型检查证据）
2) kernel.context.args_format 与 output->input->workspace 排布一致（UT 断言）
3) PrepareExecute 任一失败时编译失败（UT + 定向 ST）
4) block_dim > 0 且 kernel_bin_addr/size 有效（UT 断言）
5) 非 custom / 非 sinkable 图无行为回归（ge_common st）
6) 失败可定位到节点（错误信息包含 node name/op type）
```

- [ ] **Step 4: 生成最终变更说明（供 CR 使用）**

```text
- 变更面：context 接口扩展 + custom builder 组包 + 定向 ST 校验点
- 风险面：仅 RT_MODEL_TASK_CUSTOM_KERNEL 分支
- 回归面：ge_common + rt + ge_common st + 定向 gtest_filter 场景
```

- [ ] **Step 5: Commit（若 Task 5 引入额外脚本/断言变更）**

```bash
git add <仅本任务新增或修订文件>
git commit -m "chore: finalize validation for custom sinkable OMC task generation"
```

---

## 执行规范（强制）

- 全程按 **@superpowers:test-driven-development**：先失败测试，再最小实现，再通过测试。
- 对“完成”声明前执行 **@superpowers:verification-before-completion**。
- 每个 Task 完成立即提交，避免大批量混改。
- 严格 YAGNI：不引入本需求外的抽象与兼容层。
