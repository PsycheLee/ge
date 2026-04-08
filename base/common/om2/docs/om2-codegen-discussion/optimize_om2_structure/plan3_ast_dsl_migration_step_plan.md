# OM2 Codegen 第二步：Plan3 AST/DSL 迁移实施计划

## Summary

本文档是 `plan3_ast_dsl_migration_proposal.md` 的落地计划。

本计划只按较粗粒度拆分阶段，不再细化到子步骤。每个 phase 都应做到：

- 边界清晰，不跨 phase 偷做后续工作
- 优先复用现有 UT / golden
- 每个 phase 结束时，都有明确的可验证产物

整体约束保持不变：

- 保持 `om2_codegen` 外部接口不变
- 保持 `ProgramGenerator` 为唯一 codegen 主入口
- 保持 `Om2Document + TaskCodeHandler` 为唯一语义来源
- 第二步只重构 render 层，不回头重做 semantic 层

---

## Phase 1：AST 基础设施落地

### 目标

把当前只有 `RawCodeStmt` 的 AST 基础设施补成可用的结构 AST / 表达式 AST / DSL / stable-part / emitter 体系。

### 范围

- 扩展 `ast_nodes`
- 新增 `ast_build_context`
- 扩展 `CppEmitter`
- 新增 stable-part provider
- 建立 AST/DSL/emitter 对应 UT

### 主要改动文件

- `base/common/om2/codegen/ast/ast_nodes.h`
- `base/common/om2/codegen/ast/ast_nodes.cc`
- 新增 `base/common/om2/codegen/ast/ast_build_context.h`
- 新增 `base/common/om2/codegen/ast/ast_build_context.cc`
- `base/common/om2/codegen/emitter/code_emitter.h`
- `base/common/om2/codegen/emitter/cpp_emitter.h`
- `base/common/om2/codegen/emitter/cpp_emitter.cc`
- 新增 `base/common/om2/codegen/emitter/stable_parts/stable_part_provider.h`
- 新增 `base/common/om2/codegen/emitter/stable_parts/stable_part_provider.cc`
- `tests/ge/ut/ge/common/om2_codegen_unittest.cc`
- 视情况新增 AST / emitter 对应 UT 文件

### 准备怎么切

这一阶段先不碰业务文件，先把 AST infra 做成一套独立可跑的底座。

切法建议是：

- 先在 `ast_nodes` 中补结构节点和表达式节点，保留 `RawCodeStmt` 作为兼容兜底
- 再补 `AstBuildContext`，让后续 file handler 能直接走 DSL 构树
- 然后扩展 `CppEmitter`，让它能发射结构 AST、表达式 AST 和 stable-part
- 最后用独立 UT 看护 AST / DSL / emitter 行为，不依赖真实 OM2 文件生成路径

### 本阶段不做什么

- 不迁移任何具体生成文件
- 不改 `om2_codegen` 外部流程
- 不改 semantic 层边界

### 验收点

- AST infra 已能独立构树与 emit
- DSL 已能表达最小文件骨架和函数体
- stable-part 已可独立验证
- 对应基础设施 UT 可跑通

---

## Phase 2：收口 `ProgramGenerator` 职责

### 目标

把 `ProgramGenerator` 收口成唯一 codegen 主入口，内聚 AST 组装和 emit 职责，同时为后续 per-file handler 迁移预留稳定接入点。

### 范围

- 定义 per-file handler 接口
- 让 `ProgramGenerator` 统一负责 `TranslationUnit` 根构造和 emit
- 把 emit 从 `om2_codegen` 下沉到 `ProgramGenerator`
- 保持 `om2_codegen` 只负责外部流程、文件落盘和 `.so` 编译

### 主要改动文件

- `base/common/om2/codegen/program_generator.h`
- `base/common/om2/codegen/program_generator.cc`
- `base/common/om2/codegen/om2_codegen.h`
- `base/common/om2/codegen/om2_codegen.cc`
- 新增 `base/common/om2/codegen/file_handler/file_handler.h`
- `tests/ge/ut/ge/common/program_generator_unittest.cc`

### 准备怎么切

这一阶段不切真实文件生成逻辑，只先把“谁负责 assemble / emit”这件事收好。

切法建议是：

- 先收口 `Program` 的内部产物形态，让它从“每个文件一组 `AstNode *` 片段”逐步收成“每个文件一个完整生成单元”
- 再给 `ProgramGenerator` 增加统一 assemble / emit 主入口，让它成为唯一“构造 AST -> emit 成最终文件内容”的内部入口
- 然后定义统一 file handler 接口，但只先占位，不让任何真实生成文件切过去
- 最后把 emit 流程从 `om2_codegen` 下沉到 `ProgramGenerator`，让 `om2_codegen` 只保留 builder / generator 调度、写盘和 `.so` 编译职责

### 详细子任务

#### Task 1：收口 `Program` 产物形态

目标：

- 把当前 `Program` 从“每个文件一组 `AstNode *` 节点片段”收口成“每个文件一个完整生成单元”
- 让 `ProgramGenerator` 从“往数组里塞节点”转向“生成完整文件对象”

设计约束：

- 对于 `.h/.cc` 这类 C++ 文件，优先收成完整 `TranslationUnit`
- 如果 `CMakeLists` 现阶段不适合直接用 `TranslationUnit` 表达，可以保留最小兼容路径，但其生成与 emit 仍要归 `ProgramGenerator` 统一管理
- 这一阶段不要求重写具体文件内容，只调整产物形态和归属关系

#### Task 2：给 `ProgramGenerator` 增加统一 assemble / emit 主入口

目标：

- 让 `ProgramGenerator` 真正拥有“生成整套 program”的统一入口
- 让现有 `GenerateInterfaceHeader / GenerateResourcesSource / GenerateKernelRegSource / GenerateArgsManagerSource / GenerateLoadAndRunSource / GenerateMakeFile`
  从“散落的顶层导出函数”逐步收成内部子步骤

设计约束：

- `ProgramGenerator` 需要统一负责：
  - 每个文件顶层 `TranslationUnit` 的组织
  - 文件内容 assemble
  - AST emit 到最终文本
- 现有各 `GenerateXxx(...)` 允许保留，但应逐步转成内部 helper 或文件级 build 步骤
- 这一阶段不改任何真实文件的生成内容，不做业务 AST 化迁移

#### Task 3：定义 `file_handler` 接口，但只占位不接业务

目标：

- 为后续 per-file handler 迁移建立稳定接入点
- 在 Phase 2 先固定“单文件生成单元”的抽象边界，而不是提前迁 `kernel_reg / interface / resources / args_manager / load_and_run`

设计约束：

- `file_handler` 接口只能依赖：
  - `Om2Document`
  - `TaskCodeHandler` 的稳定对外接口
  - `AstContext`
  - `AstBuildContext`
- `file_handler` 不允许直接依赖：
  - `GeModel`
  - `TaskDef`
  - `OpDesc`
- `file_handler` 不应读取 `TaskCodeHandler` 的内部私有 semantic 数据结构
- 后续 task-specific 内容应通过 `TaskCodeHandler` 的对外能力接口接入，而不是把 handler 私有 struct 公开成新的公共语义模型

#### Task 4：让 `om2_codegen` 退回外层 driver

目标：

- 把 `om2_codegen` 当前承担的 emit 职责下沉到 `ProgramGenerator`
- 让 `om2_codegen` 重新只负责：
  - `Om2DocumentBuilder` / `TaskCodeHandler` / `ProgramGenerator` 调度
  - 文件写盘
  - `.so` 编译

设计约束：

- `om2_codegen` 对外接口、输出模型、工作目录与 `.so` 编译流程保持不变
- 这一阶段不改外部行为，只改内部职责分工

### 预期代码链路

Phase 2 完成后，内部链路应收口为：

1. `om2_codegen`
   - 构建 `Om2Document`
   - 准备 `TaskCodeHandler`
   - 调用 `ProgramGenerator::Init(...)`
   - 调用 `ProgramGenerator` 统一生成整套 program
   - 写盘
   - 编译 `.so`
2. `ProgramGenerator`
   - 持有 `Om2Document`
   - 持有 `TaskCodeHandler`
   - 持有 `AstContext`
   - 统一组织每个输出文件的顶层结构
   - 统一负责 assemble / emit
   - 为后续 `file_handler` 调度预留稳定接入点
3. `file_handler`
   - 这一阶段只定义接口，不接入真实业务文件
4. `CppEmitter`
   - 只负责 AST -> text

### 依赖关系约束

Phase 2 结束后，依赖方向应固定为：

- `om2_codegen -> ProgramGenerator`
- `ProgramGenerator -> Om2Document`
- `ProgramGenerator -> TaskCodeHandler` 对外接口
- `ProgramGenerator -> file_handler` 接口
- `ProgramGenerator -> AstBuildContext / AST / CppEmitter`
- `file_handler -> Om2Document`
- `file_handler -> TaskCodeHandler` 对外接口
- `file_handler -> AstBuildContext / AST`
- `CppEmitter -> AST`

明确禁止：

- `file_handler -> GeModel / TaskDef / OpDesc`
- `file_handler -> TaskCodeHandler` 内部私有 semantic 数据结构
- `om2_codegen -> CppEmitter`
- `CppEmitter -> ProgramGenerator`
- `AST/DSL -> GeModel` 或新的 semantic builder

### 最小测试计划

优先以最小必要验证为主：

- `ProgramGeneratorUt.*`
  - 验证 `ProgramGenerator` 已具备统一主入口和内部 emit 职责
  - 验证输出行为与现有回归一致
- `Om2CodegenUt.*`
  - 验证 Phase 1 AST/DSL/emitter 基础设施在新链路下不回归
- 如 `om2_codegen` 内部职责调整引入集成风险，再补窄范围回归用例

建议验证命令：

```bash
make -C /home/lenovo/code/ge/cmake-build-gcov ut_libge_common_utest -j4
/home/lenovo/code/ge/cmake-build-gcov/tests/ge/ut/ge/ut_libge_common_utest --gtest_filter=ProgramGeneratorUt.* --gtest_color=no
/home/lenovo/code/ge/cmake-build-gcov/tests/ge/ut/ge/ut_libge_common_utest --gtest_filter=Om2CodegenUt.* --gtest_color=no
```

### 本阶段不做什么

- 不切换任何具体文件到 AST 路径
- 不改 `om2_codegen` 外部接口
- 不迁移 `kernel_reg`
- 不迁移 `interface`
- 不迁移 `resources`
- 不迁移 `args_manager`
- 不迁移 `load_and_run`
- 不引入新的 semantic model
- 不把 `TaskCodeHandler` 内部私有 semantic 数据结构暴露成公共契约

### 验收点

- `ProgramGenerator` 成为唯一内部 codegen + emit 核心
- `om2_codegen` 外部行为不变
- 后续文件迁移已有稳定接入形态
- 真实业务文件内容仍保持旧实现，避免与 Phase 3 混做

---

## Phase 3：迁移 `kernel_reg`

### 目标

以 `kernel_reg` 作为首个正式迁移文件，验证 AST/DSL 路径在真实业务文件上的可行性。

### 范围

- 调整 `FileHandler` 为 DSL-only 基类
- 新增 `Om2ModelFileHandler`
- 新增 `KernelRegFileHandler`
- 迁移 `kernel_reg` 中需要 DSL 构造的 struct / helper function / `Om2Model::RegisterKernels`
- 把 `kernel_reg` 文件骨架、namespace 和 stable-part 插入点收编到 `ProgramGenerator`
- 切换 `GenerateKernelRegSource`
- 为本阶段 AST 主路径补最小必要的基础设施修正

### 主要改动文件

- 修改 `base/common/om2/codegen/file_handler/file_handler.h`
- 新增 `base/common/om2/codegen/file_handler/om2_model_file_handler.h`
- 新增 `base/common/om2/codegen/file_handler/om2_model_file_handler.cc`
- 新增 `base/common/om2/codegen/file_handler/kernel_reg_file_handler.h`
- 新增 `base/common/om2/codegen/file_handler/kernel_reg_file_handler.cc`
- `base/common/om2/codegen/program_generator.cc`
- 如有需要，补充 `base/common/om2/codegen/emitter/cpp_emitter.cc`
- 如有需要，补充 `base/common/om2/codegen/ast/ast_context.h`
- `tests/ge/ut/ge/common/program_generator_unittest.cc`
- 视情况新增 `tests/ge/ut/ge/common/kernel_reg_file_handler_unittest.cc`

### 准备怎么切

这一阶段把 `kernel_reg` 作为第一块真实业务文件切到 AST。

切法建议是：

- `FileHandler` 只持有 `AstBuildContext + Om2Document + task_code_handlers`，不暴露 `AstContext`，后续 file handler 统一只写 DSL
- 新增 `Om2ModelFileHandler` 作为 `FileHandler` 子类，集中承接 `Om2Model` 成员 `VarRef`
- `KernelRegFileHandler` 不负责文件根节点、`TranslationUnit`、include、namespace，只负责“每个要生成的声明/函数/方法”各自的 DSL 构造接口
- `ProgramGenerator::GenerateKernelRegSource(...)` 负责文件骨架装配：
  - 创建 per-file `AstBuildContext`
  - 构造 `KernelRegFileHandler`
  - 组装 include
  - 组装 `namespace om2`
  - 组装匿名 namespace
  - 在正确位置插入 stable-part
  - 调 `KernelRegFileHandler` 的单函数接口收集 DSL 产物
  - 最终生成该文件的 `TranslationUnit`
- `kernel_reg` 中只有 `ReadBinaryFileToBuffer` 与 `GenerateJsonFile` 以 stable-part 方式插入
- `OM2_CHK_STATUS / OM2_CHK_TRUE / OM2_CHK_NOTNULL / OM2_MAKE_GUARD` 继续由 `interface.h` 提供定义，`FileHandler` 侧只提供调用包装，不在 `kernel_reg` 再生成定义
- `KernelRegFileHandler::BuildRegisterKernels()` 允许保留“单方法”级接口；不再要求把匿名 namespace 全量打包成单个粗粒度接口
- 最后只切 `GenerateKernelRegSource`，其他生成函数保持旧路径不动
- 其余文件在本阶段仍允许继续走 `fragments` 路径，不要求一并切到 `unit`

### Phase 3 类边界

#### `FileHandler`

职责：

- 作为最薄 DSL 基类
- 持有只读依赖：
  - `AstBuildContext &`
  - `const Om2Document &`
  - `const std::vector<TaskCodeHandlerPtr> &`
- 提供通用 DSL helper 与通用 ACL 调用包装
- 不负责任何文件结构装配

补充边界：

- helper 的职责是“生成调用表达式/语句”，不是“重新声明 stable part”
- `MakeGuard(...)` 作为调用包装保留在基类中使用，定义仍来自 `interface.h`

#### `Om2ModelFileHandler`

职责：

- 作为 `FileHandler` 子类，承接 `Om2Model` 宿主语义
- 预创建跨文件复用的 `VarRef`

建议持有的 `VarRef`：

- `host_weight_mem_ptr_`
- `model_handle_`
- `bin_handles_`
- `func_handles_`
- `stream_list_`
- `total_dev_mem_ptr_`
- `total_weight_mem_ptr_`
- `is_stream_list_bind_`
- `bin_info_map_`
- `args_table_`
- `session_id_`
- `kernel_id_`
- `dev_ext_info_mem_ptrs_`

#### `KernelRegFileHandler`

职责：

- 只负责 `kernel_reg` 文件里需要 DSL 构造的声明、函数、方法
- 一个要生成的声明/函数一个接口
- 不再提供 `BuildAnonymousNamespaceItems()` 这类粗粒度接口

建议接口形态：

- `BuildBinaryBufferStruct()`
- `BuildAicoreRegisterInfoStruct()`
- `BuildAicpuRegisterInfoStruct()`
- `BuildCustAicpuRegisterInfoStruct()`
- `BuildAssembleAicpuLoadOptions()`
- `BuildRegisterAicoreKernel()`
- `BuildRegisterAicpuKernel()`
- `BuildRegisterCustAicpuKernel()`
- `BuildRegisterKernels()`

内部可保留表达式级 helper：

- `GenerateJsonFile(...)`
- `ReadBinaryFileToBuffer(...)`
- `AssembleAicpuLoadOptionsCall(...)`
- `CallRegisterAicoreKernel(...)`
- `CallRegisterAicpuKernel(...)`
- `CallRegisterCustAicpuKernel(...)`

实现备注：

- 允许 `BuildAssembleAicpuLoadOptions()`、`BuildRegisterAicoreKernel()`、`BuildRegisterKernels()` 在 Phase 3 中先达到“sample 风格 DSL 主路径”，不强制额外拆分更多 section handler
- 不要求在本阶段新增 `KernelRegFileHandlerUt`，优先复用 `ProgramGeneratorUt.GenerateKernelRegSource_Ok`

### ProgramGenerator 在本阶段的职责

`ProgramGenerator` 在 Phase 3 中是“文件级 AST 装配器”，只允许使用 `AstBuildContext` 的 DSL 接口。

对 `kernel_reg` 而言，它负责：

- 创建该文件自己的 `AstBuildContext`
- 构造 `KernelRegFileHandler`
- 组装 `#include`
- 组装 `namespace om2`
- 组装匿名 namespace
- 决定 stable-part 的插入位置
- 调用 `KernelRegFileHandler` 的单函数/单声明接口
- 生成该文件最终的 `TranslationUnit`

不建议在 `ProgramGenerator` 里再开额外多层 `BuildKernelRegXxx` helper；`GenerateKernelRegSource(...)` 直接完成薄装配即可。

### DSL 与 stable-part 的边界

本阶段建议：

- 直接用 stable-part：
  - `ReadBinaryFileToBuffer`
  - `GenerateJsonFile`
- 使用 DSL 构造：
  - `BinaryBuffer`
  - `AicoreRegisterInfo`
  - `AicpuRegisterInfo`
  - `CustAicpuRegisterInfo`
  - `AssembleAicpuLoadOptions`
  - `RegisterAicoreKernel`
  - `RegisterAicpuKernel`
  - `RegisterCustAicpuKernel`
  - `Om2Model::RegisterKernels`

其中 stable-part 的插入点由 `ProgramGenerator` 直接控制，`KernelRegFileHandler` 不再打包提供“stable helper 集合”。

### 本阶段与原 sample 提法的差异说明

- 不引入独立 `assembler/` 目录；`ProgramGenerator` 直接承担 sample 中 file assembler 的薄装配职责
- 不引入 sample 式独立 `ModelSemantic`
- `ChkStatus / ChkTrue / MakeGuard` 不作为 `kernel_reg` stable-part 声明接入，而是作为调用包装使用
- 允许为 AST 主路径补最小基础设施修正，例如：
  - `RawCodeStmt` emit 语义修正
  - 空字符串 `CopyString("")` 兼容修正

### 本阶段不做什么

- 不迁移其他文件
- 不引入新的语义模型

### 验收点

- `GenerateKernelRegSource` 完成 AST 化
- 输出与当前基线等价
- 对应 golden / UT 通过
- `ProgramGeneratorUt.*` 与 `Om2CodegenUt.*` 不回归

---

## Phase 4：迁移 `interface`

### 目标

验证结构 AST 在类型声明、方法声明、外部 API 壳子这些“代码骨架”场景的收益。

本阶段的实际落地目标进一步收敛为：

- 把 `GenerateInterfaceHeader(...)` 从旧 `fragments + RawCode/string` 主路径切到 `TranslationUnit` AST 主路径
- 保持 `ProgramGenerator` 负责文件级装配
- 新增 `InterfaceFileHandler`，只负责声明级 DSL 构造
- 删除当前头文件中没有继续保留价值的 `GeTensorHandle` typedef
- 除这一个预期删除点外，尽量保持 header 输出文本与当前基线一致

### 范围

- 新增 `InterfaceFileHandler`
- 迁移 class / struct / field / method declaration
- 收口 `interface` 文件级装配到 `ProgramGenerator`
- 收口公共 macro / helper / `ScopeGuard` 的 stable-part 接入位置
- 迁移 external API declaration
- 切换 `GenerateInterfaceHeader`

### 主要改动文件

- 新增 `base/common/om2/codegen/file_handler/interface_file_handler.h`
- 新增 `base/common/om2/codegen/file_handler/interface_file_handler.cc`
- `base/common/om2/codegen/program_generator.cc`
- `base/common/om2/codegen/program_generator.h`
- 如有需要，补充 `base/common/om2/codegen/ast/ast_build_context.*`
- 补充 `emitter/stable_parts/stable_part_provider.*`
- `tests/ge/ut/ge/common/program_generator_unittest.cc`
- 视情况新增 `tests/ge/ut/ge/common/interface_file_handler_unittest.cc`

### 准备怎么切

这一阶段主要利用结构 AST 的优势，把“声明骨架”类内容切出去。

切法建议是：

- `ProgramGenerator` 继续保持文件级装配职责，直接负责：
  - include 列表
  - stable-part 插入位置
  - `namespace om2` 内部声明顺序
  - `extern "C"` block 装配
  - `ProgramFile.unit = TranslationUnit`
- `InterfaceFileHandler` 只负责声明级 DSL 构造，不负责文件根节点、namespace、extern block、stable-part 装配
- `interface` 中稳定且不值得做结构 AST 的内容继续走 stable-part；声明骨架类内容切到 AST
- 只切 `GenerateInterfaceHeader`，不连带迁其他文件

### 当前代码链路

当前真实生成链路在 `base/common/om2/codegen/program_generator.cc`：

- `ProgramGenerator::GenerateInterfaceHeader(...)`
  - `GenInterfaceHeaderMacros(...)`
  - `GenInterfaceHeaderCommonFunc(...)`
  - `GenInterfaceHeaderCommonPart(...)`
  - `GenInterfaceHeaderOm2ArgsTableClass(...)`
  - `GenInterfaceHeaderOm2ModelClass(...)`
  - `GenInterfaceHeaderExternalApi(...)`

当前问题：

- header 仍由大块字符串拼接生成
- `ProgramFile.unit == nullptr`，仍走 fragment emit
- 文件级结构边界和声明级构造边界没有拆开
- `GeTensorHandle` 目前只是在头文件中生成，没有继续保留的必要性

本阶段目标链路：

- `ProgramGenerator::GenerateInterfaceHeader(...)`
  - 创建 `AstBuildContext`
  - 创建 `InterfaceFileHandler`
  - 由 `ProgramGenerator` 直接组装 `TranslationUnit`
  - `ProgramFile.unit = translation_unit`
- `EmitProgram(...)` 统一发射最终 header 文本

### 类边界

#### `ProgramGenerator`

职责：

- 继续做 `interface` 的文件级 AST 装配器
- 决定 include 顺序
- 决定 stable-part 的插入位置
- 决定 `namespace om2` 内部 items 的最终顺序
- 决定 `extern "C"` block 的位置
- 负责把 `InterfaceFileHandler` 产出的 decl 节点装成一个完整 `TranslationUnit`

本阶段内不负责：

- 不负责 struct / class / function declaration 的字段级拼装
- 不继续承担 `GenInterfaceHeader*` 这类旧路径字符串拼装逻辑

#### `InterfaceFileHandler`

职责：

- 只负责 `interface` 头文件里的声明级 DSL 构造
- 一个 declaration 一个接口
- 只依赖 `AstBuildContext`、`Om2Document`、`TaskCodeHandler` 稳定对外接口

建议接口形态：

- `BuildBinDataInfoStruct()`
- `BuildAicpuParamHeadStruct()`
- `BuildAicpuSessionInfoStruct()`
- `BuildArgsInfoStruct()`
- `BuildOm2ArgsTableClass()`
- `BuildOm2ModelClass()`
- `BuildExternalApiDecls()`

不建议提供：

- `BuildInterfaceItems()` 这类把整个 namespace 一次性打包的粗粒度接口

### DSL 与 stable-part 的边界

本阶段建议固定为：

#### 继续直接用 stable-part

- 宏定义组：
  - `OM2_CHK_STATUS`
  - `OM2_CHK_NOTNULL`
  - `OM2_CHK_TRUE`
  - `GET_ADDR`
  - `OM2_MAKE_GUARD`
- pointer / value helper 组：
  - `PtrAdd`
  - `PtrToPtr`
  - `PtrToValue`
  - `ValueToPtr`
- 模板 helper：
  - `FlattenHostArgs`
- 通用 helper type：
  - `ScopeGuard`

原因：

- 宏和模板 helper 不适合在本阶段为 `interface` 扩 AST 节点体系
- `ScopeGuard` 虽然是 class，但本质上属于稳定 helper，而不是模型语义相关声明
- 这样最有利于保当前 header golden

#### 使用 AST / DSL 构造

- `INPUT_NUM`
- `OUTPUT_NUM`
- `BinDataInfo`
- `AicpuParamHead`
- `AicpuSessionInfo`
- `ArgsInfo`
- `class Om2ArgsTable`
- `class Om2Model`
- `extern "C"` 下的 4 个外部 API declaration

#### 特殊处理

- `typedef void *Om2ModelHandle;`
  - 不为这一条单独扩 `TypeAliasDecl`
  - 先在 `namespace om2` 内保留为一条小粒度 `RawCodeStmt`
- `typedef void *GeTensorHandle;`
  - 本阶段直接删除，不再生成

### ProgramGenerator 在本阶段的推荐装配方式

`GenerateInterfaceHeader(...)` 应改为直接组装 `TranslationUnit`。

推荐顶层 `TranslationUnit` items 顺序：

1. include 列表
2. `interface` 宏 stable-part
3. `interface` pointer/helper stable-part
4. `namespace om2 { ... }`
5. `extern "C" { ... }`

推荐 `namespace om2` 内部 items 顺序：

1. `INPUT_NUM`
2. `OUTPUT_NUM`
3. `typedef void *Om2ModelHandle;`
4. `BinDataInfo`
5. `AicpuParamHead`
6. `AicpuSessionInfo`
7. `ArgsInfo`
8. `ScopeGuard` stable-part
9. `Om2ArgsTable`
10. `Om2Model`

推荐 `extern "C"` 内顺序：

1. `Om2ModelCreate`
2. `Om2ModelRunAsync`
3. `Om2ModelRun`
4. `Om2ModelDestroy`

这个顺序必须严格对齐当前 golden，除了删除 `GeTensorHandle` 这一处预期变化。

### 需要改哪些文件、哪些函数

#### 新增文件

- `base/common/om2/codegen/file_handler/interface_file_handler.h`
- `base/common/om2/codegen/file_handler/interface_file_handler.cc`

#### 需要重写的现有函数

文件：`base/common/om2/codegen/program_generator.cc`

- `Status ProgramGenerator::GenerateInterfaceHeader(Program &program)`

改法：

- 不再走旧的 `GenInterfaceHeader*` 6 个 helper 串接
- 改为创建 `AstBuildContext`
- 改为创建 `InterfaceFileHandler`
- 由 `ProgramGenerator` 直接装配 `TranslationUnit`

#### 本阶段停止在主路径中使用的旧 helper

文件：`base/common/om2/codegen/program_generator.cc`

- `GenInterfaceHeaderMacros(...)`
- `GenInterfaceHeaderCommonFunc(...)`
- `GenInterfaceHeaderCommonPart(...)`
- `GenInterfaceHeaderOm2ArgsTableClass(...)`
- `GenInterfaceHeaderOm2ModelClass(...)`
- `GenInterfaceHeaderExternalApi(...)`

处理原则：

- 本阶段先不强制删除这些旧 helper
- 只要它们不再被 `GenerateInterfaceHeader(...)` 调用即可
- 真正的旧路径清理留到后续清理 phase

#### 需要新增或调整的 stable-part

文件：

- `base/common/om2/codegen/emitter/stable_parts/stable_part_provider.h`
- `base/common/om2/codegen/emitter/stable_parts/stable_part_provider.cc`

建议新增：

- `kInterfaceMacros`
- `kInterfacePointerHelpers`

其中：

- `kInterfaceMacros` 聚合 `OM2_CHK_STATUS / OM2_CHK_NOTNULL / OM2_CHK_TRUE / GET_ADDR / OM2_MAKE_GUARD`
- `kInterfacePointerHelpers` 聚合 `PtrAdd / PtrToPtr / PtrToValue / ValueToPtr / FlattenHostArgs`
- `ScopeGuard` 继续复用已有 stable-part

#### 可能需要的最小基础设施修正

文件：

- `base/common/om2/codegen/ast/ast_build_context.h`
- `base/common/om2/codegen/ast/ast_build_context.cc`

如果当前 `AstBuildContext` 只有 `Public()`、没有 `Private()`，则补一个最小 `Private()` builder。

这是本阶段允许的最小 AST 基础设施修正，因为：

- `Om2ArgsTable` 和 `Om2Model` 都需要稳定生成 `private:` 区域
- 不补这个接口，类声明只能回退成更粗粒度的字符串拼装

### `InterfaceFileHandler` 内部实现建议

#### `BuildBinDataInfoStruct()`

生成：

- `const void *data;`
- `size_t size;`

#### `BuildAicpuParamHeadStruct()`

生成：

- `uint32_t length;`
- `uint32_t ioAddrNum;`
- `uint32_t extInfoLength;`
- `uint64_t extInfoAddr;`

#### `BuildAicpuSessionInfoStruct()`

生成：

- `uint64_t sessionId;`
- `uint64_t kernelId;`
- `bool sessFlag;`

#### `BuildArgsInfoStruct()`

生成：

- `void *host_addr;`
- `void *dev_addr;`
- `size_t size;`

#### `BuildOm2ArgsTableClass()`

public:

- `Om2ArgsTable() = default;`
- `~Om2ArgsTable();`
- `aclError Init();`
- `ArgsInfo *GetArgsInfo(size_t index);`
- `void *GetDevArgAddr(size_t offset);`
- `void *GetHostArgAddr(size_t offset);`
- `aclError UpdateHostArgs(size_t index, const uintptr_t addr);`
- `aclError CopyArgsToDevice();`

private:

- `int64_t args_size_;`
- `std::vector<ArgsInfo> args_info_;`
- `std::vector<uint8_t> host_args_;`
- `void *dev_args_;`
- `std::vector<std::vector<void *>> iow_args_addrs_;`

#### `BuildOm2ModelClass()`

public methods 固定为：

- ctor
- dtor
- `InitResources`
- `RegisterKernels`
- `Load`
- `Run`
- `RunAsync`
- `ReleaseResources`

private fields 分三段：

1. 固定前缀：
   - `host_weight_mem_ptr_`
   - `model_handle_`
2. 条件字段：
   - `bin_handles_`
   - `func_handles_`
   - `stream_list_`
   - `notify_list_`
   - `event_list_`
   - `label_list_`
   - `aclrt_label_list_`
3. 固定尾部：
   - `total_dev_mem_ptr_`
   - `total_weight_mem_ptr_`
   - `is_stream_list_bind_`
   - `bin_info_map_`
   - `args_table_`
   - `session_id_`
   - `kernel_id_`
   - `dev_ext_info_mem_ptrs_`

条件字段的插入顺序必须严格对齐旧 `GenInterfaceHeaderOm2ModelClass(...)` 的逻辑。

#### `BuildExternalApiDecls()`

返回 4 个 `FunctionDecl *`：

- `Om2ModelCreate`
- `Om2ModelRunAsync`
- `Om2ModelRun`
- `Om2ModelDestroy`

### 本阶段不做什么

- 不迁移 `resources`、`args_manager`、`load_and_run`
- 不新增新的 semantic model
- 不为单个 typedef 额外引入新的 AST 节点
- 不在本阶段顺手清理所有旧 `GenInterfaceHeader*` helper

### 推荐实施顺序

1. 检查 `AstBuildContext` 是否已有 `Private()`，若没有则先补最小接口
2. 新增 `interface` 专用 stable-part：
   - `kInterfaceMacros`
   - `kInterfacePointerHelpers`
3. 新增 `InterfaceFileHandler`
4. 重写 `GenerateInterfaceHeader(...)`，切到 `TranslationUnit` 主路径
5. 删除 `GeTensorHandle` 的生成
6. 更新 `GenerateInterfaceHeader_Ok` golden，并增加 `unit != nullptr` 断言
7. 先跑 focused case，再跑回归

### 推荐验证命令

```bash
make -C /home/xiezhengkai/gitcode/ge/cmake-build-gcov ut_libge_common_utest -j4
/home/xiezhengkai/gitcode/ge/cmake-build-gcov/tests/ge/ut/ge/ut_libge_common_utest --gtest_filter=ProgramGeneratorUt.GenerateInterfaceHeader_Ok --gtest_color=no
/home/xiezhengkai/gitcode/ge/cmake-build-gcov/tests/ge/ut/ge/ut_libge_common_utest --gtest_filter=ProgramGeneratorUt.* --gtest_color=no
/home/xiezhengkai/gitcode/ge/cmake-build-gcov/tests/ge/ut/ge/ut_libge_common_utest --gtest_filter=Om2CodegenUt.* --gtest_color=no
```

在真正动手前，建议先额外检查：

```bash
rg -n "GeTensorHandle" base/common/om2 tests/ge/ut/ge/common
```

确认删除 `GeTensorHandle` 不会影响当前 codegen 和 UT 主路径。

### 验收点

- `GenerateInterfaceHeader` 完成 AST 化
- 除删除 `GeTensorHandle` 外，输出与当前基线等价
- `kInterfaceHeaderFile` 已切到 `ProgramFile.unit` 主路径
- 对应 `ProgramGeneratorUt` case 不回归
- `Om2CodegenUt.*` 不回归

---

## Phase 5：迁移 `resources`

### 目标

把 `GenerateResourcesSource` 从旧 fragment / string 主路径切到 `TranslationUnit` AST 主路径，完成 `resources.cpp` 的 Phase 5 迁移。

### 范围

- 新增 `ResourcesFileHandler`
- 迁移 `resources.cpp` 当前 4 个 `Om2Model` 成员函数实现
- 切换 `GenerateResourcesSource`
- 允许补 `resources.cpp` 必需的最小 AST 控制流与 ctor initializer list 基础设施

### 主要改动文件

- 新增 `base/common/om2/codegen/file_handler/resources_file_handler.h`
- 新增 `base/common/om2/codegen/file_handler/resources_file_handler.cc`
- `base/common/om2/codegen/program_generator.cc`
- `base/common/om2/codegen/program_generator.h`
- `base/common/om2/codegen/ast/ast_nodes.h`
- `base/common/om2/codegen/ast/ast_nodes.cc`
- `base/common/om2/codegen/ast/ast_build_context.h`
- `base/common/om2/codegen/ast/ast_build_context.cc`
- `base/common/om2/codegen/emitter/code_emitter.h`
- `base/common/om2/codegen/emitter/cpp_emitter.cc`
- `tests/ge/ut/ge/common/program_generator_unittest.cc`
- 视情况补 `tests/ge/ut/ge/common/om2_codegen_unittest.cc`

### 准备怎么切

这一阶段只处理 `resources.cpp`，保持边界简单。

切法建议是：

- `ResourcesFileHandler` 继承 `Om2ModelFileHandler`
- 对外只保留 4 个和真实文件函数一一对应的接口：
  - `BuildOm2ModelConstructor()`
  - `BuildOm2ModelDestructor()`
  - `BuildInitResourcesMethod()`
  - `BuildReleaseResourcesMethod()`
- `resources_file_handler.cc` 内部优先直接在这 4 个函数里组 method body，不先拆一串公开或私有 helper；只有局部逻辑过长、影响可读性时，才允许补极少量私有 body-level helper
- `ResourcesFileHandler` 直接消费 `Om2Document.runtime`
- 不把 `const_inputs`、`args_manager`、task distribute 路径提前拉入本 phase
- `ProgramGenerator` 继续只负责文件级装配：include、namespace、四个 method def 的 `TranslationUnit` 组装

### 本阶段不做什么

- 不迁移 args table 和 load/distribute 主路径
- 不迁移 `GenerateArgsManagerSource`
- 不迁移 `GenerateLoadAndRunSource`
- 不清理旧 `GenOm2ModelConstructor / GenOm2ModelDestructor / GenInitResourcesImpl / GenReleaseResourcesImpl`
- 不清理旧 `EmitInitResourcesBaseCode / EmitInitStreamCode / EmitInitNotifyEventLabelCode / EmitReleaseResourcesCode`
- 上述旧 helper 虽然在主路径中停止使用，但统一留到 Phase 8 清理，避免把“切主路径”和“删旧实现”混做
- 不新增 resources 专用 stable-part
- 不用 `RawCodeStmt` 承接整个 method body

### 验收点

- `GenerateResourcesSource` 完成 AST 化
- `kResourcesFile` 已切到 `ProgramFile.unit` 主路径
- `ResourcesFileHandler` 只暴露 4 个主接口
- 输出与当前基线等价

---

## Phase 6：迁移 `args_manager`

### 目标

把 `args_manager.cpp` 从当前 `fragments + RawCode/string` 主路径切到
`TranslationUnit + ArgsManagerFileHandler + AST/DSL` 主路径，并验证
`ArgsTableSemantic` 已足够支撑该文件的完整 render。

### 范围

- 新增 `ArgsManagerFileHandler`
- 迁移 `Om2ArgsTable` 的全部成员函数实现
- 迁移 args info 初始化与 io addr refresh 逻辑
- 切换 `GenerateArgsManagerSource`
- 为本阶段补最小 AST/DSL 能力：
  - `MemcpyExpr + ast_.Memcpy(...)`
  - `SizeofExpr + ast_.Sizeof(...)`

### 主要改动文件

- 新增 `base/common/om2/codegen/file_handler/args_manager_file_handler.h`
- 新增 `base/common/om2/codegen/file_handler/args_manager_file_handler.cc`
- `base/common/om2/codegen/program_generator.cc`
- `base/common/om2/codegen/program_generator.h`
- `base/common/om2/codegen/ast/ast_nodes.h`
- `base/common/om2/codegen/ast/ast_nodes.cc`
- `base/common/om2/codegen/ast/ast_build_context.h`
- `base/common/om2/codegen/ast/ast_build_context.cc`
- `base/common/om2/codegen/emitter/cpp_emitter.h`
- `base/common/om2/codegen/emitter/cpp_emitter.cc`
- `tests/ge/ut/ge/common/program_generator_unittest.cc`
- 视情况新增 `tests/ge/ut/ge/common/args_manager_file_handler_unittest.cc`

### 准备怎么切

这一阶段重点验证 `ArgsTableSemantic` 能否完整支撑 `args_manager.cpp`
的 AST render，同时把 `memcpy/sizeof` 这类固定语义的标准调用下沉到 AST 表达层。

切法建议是：

- `ArgsManagerFileHandler` 直接消费 `om2_doc_.args_table`
- `ArgsManagerFileHandler` 不负责文件根节点、include、namespace 装配，只负责
  `Om2ArgsTable` 成员函数 DSL 构造
- `ProgramGenerator::GenerateArgsManagerSource(...)` 负责：
  - 创建 per-file `AstBuildContext`
  - 构造 `ArgsManagerFileHandler`
  - 组装 include 与 `namespace om2`
  - 生成该文件的 `TranslationUnit`
- `GenerateArgsManagerSource(...)` 迁移完成后，应直接写入
  `ProgramFile.unit`，不再依赖 `fragments`
- `memcpy` 与 `sizeof` 不以裸字符串形式散落在 file handler 中，而是下沉为
  AST 节点与 DSL：
  - `ast_.Memcpy(dst, src, size)`
  - `ast_.Sizeof(expr)`
- `UpdateHostArgs()` 中的内存写入应通过上述 DSL 表达，不再直接写
  `std::memcpy(...)` 字符串
- 不新增 stable-part；`args_manager.cpp` 的内容优先走 DSL 主路径
- 不把 `load_and_run` 的调用链一起切进来

### 当前代码链路

当前真实入口在 `ProgramGenerator`：

- `GenerateArgsManagerSource(...)`
- `GenArgsTableImpl(...)`

旧路径的特点是：

- include / namespace 通过 raw code 写入
- `Om2ArgsTable::Init()` 以及其余成员函数通过字符串拼接生成
- 最终内容写入 `ProgramFile.fragments`

当前这条路径的 render 输入只依赖：

- `om2_doc_.args_table.total_host_args_len`
- `om2_doc_.args_table.entries`
- `om2_doc_.args_table.io_addr_refresh_groups`

这说明本阶段是纯 render 迁移，不需要新增 semantic model，也不需要回头改
`Om2DocumentBuilder`。

### 目标接口形态

`ArgsManagerFileHandler` 建议提供细粒度接口：

- `BuildInitMethod()`
- `BuildDestructor()`
- `BuildGetArgsInfoMethod()`
- `BuildGetDevArgAddrMethod()`
- `BuildGetHostArgAddrMethod()`
- `BuildUpdateHostArgsMethod()`
- `BuildCopyArgsToDeviceMethod()`

`ProgramGenerator` 只负责把这些方法装配进：

- `#include "<model>_interface.h"`
- 空行
- `namespace om2 { ... }`

### DSL 与最小基础设施边界

本阶段允许补的最小 AST 基础设施只有：

- `MemcpyExpr`
- `SizeofExpr`

它们的目的不是扩展通用标准库封装，而是为了让 `args_manager.cpp`
完整保持 DSL 主路径，避免在 `UpdateHostArgs()` 等方法里保留裸字符串调用。

除这两个表达节点外，不应在本阶段继续顺手补更多 libc / std helper。

### 本阶段不做什么

- 不迁移 `load_and_run`
- 不把 `load_and_run` 相关 helper 提前抽象进来
- 不新增 stable-part
- 不扩张更多标准库调用 AST 节点
- 不改 `Om2DocumentBuilder`
- 不改 `TaskCodeHandler` 语义接口
- 旧 args_manager helper 统一留到 Phase 8 清理

### 验收点

- `GenerateArgsManagerSource` 完成 AST 化
- `args_manager.cpp` 改走 `ProgramFile.unit` 主路径
- `Om2ArgsTable` 全部方法实现改为 DSL 构造
- `memcpy/sizeof` 已以下沉 AST/DSL 方式使用
- 输出与当前基线等价
- `ProgramGeneratorUt.*` 与 `Om2CodegenUt.*` 不回归

---

## Phase 7：迁移 `load_and_run`

### 目标

完成第二步中最复杂文件的迁移，打通模型级 semantic、task-specific semantic、运行时分发逻辑在 AST/DSL 路径上的整体闭环。

### 范围

- 新增 `LoadAndRunFileHandler`
- 迁移 `Run` / `RunAsync`
- 迁移 `Load`
- 迁移 task distribute 主路径
- 迁移 AICPU 相关 helper
- 切换 `GenerateLoadAndRunSource`

### 主要改动文件

- 新增 `base/common/om2/codegen/file_handler/load_and_run_file_handler.h`
- 新增 `base/common/om2/codegen/file_handler/load_and_run_file_handler.cc`
- `base/common/om2/codegen/program_generator.cc`
- `base/common/om2/codegen/task_code_handler/task_code_handler.h`
- 视情况修改各具体 task handler 文件
- `tests/ge/ut/ge/common/program_generator_unittest.cc`
- `tests/ge/ut/ge/common/om2_document_builder_unittest.cc`
- 视情况新增 `tests/ge/ut/ge/common/load_and_run_file_handler_unittest.cc`

### 准备怎么切

这一阶段是第二步里最复杂的一段，必须最后切。

切法建议是：

- 先让 `LoadAndRunFileHandler` 承担 `Run` / `RunAsync` 这类主要依赖 `ModelIoSemantic` 的路径
- 再接 `Load` 和资源联动逻辑
- 最后再把 task distribute 和 AICPU helper 切到 AST 路径
- 如果 render 过程中发现某些 task handler semantic 不够，只能在 semantic 层补字段，不允许 render 回查原始模型

### 本阶段不做什么

- 不清理全部旧路径残留
- 不在本阶段删除旧 `GenLoadImpl / GenRunImpl / GenExternalApiImpl / GenAicpuArgsCommon`
- 不在本阶段删除仍作为迁移对照物的旧 task distribute / AICPU string helper
- `load_and_run` 主路径切换完成后，再统一进入 Phase 8 做旧 helper 和 fragment 路径清理

### 验收点

- `GenerateLoadAndRunSource` 完成 AST 化
- aicore / aicpu / dynamic io 等关键场景基线不回归

---

## Phase 8：清理旧路径

### 目标

在全部文件切换完成后，清理旧 RawCode / string 拼装残留，收紧第二步后的架构边界。

### 范围

- 清理已被 file handler 替换的旧 helper
- 清理多余 RawCode 直拼路径
- 收紧 stable-part 与 RawCode 使用边界
- 补充开发报告与最终总结

### 主要改动文件

- `base/common/om2/codegen/program_generator.cc`
- `base/common/om2/codegen/program_generator.h`
- 各 `base/common/om2/codegen/file_handler/*.cc`
- `base/common/om2/codegen/ast/*`
- `base/common/om2/codegen/emitter/*`
- `base/common/om2/docs/optimize_om2_structure/om2_refactor_development_report.md`
- 必要的 UT 文件

### 准备怎么切

这一阶段不再新增业务迁移范围，只做收口。

切法建议是：

- 先全量检查 `kernel_reg / interface / resources / args_manager / load_and_run` 是否都已经切到 `ProgramFile.unit` 主路径
- 删除已经被 file handler 替代的旧字符串拼装 helper
- 删除仍只服务旧 fragment 路径的 `WriteXxxSource(...)` / `AppendProgramFragment(...)` 旧调用点
- 按文件逐组删除旧 helper，优先删除已经完全失去主路径调用的内容，例如：
  - `GenInterfaceHeader*`
  - `GenOm2ModelConstructor / GenOm2ModelDestructor / GenInitResourcesImpl / GenReleaseResourcesImpl`
  - `GenArgsTableImpl`
  - `GenLoadImpl / GenRunImpl / GenExternalApiImpl / GenAicpuArgsCommon`
  - `GenKernelReg*` 遗留旧 helper
- 保留 `RawCodeStmt` 作为兜底，但收紧它的使用场景
- 收紧 stable-part 白名单和使用方式，并确认白名单只包含 discussion 文档中已经明确判定的条目；其余候选若未在对应文件阶段完成证明，则不纳入
- 把第二步的落地情况补到开发报告中，形成清晰的收尾记录

### 本阶段不做什么

- 不再新增新的业务迁移范围

### 验收点

- 第二步目标范围内的文件全部完成 AST 化
- 旧 render 路径清理完成
- 文档、UT、开发报告同步完成

---

## 验证要求

每个 phase 结束后，至少应确认：

- 对应改动范围的 UT 通过
- 已迁移文件的输出与当前基线等价
- `Om2DocumentBuilderUt.*` 和相关 `ProgramGeneratorUt.*` 不回归

第二步全部完成前，还应确认：

- `om2_codegen` 外部行为不变
- 文件输出不变
- `.so` 编译流程不变

---

## 推荐执行顺序

推荐严格按下列顺序执行，不要跨 phase 并行推进：

1. Phase 1：AST 基础设施落地
2. Phase 2：收口 `ProgramGenerator` 职责
3. Phase 3：迁移 `kernel_reg`
4. Phase 4：迁移 `interface`
5. Phase 5：迁移 `resources`
6. Phase 6：迁移 `args_manager`
7. Phase 7：迁移 `load_and_run`
8. Phase 8：清理旧路径

这个顺序的核心原则是：

- 先稳底座
- 再迁简单文件
- 最后迁复杂主路径
- 全部切完再统一清理
