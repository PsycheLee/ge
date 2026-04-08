# OM2 Codegen 第二步：Plan3 AST/DSL 迁移方案

## Summary

OM2 codegen 重构的第一步已经基本完成，当前仓库已经具备稳定的语义边界：

- `Om2DocumentBuilder` 负责模型级 semantic 提取
- `TaskCodeHandler` 负责 task family semantic 提取和 task-specific render 输入
- `ProgramGenerator` 已基本切到 `Om2Document + task_code_handlers` 的消费模型

第二步的目标，不应再去重做一套新的 semantic 体系，而应在这套现有语义基线上，把 `/home/lenovo/code/om2-codegen-discussion` 中 `plan3` 的 AST/DSL 方案迁移进来，完成 codegen 渲染层的 AST/DSL 化。

本文档结论如下：

- 推荐采用“适配式迁移”路线
- `plan3` 中的 AST nodes / DSL / stable-part / file handler 组织方式可以迁移
- `plan3` sample 中独立的 `ModelSemantic` 组织方式不应原样照搬
- 当前 `ge` 仓库应继续以 `Om2Document + TaskCodeHandler` 作为唯一语义来源
- 第二步的本质是：把当前 render 层从 RawCode / string 拼装升级为 AST/DSL + emitter 驱动
- `om2_codegen` 的外部接口、输出模型和 `.so` 编译流程保持不变

---

## 1. 背景与当前基线

### 1.1 当前仓库已经完成的工作

从当前 `base/common/om2/codegen` 的实现看，第一步已经完成了主要的“业务逻辑与 gen 逻辑解耦”：

- `Om2Document` 已承载模型级 ready-to-render semantic
- `TaskCodeHandler::Contribute(...)` 已承载 task-specific semantic 提取
- `ProgramGenerator::Init(...)` 已变成：

```cpp
Status ProgramGenerator::Init(const std::vector<TaskCodeHandlerPtr> &task_code_handlers,
                              const Om2Document &om2_doc);
```

这意味着当前已经不适合把第二步定义成“重新设计 semantic 数据结构”。

### 1.2 当前仓库尚未完成的工作

当前 render 层虽然已经语义化，但代码生成表达能力仍然比较原始：

- `ast/` 目录当前只有极简 `RawCodeStmt`
- `CppEmitter` 当前只会发射 `RawCodeStmt`
- `ProgramGenerator` 内仍保留大量字符串拼接和大块 helper function 拼装
- 各生成文件仍由 `ProgramGenerator` 单体统一管理

所以第二步的真实缺口不是 semantic，而是：

1. 缺少真正的结构 AST
2. 缺少统一 DSL 构树层
3. 缺少稳定块抽象
4. 缺少按文件组织的 AST file handler 层

### 1.3 plan3 提供了什么

`/home/lenovo/code/om2-codegen-discussion/plan/plan3-ast-only/` 和 `samples/plan3/` 已经对这些问题做过比较完整的探索：

- AST 从 `RawCodeStmt` 走向结构化 AST + 表达式 AST
- 提供统一 `AstBuildContext`
- 引入 `StablePartDecl + StablePartId`
- 通过 `CppEmitter` 做结构 AST 发射
- 引入 `CodegenSession + file handler` 组织生成流程

这些探索对当前 `ge` 仓库的第二步是直接有价值的。

---

## 2. 第二步的正确目标

### 2.1 不推荐的目标定义

第二步不应定义为下面这些事情：

- 再抽象一套独立于 `Om2Document` 的 `ProgramSemantic`
- 把 `plan3 sample` 的 `ModelSemantic` 原样平移到 `ge`
- 为 AST/DSL 迁移重新改写一遍 builder / handler semantic 边界
- 把第一步已经完成的 decouple 再拆回去

这些做法的问题是：

- 会和当前仓库的已落地边界重复
- 会制造两套 semantic 系统并存
- 会让第二步范围从“渲染层替换”膨胀成“整条 pipeline 重做”

### 2.2 推荐的目标定义

第二步应明确为：

> 在现有 `Om2Document + TaskCodeHandler` 语义基线上，把 OM2 codegen 的渲染层升级为 AST/DSL + emitter + per-file handler 驱动，逐步替换 `ProgramGenerator` 内的字符串拼接和 raw code 逻辑，同时保持 `om2_codegen` 的外部接口和 `.so` 编译流程不变。

这一定义有几个关键边界：

- semantic 来源保持不变
- builder / contribute 阶段保持不变
- 迁移重点是 render / per-file handler / emitter
- 允许渐进切换，不要求一步到位废弃 `ProgramGenerator`
- 不要求重写 `om2_codegen` 外部流程

### 2.3 第二步的最终形态

第二步完成后，理想形态应是：

1. `Om2DocumentBuilder`
   继续负责模型级语义提取
2. `TaskCodeHandler`
   继续负责 task-specific semantic 提取，并暴露面向 render 的语义接口
3. `AstBuildContext + AST nodes + StablePart + CppEmitter`
   成为统一代码表达基础设施
4. `ProgramGenerator + per-file handler`
   成为每个生成文件的主要实现载体
5. `ProgramGenerator`
   继续作为唯一 codegen 主入口，但内部实现切到 AST/DSL + per-file handler
6. `om2_codegen`
   保持外部驱动、文件落盘和 `.so` 编译职责

---

## 3. 迁移路线选择

### 3.1 路线 A：平移式迁移

定义：

- 基本原样搬入 `plan3` sample 的 `session + model semantic + file handler`
- 当前仓库的 codegen 逐步改调这套新体系

优点：

- 复用 sample 资产最多
- 可以较快看到 plan3 风格结果

缺点：

- 容易和当前 `Om2DocumentBuilder + TaskCodeHandler` 形成双体系
- sample 的 `ModelSemantic` 与当前 `Om2Document` 职责重叠
- 容易破坏第一步已经收敛好的语义边界

结论：不推荐。

### 3.2 路线 B：适配式迁移

定义：

- 保留当前仓库 semantic 层不变
- 把 `plan3` 的 AST/DSL/render 资产迁入当前仓库
- 所有新的 AST handler / file handler 直接消费 `Om2Document` 和现有 handler semantic
- `ProgramGenerator` 内聚 AST 组装和 emit 职责

优点：

- 最大限度复用第一步成果
- 第二步目标聚焦，边界清晰
- 风险可控，适合分文件渐进切换

缺点：

- 需要对 `plan3` sample 里的若干中间层做适配，而不是整套复制
- 迁移前期会出现“新 AST 路径 + 旧 ProgramGenerator 路径”并存

结论：推荐。

### 3.3 路线 C：激进式切换

定义：

- 直接把当前 `ProgramGenerator` 视为临时实现
- 目标一次性切到 AST assembler 主路径

优点：

- 长期架构最干净

缺点：

- 当前切换面太大
- UT / golden / render 入口会同时重排
- 很容易把第二步做成一次大重写

结论：当前阶段不推荐。

### 3.4 路线选择结论

建议明确选择路线 B：适配式迁移。

它的核心思想是：

- 第一的终态是 semantic decouple
- 第二步的终态是 render AST/DSL 化

两步之间是正交关系，而不是后一步推翻前一步。

---

## 4. 哪些 plan3 资产可以直接迁移

### 4.1 可以高复用迁移的部分

以下能力建议直接迁入当前仓库，允许按 `ge` 风格做命名和工程适配，但设计原则可以基本照搬。

#### 4.1.1 AST 节点体系

优先迁移：

- `TranslationUnit`
- `DeclNode`
- `ClassDecl`
- `StructDecl`
- `FieldDecl`
- `FunctionDecl`
- `MethodDecl`
- `FunctionDef`
- `MethodDef`
- `BlockStmt`
- `VarDeclStmt`
- `ExprStmt`
- `ReturnStmt`
- `IfStmt`
- `IdentifierExpr`
- `CallExpr`
- `MemberExpr`
- `SubscriptExpr`
- `AssignExpr`
- `InitListExpr`
- `LiteralExpr`

原因：

- 当前 `ge` 的 `ast/` 只有 `RawCodeStmt`，基础能力明显不足
- 这些节点正好覆盖当前 5 个生成文件的主要语法闭包
- 这是第二步的真正基础设施

#### 4.1.2 `AstBuildContext`

建议直接迁移 plan3 的统一 DSL 思路：

- `ast.File(...)`
- `ast.Namespace(...)`
- `ast.Class(...)`
- `ast.Struct(...)`
- `ast.Field(...)`
- `ast.DeclareFunction(...)`
- `ast.DefineFunction(...)`
- `ast.DeclareMethod(...)`
- `ast.DefineMethod(...)`
- `ast.Var(...)`
- `ast.Assign(...)`
- `ast.Return(...)`
- `expr.Attr(...)`
- `expr[index]`
- `callee(args...)`

原因：

- 当前生成代码里，最难维护的是“字符串拼接表达结构”
- 统一 DSL 能显著降低后续 handler 的心智负担

#### 4.1.3 StablePart 机制

建议迁移：

- `StablePartDecl`
- `StablePartId`
- stable part provider
- `CppEmitter` 中的 stable part 解析

但 stable-part 的边界不应在本方案文档里提前拍死。

当前建议遵循 discussion 仓库中的既有结论：

- `current_codegen_output_analysis_model_0` 只提供“静态 snippet / 动态生成”的分析依据，不直接等于 stable-part 白名单
- 首批 stable-part 只采用 `plan3-ast-only` 设计 / 计划文档中已经明确判定为“长期稳定”的条目
- 其余候选统一延后到对应文件迁移阶段，再结合 analysis 标注逐项判断

按当前 discussion 文档中已明确判定的正例，首批更稳妥的范围主要是：

- check macro
- pointer helper
- `ScopeGuard`
- `ReadBinaryFileToBuffer`
- `GenerateJsonFile`

原因：

- 当前这些内容很多是大块 raw string
- 但只有已经在 discussion 中证明“长期稳定”的条目，才适合先进入受限共享块

#### 4.1.4 file handler 组织方式

建议迁移 plan3 的组织思想，但收敛为当前仓库更简单的一层：

- 一个文件一个 file handler
- `ProgramGenerator` 负责文件级 AST 根节点构造与统一 emit
- file handler 负责局部 decl / function / method AST 构建

原因：

- 当前 `ProgramGenerator` 单类过重
- 第二步必须解决“按文件组织”的问题，否则 AST 迁进来也只会换一种复杂度
- 当前仓库规模下，不必额外引入独立 assembler 层和 section handler 层

### 4.2 可以借鉴但不能原样照搬的部分

#### 4.2.1 `CodegenSession`

plan3 的 `CodegenSession` 里有一组模型成员 symbol，这个思路有价值，但不应原样照搬。

推荐做法：

- 保留“session 持有 `AstContext` + 常用 symbol 工厂”的思路
- 但 symbol 命名和成员集合应以当前 `interface.h / load_and_run.cpp / resources.cpp` 的真实结构为准
- 不要让 session 变成新的 semantic holder

也就是说，它应该是 AST 构树期上下文，而不是业务语义上下文。

#### 4.2.2 section handler 基类

plan3 的 `ModelHandlerBase` 中有很多对 stable helper 的封装，例如：

- `ChkStatus(...)`
- `GetAddr(...)`
- `FlattenHostArgs(...)`

这些可以迁移，但需要重新对齐当前仓库的命名和职责：

- 它应该服务于 AST 构树
- 不应承担模型语义抽取职责
- 不应绕过 `TaskCodeHandler` 去查原始模型
- 对 `kernel_reg` 这类文件，要区分“helper 的定义”和“helper 的调用”：
  - `OM2_CHK_STATUS / OM2_CHK_TRUE / OM2_CHK_NOTNULL / OM2_MAKE_GUARD` 的定义继续由 `interface.h` 生成
  - file handler 中保留的是调用级 DSL 包装，而不是把这些宏再声明成 stable-part

这也是当前 `ge` 实际落地时与 sample 最重要的适配点之一。

### 4.3 不应原样迁移的部分

#### 4.3.1 独立 `ModelSemantic`

当前 `ge` 已经有：

- [`om2_model_semantic.h`](/home/lenovo/code/ge/base/common/om2/codegen/om2_model_semantic.h)

因此 plan3 sample 中的独立 `semantic/model_semantic.h` 不应再作为主语义模型引入。

正确做法是：

- 让 `ProgramGenerator` 和 file handler 直接消费 `Om2Document`
- task-specific 逻辑通过现有 `TaskCodeHandler` 暴露的 semantic 获取

#### 4.3.2 sample 式单文件先行语义抽象

plan3 sample 当前主要围绕 `kernel_reg.cpp` 演化，这对验证方案很好，但在 `ge` 仓库不能直接把 sample 的语义切片照搬成正式抽象。

原因：

- sample 的语义模型是为样例最小闭包服务的
- 当前仓库已经有更完整的模型级和 task 级语义边界

---

## 5. 当前仓库中的目标分层

第二步建议把 `base/common/om2/codegen` 稳定成下面 4 层。

### 5.1 Semantic Layer

职责：

- 从 `GeModel / TaskDef / OpDesc` 提取 ready-to-render semantic

主要载体：

- [`om2_document_builder.cc`](/home/lenovo/code/ge/base/common/om2/codegen/om2_document_builder.cc)
- [`om2_model_semantic.h`](/home/lenovo/code/ge/base/common/om2/codegen/om2_model_semantic.h)
- [`task_code_handler/`](/home/lenovo/code/ge/base/common/om2/codegen/task_code_handler)

规则：

- 第二步不重写这层
- 所有 render 所需业务信息，仍然必须在这层前移完成

### 5.2 AST Infra Layer

职责：

- 提供统一代码结构表示
- 提供 DSL 构树能力
- 提供 emitter 能力
- 提供 stable-part 解析

主要载体建议为：

- `base/common/om2/codegen/ast/`
- `base/common/om2/codegen/emitter/`

规则：

- 当前的 `RawCodeStmt` 保留，但降级为兜底机制，不再作为主路径
- 主路径必须是结构 AST + 共享表达式 AST

### 5.3 Render Assembly Layer

职责：

- 按生成文件组织 AST 构树
- 连接模型级 semantic 与 task-specific semantic
- 统一完成 AST emit，产出最终 `Program` 文本内容

主要载体建议为：

- `ProgramGenerator`
- `base/common/om2/codegen/file_handler/`

推荐职责边界：

- `ProgramGenerator`
  - 继续作为唯一 codegen 主入口
  - 为每个输出文件创建 `TranslationUnit`
  - 调对应 file handler 构树
  - 调 emitter 生成最终字符串
  - 回填到 `Program`
- `file handler`
  - 面向单个文件生成 decl / function / method AST
  - 消费 `Om2Document` 和 `TaskCodeHandler` semantic
  - 负责函数粒度和文件内部实现细节

不推荐再额外引入独立 `assembler` 层或 `section handler` 层，否则容易与 `ProgramGenerator` 形成语义重复。

补充说明：

- sample 中的 file assembler 组织方式可以作为参考，但在 `ge` 当前实现里由 `ProgramGenerator` 直接承担这层薄装配职责
- 实际代码中 `GenerateKernelRegSource(...)` 直接组装：
  - `#include`
  - `namespace om2`
  - 匿名 namespace
  - stable-part 插入点
  - `Om2Model::RegisterKernels`
- 这属于“采纳 sample 的装配模式”，而不是“照搬 sample 的目录分层”

### 5.4 External Orchestration Layer

职责：

- 保持 `om2_codegen` 现有外部入口
- 调 builder / generator 主流程
- 负责文件落盘
- 负责 `.so` 编译和外部流程管理

当前主要载体：

- [`om2_codegen.cc`](/home/lenovo/code/ge/base/common/om2/codegen/om2_codegen.cc)

规则：

- 外部接口保持不变
- `emit` 职责从这里下沉到 `ProgramGenerator`
- 写盘和 `.so` 编译职责保留在这里

---

## 6. 第二步的渐进迁移策略

### 6.1 总原则

第二步不应一次性全切，应按“先基础设施、后单文件、再全量切换”的顺序推进。

推荐原则：

1. 先补 AST / DSL / emitter / stable-part 底座
2. 先迁最独立、task 依赖最少的文件
3. 保持新旧路径并存一段时间
4. 每迁一个文件，就补对应 golden 和 UT 看护

### 6.2 推荐迁移顺序

#### Phase 1：AST 基础设施落地

目标：

- 当前 `RawCodeStmt` AST 升级为可用的结构 AST / DSL / emitter

这一阶段只做基础设施，不切业务生成文件。

退出条件：

- AST 节点和 DSL 有独立 UT
- `CppEmitter` 能稳定发射结构 AST
- stable part 能独立验证

#### Phase 2：收口 ProgramGenerator 与 file handler 边界

原因：

- 先把 assemble / emit 主入口和 `ProgramFile` 产物形态收好，后续文件迁移边界才稳定
- 这一步已经在当前仓库先落地，真实文件尚未切换到 AST 主路径

迁移方式：

- 让 `ProgramGenerator` 成为唯一内部 codegen + emit 主入口
- 定义 `file_handler` 接口与接入边界
- 保持真实文件生成逻辑先不迁移

#### Phase 3：先迁 `kernel_reg`

原因：

- 它是当前最适合先迁的文件
- 结构上相对独立
- plan3 sample 已经有较完整参考
- 很多 stable helper 正好集中在这个文件

迁移方式：

- 新增 `KernelRegFileHandler`
- 新增 `Om2ModelFileHandler` 承接跨文件共享的 `Om2Model` 成员 `VarRef`
- 由 `ProgramGenerator` 直接负责该文件的 `TranslationUnit` 根构造和 emit
- `ReadBinaryFileToBuffer / GenerateJsonFile` 作为 stable-part 插入
- `ChkStatus / ChkTrue / MakeGuard` 作为调用包装复用 `interface.h` 中的既有定义
- 生成结果继续对齐当前 `ProgramGeneratorUt` baseline

这一阶段最适合作为第二步的首个打样文件。

#### Phase 4：迁 `interface.h`

原因：

- 结构性强，适合 AST 表达
- 类定义、字段、方法声明都很适合验证结构 AST 的收益

这一阶段能进一步验证：

- `ClassDecl`
- `FieldDecl`
- `MethodDecl`
- `ExternBlockDecl`
- macro / stable part 的边界

#### Phase 5：迁 `resources.cpp` 与 `args_manager.cpp`

原因：

- 这两个文件模型级 semantic 比较重
- 对 task-specific render 依赖相对较弱
- 适合验证 `Om2Document` 到 AST DSL 的直接消费链路

#### Phase 6：最后迁 `load_and_run.cpp`

原因：

- 这是最复杂的文件
- 它同时依赖：
  - model io
  - args table
  - task distribute
  - task helper
  - AICPU 扩展逻辑

放到最后可以避免在 AST 基础能力还不稳定时过早进入最复杂路径。

### 6.3 为什么不建议一开始就迁 `load_and_run.cpp`

因为当前最大风险不是“能不能表达 task 分发”，而是：

- AST 节点闭包是否足够
- DSL 是否顺手
- stable part 边界是否合理
- file assembler 的组织是否稳定

这些问题更适合在 `kernel_reg` 和 `interface.h` 上先打磨清楚。

---

## 7. 关键设计决策

### 7.1 `ProgramGenerator` 继续作为唯一 codegen 主入口

第二步中，`ProgramGenerator` 不应被拆成“ProgramGenerator + assembler”两层语义重复结构。

理由：

- 当前 UT 和调用链都围绕它
- 文件级渐进切换需要稳定入口
- 单独引入 `assembler` 容易造成职责重复

推荐演进：

- Phase 1-2：`ProgramGenerator` 内部完成 AST 根构造和 emit 收口
- Phase 3-5：迁一个文件，新增一个 file handler，替一个生成函数
- 迁移完成后，`ProgramGenerator` 继续保留类名和主入口语义，但内部成为 AST/DSL 驱动实现

### 7.2 `om2_codegen` 保持外部流程入口不变

第二步不建议把 `om2_codegen` 整体并入 `ProgramGenerator`。

推荐边界：

- `ProgramGenerator`
  - 消费 semantic
  - 构造 AST
  - emit 最终源码字符串
  - 回填 `Program`
- `om2_codegen`
  - 调用 builder / generator
  - 写文件
  - 编译 `.so`
  - 保持外部入口和生命周期不变

这样做的好处是：

- 对外接口不变
- `.so` 编译流程不变
- codegen 核心与构建执行职责仍然清晰分离

### 7.3 `TaskCodeHandler` 继续保留

第二步不建议把 task-specific 逻辑从 `TaskCodeHandler` 中移除。

原因：

- 第一阶段已经证明它是合理的 task family semantic owner
- `load_and_run.cpp` 的 distribute/helper 仍需要 task family 视角
- 如果第二步重做 task-specific owner，会把 decouple 成果破坏掉

推荐做法：

- `TaskCodeHandler` 继续持有 task semantic
- AST 侧只增加面向 DSL 的 render helper 或 AST render 接口

### 7.4 RawCode 只作为兜底，不作为主路径

第二步不能把 plan3 错误地实现成“把现在的字符串搬进更多 `RawCodeStmt`”。

必须明确：

- 主路径是结构 AST / 表达式 AST
- `RawCodeStmt` 只在极少数确实不值得建节点的场景兜底
- 稳定块优先通过 `StablePartDecl` 承载，而不是直接塞 raw string

### 7.5 StablePart 的准入标准必须收紧

并不是所有静态代码都该进 stable part。

推荐规则是：

1. 先以 `om2-codegen-discussion/plan/plan3-ast-only/` 中已经明确判定的条目为准
2. `current_codegen_output_analysis_model_0` 只作为“静态 / 动态”分析输入，不直接决定 stable-part
3. 凡是 discussion 中未明确判定的项，默认按“静态可变”处理，优先走结构 AST，迁到对应文件时再复核

只有满足下面条件的内容，才允许进入 stable part：

1. 与模型语义无关
2. 不包含应留在结构 AST 中的签名 / 声明 / 骨架
3. 已经证明没有继续结构化收益
4. 已在 discussion 中给出明确的长期稳定判断，或在文件迁移阶段补充完成该判断

像这些内容应优先 AST 化，而不是 stable part 化：

- class / method 外层结构
- file 顶层骨架
- namespace 层级
- 成员声明和函数签名

---

## 8. 需要新增或调整的目录建议

下面给的是建议结构，不要求一次性全部建完，但推荐按这个方向演进：

```text
base/common/om2/codegen/
  ast/
    ast_context.h
    ast_nodes.h
    ast_nodes.cc
    ast_build_context.h
    ast_build_context.cc
  emitter/
    code_emitter.h
    cpp_emitter.h
    cpp_emitter.cc
    stable_parts/
      stable_part_provider.h
      stable_part_provider.cc
  file_handler/
    kernel_reg_file_handler.cc
    interface_file_handler.cc
    resources_file_handler.cc
    args_manager_file_handler.cc
    load_and_run_file_handler.cc
```

说明：

- `ProgramGenerator` 继续放在现有位置
- 不建议额外新增独立 `assembler/` 目录
- `file_handler/` 也可以按仓库风格调整命名，但建议明确表达“按文件拆分实现”

---

## 9. 验证策略

### 9.1 基础设施 UT

新增一组专门覆盖 AST/DSL/emitter/stable-part 的 UT，避免所有回归都依赖 full-file golden。

建议覆盖：

- AST 节点构造
- DSL 构树
- emitter 输出
- stable part provider
- file structure builder

### 9.2 现有 golden 继续保留

当前 `ProgramGeneratorUt.*` 已经是很好的迁移看护，不应废弃。

第二步中，每迁一个文件，都要确保：

- 对应生成输出和当前 golden 对齐
- 不因为 AST 迁移而改变代码行为

### 9.3 新增文件级 UT

建议为每个先迁移的文件补单独 UT：

- `KernelRegFileAssemblerUt`
- `InterfaceFileAssemblerUt`
- `ResourcesFileAssemblerUt`
- `ArgsManagerFileAssemblerUt`
- `LoadAndRunFileAssemblerUt`

这些测试既可以比 full-file golden，也可以对局部结构做更细颗粒断言。

### 9.4 回归基线

在第二步中，至少应继续稳定覆盖：

- `Om2CodegenUt.*`
- `Om2DocumentBuilderUt.*`
- `ProgramGeneratorUt.*`

其中：

- `Om2DocumentBuilderUt.*` 证明 semantic 基线没被破坏
- `ProgramGeneratorUt.*` 证明新 render 层保持旧输出

---

## 10. 主要风险与控制策略

### 10.1 风险一：第二步侵入 semantic 层

表现：

- 在 AST 迁移过程中又回头新增第二套 semantic
- 把 `CodegenSession` 做成业务状态中心

控制策略：

- 明确规定语义唯一来源是 `Om2Document + TaskCodeHandler`
- AST 层不允许直接查图

### 10.2 风险二：AST 设计过度

表现：

- 一开始就试图覆盖未来所有语言和所有语法
- AST 节点膨胀过快

控制策略：

- 只补当前 5 文件真实需要的最小闭包
- 按文件迁移反推 AST 能力，而不是先做“大而全 AST”

### 10.3 风险三：StablePart 滥用

表现：

- 把大量“当前静态但未来可能调整”的结构也塞进 stable part

控制策略：

- 稳定性不够的代码必须 AST 化
- stable part 只收真正长期稳定的块

### 10.4 风险四：过早迁移最复杂文件

表现：

- AST 底座未稳就直接进入 `load_and_run.cpp`

控制策略：

- 先迁 `kernel_reg`
- 再迁 `interface`
- 最后迁 `load_and_run`

---

## 11. 推荐结论

综合当前仓库状态与 `plan3` 的探索结果，推荐结论如下：

1. 第二步采用适配式迁移，而不是平移式重建。
2. 当前 `Om2Document + TaskCodeHandler` 是语义唯一来源，不再引入新的主语义模型。
3. `plan3` 中可高复用迁移的核心资产是：
   - AST nodes
   - `AstBuildContext`
   - `StablePart`
   - `CppEmitter`
   - per-file handler 组织方式
4. `ProgramGenerator` 继续保留为唯一 codegen 主入口，并吸收 AST 组装与 emit 职责。
5. `om2_codegen` 保持外部入口、写盘和 `.so` 编译流程不变。
5. 迁移顺序建议为：
   - AST infra
   - `kernel_reg`
   - `interface`
   - `resources` / `args_manager`
   - `load_and_run`

最终要实现的不是“再造一套 plan3 sample”，而是：

> 让当前 OM2 codegen 在已完成 semantic decouple 的基础上，继续完成 render AST/DSL 化，并把 plan3 中已经验证过的结构能力正式落到主仓库里，同时保持 `om2_codegen` 外部行为不变。

---

## 12. 后续文档关系

本文档是第二步的架构迁移提案，不直接替代现有分步计划。

推荐后续文档关系如下：

- `semantic_data_structure_design.md`
  - 继续描述第一步后的 semantic 基线
- `step_by_step_refactoring_plan.md`
  - 继续记录第一步的已落地步骤与开发计划
- `plan3_ast_dsl_migration_proposal.md`
  - 描述第二步总方案
- 后续可新增一份第二步专用实施计划
  - 专门拆 AST infra 和按文件迁移步骤

也就是说，本文档回答的是：

- 第二步应该怎么定义
- plan3 哪些东西该搬
- 当前仓库该怎样接住它

而不是直接展开到逐 Step 的开发清单。
