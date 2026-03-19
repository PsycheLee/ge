# OM2 Codegen 重构方案形成过程记录

## 1. 文档目的

本文记录 `base/common/om2/codegen` 重构方案从初始想法到最终收敛版本的形成过程，重点说明：

1. 初始问题是什么。
2. 方案经历了哪些关键调整。
3. 哪些路线被采纳，哪些被否决。
4. 当前冻结版本的边界是什么。

本文不是最终设计稿替代品。最终方案以：

- [`om2_codegen_refactor_design.md`](/home/xiezhengkai/gitcode/ge/docs/om2/design/om2_codegen_refactor_design.md)
- [`om2_codegen_refactor_plan.md`](/home/xiezhengkai/gitcode/ge/docs/om2/design/om2_codegen_refactor_plan.md)

为准。

## 2. 初始背景与问题定义

最初讨论从当前 `ProgramGenerator` 的两个核心痛点开始：

1. 同一输出文件的 codegen 逻辑分散在多个位置。
   - 一个文件或一个代码块的生成逻辑可能散落在 `ProgramGenerator`、多个 helper、多个 `TaskCodeGenerator` 中。
   - 修改一处语义，常常要同步修改多处字符串拼接代码。

2. 业务逻辑与 codegen 逻辑强耦合。
   - 当前实现往往是边分析边拼代码。
   - 缺少稳定的中间语义表示，导致代码难读、难测、难扩展。

这一阶段已经确定的硬约束有两条：

1. 最终生成产物要尽量与当前保持一致，现有结果看护 UT 继续作为兼容性基线。
2. 允许重构内部架构，`ProgramGenerator` 不要求原样保留。

## 3. 第一轮方向：模板化 codegen

最初提出的方向是引入模板，将稳定静态代码收进模板文件，只对动态部分做填坑。

这一轮达成的共识：

1. “先做业务处理，再统一 codegen”是正确方向。
2. 模板适合承载稳定文件骨架。
3. 动态部分不适合全部塞进模板。

这一轮否掉的做法：

1. 上层业务代码直接操作 `ReplaceAll(...)`。
   - 结论：这只是把 `stringstream` 换成另一种低层字符串操作，提升有限。
   - 后续收敛为：`ReplaceAll` 若存在，只允许藏在 `TemplateRenderer` 内部。

2. 模板承担全部动态逻辑。
   - 结论：复杂循环、分支、task 差异逻辑仍应留在 C++ renderer 中。

因此，模板的定位被收敛为：

1. 文件级模板只负责骨架。
2. 复杂动态 section 由 renderer 生成。
3. 模板不承担业务分析职责。

## 4. 第二轮调研：自动融合可借鉴什么

为验证“模板化”是否合适，对自动融合的 codegen 机制做了专门调研，重点看了：

- `ascir_builtin_ops.cpp`
- `v1_ascir_codegen_impl.h`
- `pow.h`
- `ascendc_api_registry.cpp`

调研后形成的结论：

1. 自动融合主链路并不是“外部模板文件 + 占位符替换”。
2. 它真正值得借鉴的是“静态代码资产化”：
   - 将稳定静态代码片段独立存放。
   - 构建期转成字符串。
   - codegen 时按需拼入产物。

3. 它不值得照搬的是重型注册体系：
   - per-op impl
   - registry
   - capability 查询

因此方案从“模板为核心”进一步收敛为：

1. 文件骨架用模板。
2. 稳定 helper 用静态片段资产。
3. 不引入自动融合那套 registry 驱动架构。

## 5. 第三轮收敛：资产组织方式

在确认模板与静态片段都需要后，方案继续收敛到资产目录组织方式。

初始想法：

1. 所有资产放在一个 `assets/` 目录中。

后续调整：

1. `assets/` 下拆成两个子目录：
   - `assets/templates/`
   - `assets/snippets/`

2. 资产 ID 也随之拆分：
   - `TemplateId`
   - `SnippetId`

这样做的原因：

1. 文件骨架模板与静态 helper 片段职责不同。
2. 目录、类型、接口三层都应体现这种差异。
3. renderer 调用时可以显式区分：
   - `GetTemplate(...)`
   - `GetSnippet(...)`

这一轮还确定了：

1. 资产不在运行时读文件。
2. 采用构建期转 raw string 的方式。
3. 不引入第三方模板引擎。

## 6. 第四轮收敛：去掉 AST 中转层

中途方案里一度保留过“中间模型 -> 渲染 -> AST/Emitter/RAW_CODE_STMT”的描述。

用户随后明确提出：

1. 不想再保留 AST 中转层。
2. 希望最终路径直接是文件文本输出。

因此方案被明确改成：

1. `Om2DocumentBuilder -> FileRenderer -> ProgramWriter -> 输出文件`
2. 不再依赖 AST/Emitter/`RAW_CODE_STMT` 作为新主路径。

这一轮之后，AST 相关内容只保留在两类位置：

1. 明确写明“新方案不再依赖 AST”的约束描述。
2. 双轨迁移阶段对旧链路的退场说明。

后续又做过一次清理，把目录树中残留的 `ast_lowering.*` 也移除了。

## 7. 第五轮收敛：task 逻辑如何拆

围绕 task 级 codegen，方案经历了三次明显调整。

### 7.1 第一版：`TaskCodeContributor`

最开始的想法是引入 `TaskCodeContributor`，让不同 task 贡献自己的代码片段。

很快发现问题：

1. 如果 `Contribute()` 直接返回 `std::vector<std::string>` 之类的代码片段，本质上还是在 contributor 里拼串。
2. 这不满足“contributor 只做业务语义”的目标。

### 7.2 第二版：`TaskSemanticContributor` + `TaskFragmentRenderer`

于是方案改成：

1. `TaskSemanticContributor`
   - 只产出语义对象。
2. `TaskFragmentRenderer`
   - 只负责把语义对象渲染成代码。

这版职责更清楚，但类数量翻倍，task family 多了以后组织成本偏高。

### 7.3 最终版：`TaskTypeCodegenHandler`

最终方案收敛成一个 task family handler，提供两个入口：

1. `Contribute(...)`
   - 只做语义提取。
2. `Render(...)`
   - 只做代码渲染。

选择这一版的原因：

1. 同一 task family 的语义和渲染分派键完全一致。
2. 放在同一个类里可以减少重复注册和重复组织。
3. 职责边界仍然可以通过方法和调用时机保证。

同时明确否决了两件事：

1. `Contribute()` 里拼串。
2. 让 handler 提供不必要的 `GetTaskType()` 自描述接口。

## 8. 第六轮收敛：task 语义结构如何建模

这部分是整个方案里最关键的一轮调整。

### 8.1 第一版问题：过度偏向 `KernelTask`

最初扩出来的 `TaskSemanticContribution` 是一个 kernel-heavy 大结构，里面放了：

1. launch
2. args table entry
3. input/output/workspace addrs
4. AICPU ext info
5. snippet 依赖

对 `KernelTask` 家族是合理的，但对：

1. `FUSION_START`
2. `FUSION_END`
3. `END_GRAPH`
4. 后续要补齐的 `MEMCPY/HCCL/STREAM_SWITCH/...`

都不合理。

### 8.2 第二版：`header + payload`

后来改成：

1. `TaskSemanticHeader`
2. family-specific payload

这样已经比大一统结构好很多，但仍有一个问题：

1. `task_type` 和 payload 仍可能出现非法组合。

例如：

1. `task_type = MODEL_TASK_END_GRAPH`
2. payload 却装了 `KernelTaskSemantic`

### 8.3 最终版：family-specific contribution variant

最终收敛为：

1. `TaskSemanticHeader`
2. `KernelTaskContribution`
3. `FusionBoundaryTaskContribution`
4. `EndGraphTaskContribution`
5. `std::variant<...>`

这一版的优点：

1. 类型系统直接防止非法组合。
2. 每个 family 只承载自己真实需要的字段。
3. 后续新增 `MemcpyTaskContribution`、`HcclTaskContribution` 时，只需扩展 variant。

因此，当前 task 语义模型的核心原则被固定为：

1. 不再使用单个 kernel-heavy 大结构承载所有 task。
2. 按 task family 建 contribution variant。

## 9. 第七轮收敛：`ArgsTable` 归属

在一次 review 中发现，`ArgsTable` 的职责边界此前不够清晰：

1. 文档一方面保留独立 `ArgsTableAnalyzer`。
2. 另一方面又让 task handler 产出 `args_table_entry`。

这会导致同一语义有两个 owner。

最终收敛为：

1. `ArgsTableEntrySemantic` 的唯一 owner 是 task handler。
2. 需要 args table 的 task 在 `Contribute()` 中产出 entry。
3. `TaskLaunchAnalyzer` 在遍历 task 时聚合全局 `ArgsTableSemantic`。
4. 不再保留独立的 `ArgsTableAnalyzer`。

这一步的意义很大：

1. 避免重复建模。
2. 让 task 级 args 语义与 task 本身保持一致来源。

## 10. 第八轮收敛：文件级渲染与 task 渲染边界

在讨论过程中又进一步明确了一件事：

1. 不是所有代码都走 task handler render。

最终职责边界固定为三层：

1. task 特有代码
   - 由 `TaskTypeCodegenHandler::Render()` 负责
   - 例如 task launch、task distribute 片段

2. 文件级公共动态块
   - 由文件级 renderer / fragment renderer 负责
   - 例如：
     - `Run/RunAsync` 骨架
     - kernel register 主体
     - args manager 主体
     - resource 初始化主体

3. 静态 helper
   - 由 snippet 资产提供
   - 由文件级 renderer 统一装配

因此，task handler 的定位被固定为：

1. 只负责 task 差异化部分。
2. 不是整份文件的总 renderer。

## 11. 第九轮收敛：多语言扩展性的表述

讨论后期又专门分析过，当前 semantic 是否已经足以同时支持 Python 和 C++。

最终共识不是“当前已经天然双语言”，而是：

1. 当前设计对未来双语言扩展友好。
2. 但中间模型中仍混有少量 C++/当前 runtime 绑定信息。
3. 目前更准确的说法应是：
   - 方案可演进到多语言
   - 不是已经完全语言无关

识别出的三类字段如下：

1. 纯 semantic
   - `RuntimeResourceSemantic`
   - `ModelIoSemantic`
   - `ArgsTableSemantic`
   - `AddrSemantic`
   - `AicpuExtInfoSemantic`

2. 半 semantic、半 C++ 绑定
   - `KernelRegistrySemantic` 中的 handle 索引
   - `LaunchCallSemantic`
   - `TaskSemanticHeader.required_snippets`

3. 更适合下沉到 renderer 的字段
   - `distribute_func_name`
   - `runtime_api_name`

因此多语言扩展的最终表述收敛为：

1. 当前先服务 C++ 主链路。
2. 若未来正式支持 Python，可新增语言专属 render model。
3. 不在本轮为了 Python 过度抽象。

## 12. 第十轮收敛：文档路径与目录规范

文档存放路径也经历过一轮收敛，最终固定在：

- [`docs/om2/design/om2_codegen_refactor_design.md`](/home/xiezhengkai/gitcode/ge/docs/om2/design/om2_codegen_refactor_design.md)
- [`docs/om2/design/om2_codegen_refactor_plan.md`](/home/xiezhengkai/gitcode/ge/docs/om2/design/om2_codegen_refactor_plan.md)
- [`docs/om2/design/om2_codegen_refactor_review.md`](/home/xiezhengkai/gitcode/ge/docs/om2/design/om2_codegen_refactor_review.md)

中途还做过一次修正：

1. 将 plan 中残留的 `docs/es/design/...` 路径改回 `docs/om2/design/...`

## 13. Review 驱动的修正过程

方案成稿后，额外做过多轮 review，主要修正了以下问题。

### 13.1 已被采纳并落实的修正

1. 去掉 AST 中转层相关残留。
   - 删除目录示意中的 `ast_lowering.*`

2. 去掉独立 `args_table_analyzer.*`
   - 与 “task handler 贡献 entry，`TaskLaunchAnalyzer` 聚合” 的设计保持一致

3. 明确 `Om2Document` 构建完成后为只读对象

4. 统一文档中的字段名、伪代码和目录树
   - 清理旧模型残留
   - 修正 builder 伪代码中旧字段名

5. 在 plan 中补齐 `args_manager.cpp` 的独立迁移 task

6. 在 plan 中显式写明：
   - `resources.cpp`
   - `interface.h`
   在 `Task 14` 中一并迁移，不单独拆 task

### 13.2 被保留观察、但本轮不继续收敛的点

1. `distribute_func_name` / `runtime_api_name`
   - 当前只服务 C++，task 也很少，暂时保留
   - 若未来 task 类型继续增多或引入 Python，再考虑改为 enum + renderer 查表

2. 多语言扩展
   - 只作为后续跟踪项
   - 不反向驱动本轮 C++ 方案复杂化

## 14. 最终冻结版本的核心结论

经过上述多轮收敛，当前冻结版本的核心结论如下：

1. 新主路径不再经过 AST/Emitter。
2. 新主路径是：
   - `Om2DocumentBuilder -> FileRenderer -> ProgramWriter`

3. 资产体系固定为：
   - `assets/templates/`
   - `assets/snippets/`
   - `TemplateId`
   - `SnippetId`

4. task 处理单元固定为：
   - `TaskTypeCodegenHandler`
   - `Contribute()`
   - `Render()`

5. task 语义模型固定为：
   - `TaskSemanticHeader`
   - family-specific contribution
   - `std::variant<...>`

6. `ArgsTableEntrySemantic` 的唯一 owner 是 task handler；
   `TaskLaunchAnalyzer` 负责聚合全局 `ArgsTableSemantic`

7. task handler 只负责 task 差异化部分；
   文件级公共部分由 file renderer / fragment renderer 负责

8. 当前方案以 C++ 主链路为目标，允许未来扩展多语言，但不以此为本轮主目标

## 15. 当前状态判断

到当前版本为止，方案已经完成了从“想法讨论”到“实现基线”的转变。

更准确地说：

1. 方案已足以指导第一阶段代码落地。
2. 剩余讨论点更多属于实现期细化，而非架构方向未定。
3. 后续若继续推进，下一步应直接进入代码骨架落地，而不是继续大范围重写设计。
