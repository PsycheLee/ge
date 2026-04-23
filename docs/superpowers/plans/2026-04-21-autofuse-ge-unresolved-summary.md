# GE / graph-autofusion 未定义符排障总结（2026-04-21）

## 1. 当前问题

GE 仓最终执行 `build.sh --ge_compiler` 时，链接阶段仍然报 `libaihac_autofusion.so` 的未定义符。当前最核心的一组 unresolved 是：

- `af::AscNodeAttr::Create(ge::Operator&)`
- `af::AscNodeAttr::CreateImpl(ge::Operator&)`
- `af::AscGraph::CreateAxis(std::string const&, ge::Expression const&)`
- `af::AscTensorAttr::GetTensorAttrPtr(ge::Operator*, unsigned int)`
- `af::AscGraph::AddNode(ge::Operator&)`
- `ascgen_utils::IsScalarInput(std::vector<ge::Expression> const&)`

用户已经明确了目标：

- **按最终编译/链接报错做最小修改**
- **GE 仓尽量不动，优先修 graph-autofusion 仓和已安装 cann 包头文件**
- **不是所有 `ge::Expression` 都要收口成 `af::Expression`，只改真正导致 unresolved 的接口**
- **当前上下文太长，先把问题总结成文档，clear 后继续定位**

---

## 2. 已确认的根因方向

### 2.1 本质不是 provider 缺实现，而是 consumer 侧把签名编成了 `ge::` 版本

当前 unresolved 的共同特征是：

- provider 实现实际在 AF 私有库里
- 但 consumer 编译出来的符号签名仍然是 `ge::Operator` / `ge::Expression`
- 所以最终 GE 链接器在拉 `libaihac_autofusion.so` 时，找不到对应的 `ge::` 版本 provider

也就是说，问题核心不是“库没链上”，而是：

> **AF/GE 桥接头把某些 API 的入参类型落成了 `ge::*`，导致 ABI 签名错位。**

### 2.2 `Expression`、`Operator`、`OutDataAnchor` 三类桥接不能一刀切

已经验证：

- `Operator` 相关 unresolved 明显应该收口到 AF 私有类型
- `OutDataAnchor` / `OutDataAnchorPtr` 不能简单全删桥接，否则现有代码会直接编译失败
- `Expression` 更不能全量替换，用户已明确要求只按报错最小改

也就是说：

- `Operator`：大概率必须从 `ge::Operator` 收口到 `af::Operator`
- `OutDataAnchorPtr`：目前仍有 consumer 依赖，需要保留某些桥接
- `Expression`：不能全局暴力收口，只能围绕具体 unresolved 点判断

---

## 3. 关键事实与当前结论

### 3.1 `af::Expression` / `af::Operator` / `af::OutDataAnchor` 的定义位置

用户已明确提供：

- `af::Expression` 定义在：
  - `graph-autofusion/autofuse/inc/graph_metadef/graph/symbolizer/symbolic.h`
  - 已经开放到 cann 包
- `af::Operator` 定义在：
  - `graph-autofusion/autofuse/inc/graph_metadef/external/graph/operator.h`
  - 最初未开放到 cann 包
- `af::OutDataAnchor` 定义在：
  - `graph-autofusion/autofuse/inc/graph_metadef/graph/anchor.h`
  - 最初未开放到 cann 包

### 3.2 graph-autofusion 仓已补齐 install + xml 打包

已经在 AF 仓补过下面两个头的安装与打包：

- `inc/graph_metadef/external/graph/operator.h`
- `inc/graph_metadef/graph/anchor.h`

涉及文件：

- `graph-autofusion/autofuse/CMakeLists.txt`
- `graph-autofusion/scripts/package/module/ascend/AutofuseBackend.xml`

这一步已经完成，用户也已重新出过包、装过包、并多轮验证过。

### 3.3 真正生效的安装头不是 `include/autofuse/ascir/...`，而是 `include/autofuse/graph_metadef/...`

这是本轮定位里最关键的结论之一。

之前一度直接 patch 了 cann 包中的：

- `include/autofuse/ascir/ascendc_ir/ascendc_ir_core/ascendc_ir_def.h`
- `include/autofuse/ascir/ascendc_ir/ascendc_ir_core/ascendc_ir.h`

但最终 GE compiler 链路仍然生成 `ge::Operator` / `ge::Expression` 版本的 unresolved。

后续排查确认：

> **GE 实际优先吃的是：**
>
> - `include/autofuse/graph_metadef/graph/ascendc_ir/ascendc_ir_core/ascendc_ir_def.h`
> - `include/autofuse/graph_metadef/graph/ascendc_ir/ascendc_ir_core/ascendc_ir.h`

所以后续如果继续 patch 已安装 cann 包，重点必须放在这套 `graph_metadef/...` 头上。

---

## 4. 关键头文件与桥接点

### 4.1 `ascendc_ir_def.h`

当前关注文件：

- 已安装头：
  - `/home/xingzhixiong/Ascend/20260415/cann-9.0.0/include/autofuse/graph_metadef/graph/ascendc_ir/ascendc_ir_core/ascendc_ir_def.h`
- 源头文件：
  - `graph-autofusion/autofuse/inc/graph_metadef/graph/ascendc_ir/ascendc_ir_core/ascendc_ir_def.h`

这里是很多类型桥接的源头。原先在 `AUTOFUSE_USE_GE_METADEF` 分支里，有类似：

- `using ge::Operator;`
- `using ge::OutDataAnchor;`
- `using ge::Expression;`

这会直接影响很多 AF API 最终编译出来的函数签名。

### 4.2 `ascendc_ir.h`

当前关注文件：

- 已安装头：
  - `/home/xingzhixiong/Ascend/20260415/cann-9.0.0/include/autofuse/graph_metadef/graph/ascendc_ir/ascendc_ir_core/ascendc_ir.h`
- 源头文件：
  - `graph-autofusion/autofuse/inc/graph_metadef/graph/ascendc_ir/ascendc_ir_core/ascendc_ir.h`

这里也存在 GE/AF 类型桥接，包括：

- `using ge::Operator;`
- `using ge::OutDataAnchor;`
- `using ge::OutDataAnchorPtr;`
- 以及其他 `Node` / `ComputeGraph` / `OpDesc` 等桥接

已经验证：

- `OutDataAnchorPtr` 不能随便删
- 否则会引发 `ascend_graph_code_dumper.h` 等 consumer 的编译错误

---

## 5. 已做过的修改与结果

### 5.1 仓内改动：为 cann 包补开放头

已在 graph-autofusion 仓完成：

1. `autofuse/CMakeLists.txt`
   - 新增 `operator.h` 和 `anchor.h` 的 install
2. `scripts/package/module/ascend/AutofuseBackend.xml`
   - 新增 `operator.h` 和 `anchor.h` 的 xml 白名单

结果：

- 这两个 AF 私有类型定义头已经能进 cann 包
- 但 unresolved 仍未彻底解决，说明问题进一步落在桥接头落签名方式上

### 5.2 直接 patch cann 包头：先改了 `ascir/...`，效果不够

曾直接修改：

- `include/autofuse/ascir/ascendc_ir/ascendc_ir_core/ascendc_ir_def.h`
- `include/autofuse/ascir/ascendc_ir/ascendc_ir_core/ascendc_ir.h`

做过的动作包括：

- 去掉 `using ge::Operator`
- 去掉 `using ge::OutDataAnchor`
- 一度也去掉 `using ge::Expression`
- 在 `ascendc_ir.h` 里补回 `using ge::OutDataAnchorPtr`

结果：

- 单点上看似有帮助
- 但最终确认 GE 真正优先吃的不是这套头，所以这条线不足以解决最终问题

### 5.3 继续 patch 真正生效的 `graph_metadef/...` 头

后续转向真正生效的安装头：

- `include/autofuse/graph_metadef/graph/ascendc_ir/ascendc_ir_core/ascendc_ir_def.h`
- `include/autofuse/graph_metadef/graph/ascendc_ir/ascendc_ir_core/ascendc_ir.h`

做过的动作包括：

- 尝试去掉 `using ge::Operator`
- 尝试去掉 `using ge::OutDataAnchor`
- 尝试去掉 `using ge::Expression`
- `ascendc_ir.h` 中保留 / 补回 `using ge::OutDataAnchorPtr`
- 将 `ascendc_ir_def.h` 的 include 从 `graph/operator.h` 调整尝试为 `external/graph/operator.h`
- 因编译失败，又把 `using ge::Expression` 补回

结果：

- 编译错误进一步暴露，说明“简单删别名”不是完整解法

---

## 6. 近期暴露出的新编译错误

在 patch 真正生效的 `graph_metadef/...` 头之后，重新编 `aihac_autofusion` 时出现过一批新的编译错误，典型包括：

- `expected ')' before 'expr_other'`
- `Expression does not name a type`
- `af::Operator has not been declared`
- `Operator does not name a type`
- `af::OutDataAnchorPtr is not a member of af`
- `af::AscOpOutput` 无成员 `op_`

这些错误说明：

1. **`Expression` 不能直接从桥接里删掉**
   - 否则很多现有声明连名字都解析不了
2. **`Operator` 的 AF 定义虽然开放进包了，但 include/命名解析链还未完全打通**
   - 不能只删 `using ge::Operator`，还要保证 `af::Operator` 在消费点可见
3. **`OutDataAnchorPtr` 至少现在还必须保留桥接**
   - 否则现有 AF 头上的 consumer 直接崩
4. **当前问题已经不是单个别名能解释的程度**
   - 需要重新梳理“哪些声明真的应该落到 AF 类型、哪些只是为了兼容现有 GE 模式写法”

---

## 7. 关键 provider / consumer 证据

### 7.1 `ascgen_utils::IsScalarInput` 的 provider 签名已经确认是 AF 版本

已确认的安装头：

- `/home/xingzhixiong/Ascend/20260415/cann-9.0.0/include/autofuse/common/common_utils.h`

其中声明是：

```cpp
bool IsScalarInput(const std::vector<af::Expression> &repeats);
```

这说明如果 GE 侧 consumer 最终还在引用：

```cpp
ascgen_utils::IsScalarInput(std::vector<ge::Expression> const&)
```

那么问题一定在 consumer 编译阶段的桥接落型，而不是 provider 缺实现。

### 7.2 `broadcast_backward_pass.cpp` 只是一个 consumer 例子，不能据此全局替换 `Expression`

文件：

- `ge/compiler/graph/optimize/autofuse/autofuse/post_process/pass/broadcast_backward_pass.cpp`

这里曾尝试把某些 `vector<ge::Expression>` 改成 `vector<af::Expression>`。

用户已明确纠偏：

> 不是所有 ge 侧的 expression 都要收口到 af::expression，要看具体用的是哪个接口，建议直接根据编译结果来最小修改。

因此后续继续定位时，不能采用“全局把 GE Expression 改成 AF Expression”的策略。

---

## 8. 当前最可信的判断

截至现在，最可信的判断是：

### 判断 1

`libaihac_autofusion.so` 最终 unresolved 的主因，仍是 `ascendc_ir_def.h` / `ascendc_ir.h` 中的 AF/GE 类型桥接把部分 API 签名编成了 `ge::*` 版本。

### 判断 2

这不是“把所有 `using ge::Xxx` 都删掉”就能解决的问题，因为：

- 现有 consumer 还依赖某些别名继续编译
- `Expression` / `OutDataAnchorPtr` 这类类型具有“语义桥接 + 兼容性桥接”双重作用

### 判断 3

真正应该继续做的是：

- 不再盲删桥接别名
- 回到 unresolved 对应的**具体函数声明源头**
- 一个个确认这些声明是在哪个头里、借助哪个别名，被编译成了 `ge::Operator` / `ge::Expression`
- 然后只改那一层最小桥接

也就是说，后续更像是：

> **“从 unresolved 反向追声明源头”**
>
> 而不是继续做“头文件大面积桥接清洗”。

---

## 9. clear 后建议的继续排查顺序

建议 clear 后，严格按下面顺序继续：

### 步骤 1：先固定证据，不要立刻再改头

先重新确认下面几件事：

1. `libaihac_autofusion.so` 当前 unresolved 全量列表
   - 用 `nm -D --undefined-only` + `c++filt`
2. 每个 unresolved 对应的声明源头在哪个头文件
   - 特别是：
     - `AscNodeAttr::Create`
     - `AscNodeAttr::CreateImpl`
     - `AscGraph::CreateAxis`
     - `AscTensorAttr::GetTensorAttrPtr`
     - `AscGraph::AddNode`
     - `ascgen_utils::IsScalarInput`
3. 这些声明在当前预处理结果里，最终到底落成了什么类型
   - 尽量查看预处理结果或最小编译单元，而不是继续猜

### 步骤 2：只针对 unresolved 对应声明做“落型”排查

对每个 unresolved，回答这三个问题：

1. 这个函数的声明原文是什么？
2. 这个声明里用到的 `Operator` / `Expression` 是通过哪个 `using` 或 include 落成当前类型的？
3. provider 实现签名到底是什么？

只要 consumer 声明签名和 provider 实现签名一一对上，问题就能逐个消掉。

### 步骤 3：优先考虑“局部声明改名”而不是“全头桥接改造”

如果某个 unresolved 只涉及 1~2 个具体 API，优先尝试：

- 在对应声明点直接使用 `af::Operator` / `af::Expression`
- 或仅在最小头层级引入局部桥接

而不是继续在 `ascendc_ir_def.h` / `ascendc_ir.h` 里删一大片 `using`。

### 步骤 4：把 `OutDataAnchorPtr` 视为特殊兼容点

已知：

- `OutDataAnchorPtr` 删掉会引发额外编译错误

因此 clear 后继续排查时，默认把它当作：

- **当前不能随便动的兼容桥接**

先不要再把它作为首要清理对象。

---

## 10. 当前需要重点查看的文件

### GE 仓 consumer / 报错相关

- `compiler/graph/optimize/autofuse/autofuse/post_process/pass/broadcast_backward_pass.cpp`
- 其他直接触发上述 unresolved 的 `aihac_autofusion` 源文件

### AF / 安装头桥接核心

- `graph-autofusion/autofuse/inc/graph_metadef/graph/ascendc_ir/ascendc_ir_core/ascendc_ir_def.h`
- `graph-autofusion/autofuse/inc/graph_metadef/graph/ascendc_ir/ascendc_ir_core/ascendc_ir.h`
- `/home/xingzhixiong/Ascend/20260415/cann-9.0.0/include/autofuse/graph_metadef/graph/ascendc_ir/ascendc_ir_core/ascendc_ir_def.h`
- `/home/xingzhixiong/Ascend/20260415/cann-9.0.0/include/autofuse/graph_metadef/graph/ascendc_ir/ascendc_ir_core/ascendc_ir.h`

### AF 类型定义头

- `graph-autofusion/autofuse/inc/graph_metadef/external/graph/operator.h`
- `graph-autofusion/autofuse/inc/graph_metadef/graph/anchor.h`
- `graph-autofusion/autofuse/inc/graph_metadef/graph/symbolizer/symbolic.h`

### provider 证据

- `/home/xingzhixiong/Ascend/20260415/cann-9.0.0/include/autofuse/common/common_utils.h`

### 打包链路

- `graph-autofusion/autofuse/CMakeLists.txt`
- `graph-autofusion/scripts/package/module/ascend/AutofuseBackend.xml`

---

## 11. 本轮不要重复走的弯路

1. **不要再默认只改 `include/autofuse/ascir/...`**
   - 真正生效的是 `include/autofuse/graph_metadef/...`
2. **不要把所有 `ge::Expression` 全部机械替换成 `af::Expression`**
   - 用户已明确否决这种泛化方案
3. **不要继续大面积删 `using ge::*` 再看编译器报什么**
   - 这会引入大量次生错误，噪音很大
4. **不要把 `OutDataAnchorPtr` 当成和 `Operator` 一样的简单桥接问题**
   - 它目前是实打实的兼容依赖点
5. **不要因为单 target 编过就判断问题解决**
   - 关键还是 `ge-compiler` 最终链接时 `libaihac_autofusion.so` 的 unresolved 是否清零

---

## 12. 建议的下一轮目标

clear 后下一轮建议把目标收得非常具体：

> **只选 1 个 unresolved，完整走完“consumer 声明落型 → provider 实现签名 → 最小修正 → 重新验证 unresolved 是否消失”的闭环。**

优先级建议：

1. `ascgen_utils::IsScalarInput(std::vector<ge::Expression> const&)`
   - provider 签名最明确，最容易形成闭环
2. `af::AscNodeAttr::Create(ge::Operator&)`
3. `af::AscGraph::AddNode(ge::Operator&)`

理由：

- `IsScalarInput` 的 provider 已明确是 `af::Expression`
- 这条链最适合做第一条“从 unresolved 反推声明落型”的样板

---

## 13. 本轮新增关键结论（2026-04-22）

### 13.1 `IsScalarInput` 这条 unresolved 不能再按“consumer 类型写错”继续推进

已经做过以下验证：

- GE 侧唯一直接命中 `ascgen_utils::IsScalarInput(std::vector<ge::Expression> const&)` 的对象文件是：
  - `build/.../post_process/pass/broadcast_backward_pass.cpp.o`
- `broadcast_backward_pass.cpp` 中把调用点显式收口成 `std::vector<af::Expression>` 后，重新编译 `aihac_autofusion`，该 unresolved **仍然存在**。
- 预处理/头文件排查还确认：
  - GE 仓自己的 `inc/graph_metadef/graph/symbolizer/symbolic.h` 定义的是原生 `ge::Expression`
  - cann 包里的 `include/autofuse/graph_metadef/graph/symbolizer/symbolic.h` 才是 `af::Expression` 主定义，并在 `namespace ge` 中做 `using Expression = af::Expression`

结论：

> **当前编译链混用了 GE 自己的 `symbolic.h` 和 AF/cann 头，`IsScalarInput` 这条 unresolved 不能再简单理解为“某个 consumer 没改成 `af::Expression`”。**

### 13.2 `ge::Operator` unresolved 的真正根因，不是业务 `.cpp` 调用点，而是 AF 头链内部把 `af::Operator` 又桥回了 `ge::Operator`

已经做过以下验证：

- 在 `adaption_improve_precision.cpp` 这种最直接的调用点中，源码本体明确是：
  - `std::make_shared<af::Operator>(...)`
  - `return asc_graph.AddNode(*op);`
- 但对应对象文件里仍然生成：
  - `af::AscGraph::AddNode(ge::Operator&)`
- 对该翻译单元做预处理后确认：
  - `AscNodeAttr::Create` / `CreateImpl` / `AscTensorAttr::GetTensorAttrPtr` 的最终声明文本已经是 `af::Operator` 版本
  - 但对象文件 unresolved 仍然是 `ge::Operator` 版本
- 继续排查当前实际会进入编译链的 AF/cann 头，定位到：
  - `/home/xingzhixiong/Ascend/20260415/cann-9.0.0/include/autofuse/ascir/utils/node_utils_ex.h:23`
  - 其中存在 `using ge::Operator;`

结论：

> **`af::Operator` 在当前编译上下文里并不稳定是 AF 自己的类型；AF 头链内部至少有 `node_utils_ex.h` 这样的桥接点，会把 `af::Operator` 吸回成 `ge::Operator`。**

### 13.3 继续“只修 Operator，不碰 Anchor”走不通，因为 `ascendc_ir` 这层已经和 AF 的 `anchor.h` / `node.h` / `compute_graph.h` 基础类型链耦合

已经做过以下验证：

1. 为了让 `ascendc_ir.h / ascendc_ir_def.h` 真正走 AF 版 `operator.h` / `anchor.h`，尝试把 include 来源切到 AF/cann 对应头。
2. 一旦切到 AF 的 `anchor.h`，立刻暴露出 AF graph 基础头自己的问题：
   - `anchor.h` 在 `using ConstAnchor = const Anchor;` 前缺少 `class Anchor;` 前置声明
   - 修完前置声明后，继续暴露 `NodePtr` / `AnchorPtr` 未建立的问题
3. 排查 AF 的 `node.h` 后确认：
   - `AnchorPtr` 等基础别名本来就在 AF `node.h` 里
   - 但 cann 包原先并未把 `graph/node.h` 打进去，导致 AF `anchor.h` 无法拿到自己依赖的 AF `node.h`
4. 将 `node.h` 打进 cann 包后，编译继续往下推进，又暴露出下一层基础依赖：
   - `ComputeGraphPtr` 缺失
   - 其来源是 AF 的 `graph/compute_graph.h`

结论：

> **如果继续走“把 AF graph 基础头全部扶正”的路线，依赖链已经明显扩散成 `anchor.h -> node.h -> compute_graph.h -> ...`，不再是最小修改范围。**

### 13.4 当前更靠谱的设计方向

截至目前，最靠谱的判断已经从“继续局部改几个 unresolved 声明”升级为二选一：

- **路线 A：继续打通 AF graph 基础头链**
  - 需要把 `anchor.h / node.h / compute_graph.h / ...` 这一串基础头和类型别名链在 cann 包里真正补齐并编通
  - 优点：更接近根治
  - 缺点：依赖链深，改动面明显扩大
- **路线 B：停止补齐整条 AF graph 基础设施，改做最小桥接层设计**
  - 不让 `ascendc_ir.h / ascendc_ir_def.h` 直接依赖整套 AF graph 基础头
  - 只为当前 unresolved 涉及的少量接口显式桥接 `Operator / Expression / Anchor`，避免无底洞式补包
  - 优点：更符合“最小修改”目标
  - 缺点：需要专门维护一层 adapter/bridge 头

当前倾向：

> **如果继续硬推 AF 头链，成本会越来越高；从工程性看，更推荐重新设计一个只服务 `ascendc_ir` 的最小桥接层。**

## 14. 当前建议给他人求助时直接说明的问题

建议直接把下面几个问题抛给熟悉这套头链的人：

1. `ascendc_ir.h / ascendc_ir_def.h` 这组 AF 头在 GE 编译环境中，是否本来就依赖一整套 AF graph 基础头（`anchor.h / node.h / compute_graph.h / ...`）？
2. `ascir/utils/node_utils_ex.h` 中的 `using ge::Operator;` 是否是历史兼容桥接？在 GE 路径下它是否会把 `af::Operator` 重新吸回 `ge::Operator`？
3. 当前更推荐的修法应该是：
   - 继续补齐并打通 AF graph 基础头链
   - 还是给 `ascendc_ir` 单独设计一层最小 bridge/adapter 头，避免直接依赖 AF graph 基础设施？
4. `OutDataAnchor / OutDataAnchorPtr / InDataAnchor / InDataAnchorPtr` 这些桥接里，哪些是必须保留 GE 兼容的，哪些可以安全切回 AF？

## 15. 一句话结论

当前问题已经不只是“某个 unresolved 对应的声明落型错误”，而是：

> **GE 编译链正在混用 GE 自己的 graph/symbolic 基础头与 AF/cann 的 ascendc_ir 头；`af::Operator` 还会被 AF 头链内部的桥接重新吸回 `ge::Operator`。如果继续强推 AF graph 基础头链，依赖会扩散到 `anchor.h -> node.h -> compute_graph.h -> ...`；从工程上更合理的下一步，是在向内打通这条基础链和向外设计一个最小 bridge/adapter 层之间做一次明确选择。**
