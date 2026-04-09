# GE Pass Python化 V1 设计文档

## 1. 背景

当前 GE 已具备两类与本需求直接相关的基础能力：

- 现有自定义 pass 装载链路已经存在，GE 会通过 `opp/vendors/*/custom_fusion_passes/*.so` 的方式发现并 `dlopen` pass 库。
- Python 侧已经具备 `ge.es` 构图能力与 `ge.graph` 基础图接口。

本设计的目标是在不推翻现有 GE pass 执行框架的前提下，引入正式的 Python pass 开发能力，使用户既可以快速本地开发调试，也可以将 pass 以标准 Python 包的形式进行团队分发。

## 2. 目标与范围

### 2.1 目标

- 支持用户使用 Python 开发 GE pass。
- 复用现有 GE pass 执行链路，不新增第二套 pass 调度框架。
- 复用已有 `ge.es` Python 构图能力，不重新设计 Python ES。
- 首先支持环境变量驱动的开发态接入，后续再补发布态自动发现。
- 为后续 Python ATC 入口复用同一套 pass 注册和发现协议预留扩展点。

### 2.2 V1 范围

- 支持三类 pass：
- `FusionBasePass`
- `PatternFusionPass`
- `DecomposePass`

- bring-up 与独立 bridge 拆分阶段仍以 `FusionBasePass` 回归作为最小验证链路；正式 wrapper 化后的首个完整验收目标转为 `PatternFusionPass`，`DecomposePass` 在其后补齐，但整体仍属于本设计文档的 V1 范围。

- 当前阶段发现机制先收敛为：
- 环境变量 `ASCEND_GE_PY_PASS_PATH`

- 后续阶段再补：
- `entry_points(group="ge.pass.plugins")`

- 当前代码已先收敛到环境变量主路径，`entry_points` 作为后续阶段能力补齐。

- 补齐 Python pass 编写所需的最小图接口能力。
- 当前仓直接产出 `ge_py` 主 wheel 和多版本 native 子 wheel。
- `examples/fusion_pass` 下现有 9 个 sample 规划提供 Python 对照版本。
- `REGISTER_CUSTOM_PASS` 需要支持，但不作为首批主链路目标，放在后续扩展阶段基于同一套 bridge / registry / session 机制复用实现。
- 当前优先整改项：
  - 发现机制先收敛到环境变量 `ASCEND_GE_PY_PASS_PATH`
  - `entry_points` 后续补齐
  - `python_pass_bootstrap_test.py` 迁移到 `tests/ge/ut/ge/graph/pyge_tests/` 并接入当前前端脚本
  - 新增文件年份统一使用 `2026`，现有老文件不做批量改年份
  - 第一优先级要以“`FusionBasePass` 正式 sample 通过环境变量方式端到端跑通”为目标，凡是这个目标涉及的能力都要正式完成，不涉及的能力可后置

### 2.3 非目标

- V1 不强制用户将 pass 打成 whl。
- V1 首批不以 legacy `REGISTER_CUSTOM_PASS` 体系作为主要 Python 化对象，优先覆盖 `PassRegistry` 体系的三类 pass；但架构和文档需要预留后续接入能力。
- V1 不新建第二套 Python-only pass 执行器。

## 3. 用户体验设计

### 3.1 开发态

用户安装 CANN 提供的 `ge_py` 后，只需要写普通 `.py` 文件或普通 Python package，并通过环境变量告诉 GE/ATC：

- `ASCEND_GE_PY_PASS_PATH=/abs/path1:/abs/path2`

当前阶段先把这一路径打磨稳定，不要求用户自己写 wheel 打包逻辑，也不要求用户理解 `entry_points`。

### 3.2 发布态（后续阶段）

当用户需要团队共享、版本固化、自动发现时，可以把 pass 做成独立 Python 包，并声明：

- `entry_points = {"ge.pass.plugins": [...]}`

GE 在运行时自动发现已安装的 pass 插件包。

### 3.3 说明

当前阶段环境变量不是兜底，而是主路径：

- `ASCEND_GE_PY_PASS_PATH=/abs/path1:/abs/path2`

后续再补 `entry_points` 自动发现。

## 4. 总体架构

### 4.1 架构原则

- GE 在初始化阶段通过一个上层统一 loader 收口 pass 插件加载。
- legacy custom pass 继续沿用现有 `.so + dlopen` 机制。
- 从长期产品化和扩展性角度，Python pass bridge 应从一开始就按“独立内部 bridge `.so`”设计，而不是直接编入 `ge_compiler.so`。
- 这里仍然不采用“作为 pass 插件被 `custom_fusion_passes` 发现和装载的 bridge `.so`”方案；推荐的是一个由 GE 内部 loader 显式装载的私有 bridge `.so`。
- 设计目标是让 `ge_compiler.so` 尽量保持 Python ABI 中立，只保留稳定的 pass runtime、注册表和 adapter 协议；所有直接依赖 `Python.h` / `pybind11` / `libpython` 的逻辑都应收敛到可替换的独立 bridge `.so` 中。
- 这样后续无论走预编译还是 fallback codegen，替换目标都是独立 bridge `.so`，而不是 run 包中的 `ge_compiler.so`。
- Python 侧统一通过 `ge.pass.bootstrap` 管理插件发现、模块导入和注册表。
- C++ 侧只关心“得到可执行 pass descriptor 并注册到 PassRegistry”，不关心用户 Python 文件具体在哪里。

### 4.2 核心组件

- `PassPluginLoader`
- 位于 compiler 层的统一 pass 插件加载入口
- 内部统一调 legacy `CustomPassHelper::Load()` 和 Python pass 注册逻辑
- 保持“一个调用入口闭环”，同时不把 Python 逻辑反向塞进 `graph_metadef/register`

- `ge.pass.bootstrap`
- Python 侧统一发现入口
- 当前以环境变量发现为主，后续再补 `entry_points`

- `ge.pass.registry`
- Python 侧注册表
- 负责存放 pass 元数据、类对象、阶段、类型、附加参数

- `ge.pass._bridge`
- Python 与 C++ bridge 的协议层
- 负责把 Python 注册表对象规范化为 C++ 可消费的数据结构

- `_ge_pass_native`
- 由 `PYBIND11_MODULE` 导出的 Python helper 模块
- 只承载 `Graph` / `PassContext` / `MatchResult` 等 native-backed wrapper 与 helper
- 不承载 `FusionBasePass` / `PatternFusionPass` / `DecomposePass` 这些用户可继承的 pass 基类

- C++ pass adapter
- 为三类 Python pass 提供对应 C++ 适配类
- 在适配类中回调 Python 对象方法

- 作为 pass 插件被 `dlopen` 的独立 bridge `.so`
- 当前主方案已明确放弃
- 文档中凡是基于“新增一个被 `custom_fusion_passes` 发现的 bridge `.so`”展开的描述，均应理解为“统一 loader + 私有内部 bridge `.so`”，而不是新的 pass 插件发现链

- 私有内部 bridge `.so`
- 这是本设计推荐的正式方向，而不是可选优化项
- 它不是 pass 插件，不参与 `custom_fusion_passes` 发现；它承载完整的 Python 版本敏感 bridge 逻辑，包括解释器初始化、GIL、对象转换、异常翻译和 Python 回调
- 正式交付时它与 `_ge_pass_native.so` 组成同一套 bridge artifact set，二者都需要纳入预编译与 fallback 管理

### 4.3 Native 绑定策略

V1 采用“两层绑定”策略，而不是把所有 Python 接口一次性迁到同一种绑定方式：

- `ge.graph` / `ge.es`
- 继续复用仓内现有的 C wrapper + `ctypes` 路线
- 这样改动面最小，可以优先复用现有 Python 图接口与 eager-style 构图能力

- Python pass bridge / adapter 层
- 使用 `pybind11` 作为核心实现策略
- 原因是这部分需要更自然地处理 `MatchResult` 包装、Python 对象生命周期、异常翻译和 GIL 管理

- 版本发布策略
- 主 wheel 负责 Python 代码、发现逻辑和运行时选择逻辑
- `cp39-cp312` 提供预编译 `pybind11` native 子 wheel
- 未命中预编译版本时，运行时 fallback codegen 作为最后兜底

也就是说，V1 并不是“全量 pybind 化”，而是“图接口沿用现有 ctypes/C wrapper，pass bridge 采用 pybind11”。

### 4.4 pybind11 使用方式选择

`pybind11` 在本方案里有两种典型使用方式：

- embed 模式
- 由 C++ 进程初始化 Python 解释器、`import` Python 模块并回调 Python 对象

- extension 模式
- 通过 `PYBIND11_MODULE` 把 C++ 能力导出为 Python 可直接 `import` 的 native 模块

当前已存在的 `compiler/graph/fusion/pass/python_fusion_base_pass_pybind_bridge.cc` 采用的是 embed 模式，而不是 extension 模式。原因是：

- 当前主链的方向是“GE compiler 调 Python pass”，不是“Python 主动 import 一个 C++ pass 运行时再反向驱动 compiler”
- `FusionBasePass` 第一阶段只需要让 C++ 安全地创建 Python 对象并调用其 `run()`，不需要先把 C++ 基类暴露给 Python 继承
- embed 模式可以先复用现有 `ge.pass.bootstrap / registry / _bridge` 的纯 Python 组织方式，降低首批落地成本

因此当前 bridge 文件不会出现 `PYBIND11_MODULE` 宏，这不是缺失，而是有意选择的模式差异。

但从长期设计看，embed bridge 不应继续直接编入 `ge_compiler.so`。当前工作区已经把它拆到独立 `libge_python_pass_bridge.so`，这也是后续应持续保持的正式边界。更合理的形态是：

- `ge_compiler.so`
- 只持有稳定的 loader、descriptor / adapter 协议和最小 C/C++ 交互面

- 独立内部 bridge `.so`
- 采用 embed 或 extension 中更合适的具体实现
- 承担所有 Python 版本敏感的 native 逻辑

- `_ge_pass_native.so`
- 作为 Python 可直接 `import` 的 helper extension
- 为 Python 层提供 native-backed wrapper 与 helper，但不定义用户可继承的 pass 基类

需要进一步强调的是，当前方案有两条明确边界，不能混用：

- 用户 pass 定义层
- 继续保持纯 Python 形式，用户继承 `ge.pass.base.FusionBasePass` / `PatternFusionPass` / `DecomposePass`

- native helper / wrapper 层
- 由 `_ge_pass_native.so` 提供 `Graph` / `PassContext` / `MatchResult` 等 wrapper
- 由 `libge_python_pass_bridge.so` 提供 embed 路径的运行时桥接

也就是说，本方案不要求也不推荐把 C++ `FusionBasePass` / `PatternFusionPass` 基类通过 `PYBIND11_MODULE` 暴露给 Python 继承。

需要特别说明的是，Python 版本敏感并不是只有 `PYBIND11_MODULE` 才会存在。只要 native 代码直接依赖：

- `Python.h`
- `pybind11`
- `libpython`

无论是 embed 还是 extension，都天然会和 Python minor version 产生二进制耦合。`PYBIND11_MODULE` 只是 extension 模式的导出入口，不是版本敏感的根因。

另外，当前构建里的 `pybind_options` 只是一个 CMake `INTERFACE` 目标，用于屏蔽 pybind 头文件带来的部分编译告警，不承载运行时逻辑，也不是 pybind 的独立依赖产物。

## 5. 运行链路

### 5.1 初始化阶段

1. GE 启动并触发统一入口 `LoadPassPlugins(options)`
2. loader 内部先调用 legacy `CustomPassHelper::Load()`
3. loader 解析环境变量 `ASCEND_GE_PY_PASS_PATH`
4. `ge_compiler.so` 内部的 bridge loader 调用 `RegisterPythonFusionBasePassesFromPlugin(config)`
5. bridge loader 通过 `dladdr + dlopen` 定位并装载同目录下的 `libge_python_pass_bridge.so`
6. bridge loader 通过 `GeGetPythonFusionBasePassBridgeApi()` 获取 bridge 导出的稳定入口，并把 registrar 回调传给 bridge
7. `libge_python_pass_bridge.so` 初始化 Python 运行时并导入 `ge.pass._bridge`
8. bridge 调用 `load_and_get_pass_descriptors(py_pass_path_override)`，显式透传本次解析到的 pass 路径
9. bootstrap 发现并导入用户 pass 模块
10. 用户 pass 模块通过装饰器把 pass 注册到 `ge.pass.registry`
11. bridge 读取注册表并通过 registrar 回调把 descriptor 动态注册回 `PassRegistry`

对应的调用关系可以简化为下面这条时序：

```text
PassPluginLoader / ge_compiler.so
  -> python_fusion_base_pass_bridge_loader.cc
  -> dlopen(libge_python_pass_bridge.so)
  -> GeGetPythonFusionBasePassBridgeApi()
  -> register_fusion_base_passes(config, registrar)
  -> ge.pass._bridge.load_and_get_pass_descriptors(py_pass_path_override)
  -> ge.pass.bootstrap.load_pass_plugins(...)
  -> registrar.register_pass(pass_desc, callbacks)
  -> RegisterPythonFusionBasePass(...)
  -> PassRegistry / runtime registry
```

其中：

- `registrar` 由 loader 构造，代表“如何把 descriptor 注册回 compiler”
- `bridge` 负责发现 Python pass，并在拿到 descriptor 后回调 `registrar`
- `RegisterPythonFusionBasePass(...)` 是真正把 descriptor、callbacks 和 creator 挂回 compiler 侧注册中心的落点

当前第一批拆分里，`libge_python_pass_bridge.so` 先只依赖纯 Python `bootstrap / _bridge` 协议；未来 `_ge_pass_native.so` 落地后，再由 bridge 从同目录按同一 artifact set 继续加载 native helper。

### 5.2 执行阶段

1. `FusionPassExecutor` 按现有流程从 `PassRegistry` 获取 pass
2. 若 pass 为 Python pass，则实际创建的是对应的 C++ adapter 实例
3. adapter 在 `Run` 或相关阶段回调 Python pass 对象
4. Python pass 通过 `ge.graph` 与 `ge.es` 接口读写图和构建 replacement graph
5. 返回值映射为 GE `Status`

## 6. Python 公共接口设计

### 6.1 包结构

新增 `ge.pass` 包，提供以下公共接口：

- `FusionBasePass`
- `PatternFusionPass`
- `DecomposePass`
- `register_fusion_pass`
- `register_decompose_pass`
- `PassStage`
- `PassContext`
- `Pattern`
- `NodeOutput`
- `MatchResult`
- `load_pass_plugins`
- `get_registered_passes`

### 6.2 方法风格

默认采用 Python 风格命名

### 6.3 注册接口

建议形态如下：

```python
from ge.pass import FusionBasePass, PassStage, register_fusion_pass

@register_fusion_pass(name="ConvFormatPass", stage=PassStage.BEFORE_INFER_SHAPE)
class ConvFormatPass(FusionBasePass):
    def run(self, graph, context):
        return 0
```

```python
from ge.pass import DecomposePass, PassStage, register_decompose_pass

@register_decompose_pass(
    name="DecomposeGroupedConv",
    stage=PassStage.AFTER_INFER_SHAPE,
    op_types=["Conv2D"],
)
class DecomposeGroupedConv(DecomposePass):
    def meet_requirements(self, node):
        return True

    def replacement(self, node):
        ...
```

### 6.4 Python 侧返回值约定

- `run` 返回 `StatusLike`
- `meet_requirements` 返回 `bool`
- `patterns` 返回 `list[Pattern | Graph]`
- `replacement` 返回 `Graph | None`

其中 `StatusLike` 在 Python 层统一转换为 GE `Status`。

## 7. 发现机制设计

### 7.1 统一入口

Python 侧统一提供：

- `ge.pass.bootstrap.load_pass_plugins()`
- `ge.pass.bootstrap.get_registered_passes()`

### 7.2 发现优先级

当前阶段优先级收敛为：

1. 环境变量 `ASCEND_GE_PY_PASS_PATH`

后续阶段再补：

2. `entry_points(group="ge.pass.plugins")`

### 7.3 环境变量模式

- `ASCEND_GE_PY_PASS_PATH` 支持多个目录，以 `:` 分隔
- 目录中允许存在单文件模块或普通 Python package
- bootstrap 负责将这些目录临时加入 `sys.path`

### 7.4 entry_points 模式（后续阶段）

- group 固定为 `ge.pass.plugins`
- value 可指向模块路径，或返回模块的 callable
- 模块 import 后通过装饰器完成注册

## 8. 三类 pass 的桥接设计

### 8.1 FusionBasePass

最直接的类型，C++ adapter 调用 Python 对象：

- `run(graph, context)`

该类型优先打通，作为整条链路的最小闭环。

### 8.2 PatternFusionPass

该类型继续复用现有 C++ PatternMatcher 机制。Python 侧只负责：

- 提供 pattern graph
- 根据 `MatchResult` 判断是否满足条件
- 构造 replacement graph

这意味着 C++ 侧需要有一个 Python adapter 继承 `PatternFusionPass`，在以下点回调 Python：

- `Patterns()`
- `MeetRequirements()`
- `Replacement()`

这里有一个明确的方案约束：

- 不要求 Python 用户类直接继承一个通过 `PYBIND11_MODULE` 暴露出来的 C++ `PatternFusionPass`
- 用户继续继承纯 Python 的 `ge.pass.base.PatternFusionPass`
- 复用 C++ 基类公共 `Run()` 流程的职责放在 `PythonPatternFusionPassAdapter` 上，而不是放在 Python 用户类上

推荐形态是：

- `PythonPatternFusionPassAdapter : public PatternFusionPass`
- adapter 覆盖 `Patterns()` / `MeetRequirements()` / `Replacement()`
- 覆盖函数内部再回调 Python pass 实例
- `Run()` 直接复用现有 C++ `PatternFusionPass::Run()`

选择这个方案的原因是：

- 能最大化复用现有 C++ `PatternMatcher`、rewrite、统计和错误处理逻辑
- 不强迫 Python 用户环境必须先成功 import 一个 native C++ 基类模块，保持 `ge.pass` 纯 Python API 的可用性
- 能让 `FusionBasePass`、`PatternFusionPass`、`DecomposePass` 三类 pass 在用户侧保持统一风格
- 能把 Python 版本敏感问题尽量收敛在 adapter / wrapper / native bridge 层，而不是扩散到用户 pass 基类定义层

### 8.3 DecomposePass

该类型继续复用现有 `DecomposePass` 语义。Python 侧只负责：

- `MeetRequirements(const GNode &)`
- `Replacement(const GNode &)`

构造时需要保留 `op_types` 信息。

与 `PatternFusionPass` 相同，这里也不要求 Python 用户类直接继承 pybind 暴露的 C++ `DecomposePass`。推荐形态是：

- `PythonDecomposePassAdapter : public DecomposePass`
- adapter 在 C++ 侧复用 `DecomposePass::Run()`
- adapter 覆盖 `MeetRequirements()` / `Replacement()` 并转调 Python pass 实例

这样可以保留现有 C++ `DecomposePass` 的主流程语义，同时避免把构造参数、`op_types` 和 Python 版本敏感逻辑直接暴露给 Python 基类继承体系。

### 8.4 creator 与上下文获取设计

当前 `CreateFusionPassFn` 是裸函数指针：

- `using CreateFusionPassFn = FusionBasePass *(*)();`

V1 不建议把它直接改成 `std::function<FusionBasePass *()>`。原因有两点：

- Python pass 来自 bridge `.so` 的动态注册，如果 creator 持有可捕获 lambda，析构链容易和 `dlclose` 顺序耦合
- 一旦 `PassRegistry` 或其他全局对象在 bridge `.so` 已卸载后才析构，`std::function` 内部对象析构就可能访问已卸载代码，存在 `coredump` 风险
这里当前不再以“独立 bridge `.so` 的 `dlclose` 风险”作为主原因。更准确的原因是：

- 现有 creator ABI 仍是无参裸函数指针，直接改成可捕获对象会扩大影响面
- `std::function` 会把运行时路由信息、对象析构和调用路径耦合进 creator 本身，不利于维持“creator 只做最小路由、运行时资源放在 bridge/runtime registry”的分层
- 保留裸函数指针 + TLS 路由上下文，仍然是当前影响面最小、最稳妥的方案

因此这里建议采用更稳妥的方案：

- 保留 `CreateFusionPassFn` 为裸函数指针
- 增加一个“创建期 TLS 上下文”
- Python pass 的运行时对象和元数据放在 bridge 持有的进程级注册表中

这里说的“标识信息”不是 Python 运行时上下文本身，而是**用于注册表查找的稳定 key 和元数据**，例如：

- `pass_name`
- `pass_kind`，即 `fusion` / `pattern` / `decompose`
- `stage`
- Python 模块名
- Python 类全名
- `decompose` 场景下的 `op_types`

这些信息属于注册期静态信息，不是执行期上下文。真正的 Python 解释器状态、模块对象、pass 实例，不放在 creator 里携带，而是放在 bridge 的全局注册表中统一管理。

推荐实现方式如下：

1. 在消费 `create_fn()` 的位置设置 TLS 创建上下文
- 最终建议传入 `descriptor_key`
- 某些现有调用点短期更容易拿到 `pass_name` 时，可先做过渡映射，但不建议把 `pass_name` 固化为最终 creator 路由键

2. 为三类 Python pass 提供少量通用 creator 函数
- `CreatePythonFusionPass()`
- `CreatePythonPatternPass()`
- `CreatePythonDecomposePass()`

3. 通用 creator 从 TLS 中读取当前 `descriptor_key`
- 再据此从 bridge 注册表中找到对应 descriptor
- 然后构造对应 adapter

4. adapter 在执行时再从 bridge 注册表获取 Python pass 实例或其 holder

这个设计的优点是：

- 不需要把 Python 对象上下文塞进 `create_fn`
- 不引入 `std::function` 的析构顺序风险
- 与当前 GE 的 creator 调用方式兼容性更好

### 8.5 TLS 创建上下文细化

建议新增一个轻量线程本地上下文，例如：

```cpp
struct PythonPassCreateContext {
  std::string descriptor_key;
};
```

并提供如下辅助设施：

- `SetCurrentPythonPassCreateContext(descriptor_key)`
- `GetCurrentPythonPassCreateContext()`
- `ClearCurrentPythonPassCreateContext()`
- RAII scope guard，例如 `PythonPassCreateScope`

使用方式如下：

1. 在调用 `create_fn()` 前，由调用方设置当前 `descriptor_key`
2. 通用 creator 读取 TLS 中的 `descriptor_key`
3. 通用 creator 再到 bridge 注册表中查找对应 descriptor
4. 构造对应 adapter
5. `create_fn()` 返回后自动清理 TLS

如果某些现有调用点短期内更容易拿到 `pass_name`，最小实现阶段也可以先用 `pass_name` 过渡；但最终建议统一收敛为 `descriptor_key`，避免同名 pass 的歧义并与运行时实例模型对齐。

V1 建议在以下调用点接入该 scope：

- `compiler/graph/fusion/pass/fusion_pass_executor.cc`
- `FusionPassExecutor::InitPassesIfNeed`

其中：

- 首批与后续主链路都只覆盖 `FusionPassExecutor`
- `graph_fusion.cc` 不在本方案后续支持范围内

这样可以避免把 Python 化范围扩散到 legacy 兼容链路，同时保证 creator / TLS / descriptor 方案围绕主链闭环演进。

### 8.6 bridge 进程级注册表细化

bridge 内部建议维护两个层次的注册信息，而不是继续让一个 `holder_key` 同时承担“静态身份”和“运行时实例”两种语义。逻辑上可拆成两部分：

- `PythonPassDescriptor`
- 注册期静态信息

- `PythonPassInstanceHolder`
- 执行期实例信息
- Python pass 实例
- 运行期状态
- 异常状态
- session / instance 关联信息

其中 `PythonPassDescriptor` 建议至少包含：

- `pass_name`
- `pass_kind`
- `stage`
- `module_name`
- `class_qualname`
- `op_types`
- `descriptor_key`

其中：

- `descriptor_key`
- 表示“这个 pass 类是谁”的静态 key
- 建议格式为 `module_name + class_qualname + pass_name`
- 用于注册去重、descriptor 查找、日志定位

- `instance_id`
- 表示“这次运行时实例是谁”的动态 key
- 由 adapter / session 在创建时生成
- 用于 holder 查找、实例生命周期管理、执行期隔离

最小实现阶段曾把 `holder_key` 同时用于 descriptor 查找和 holder 查找。当前 `FusionBasePass` 已完成拆分，后续其余 pass 也应保持这套模型：

- `descriptor_key`
- 静态身份

- `instance_id`
- 动态实例身份

V1 建议注册表只由 bridge 自己持有和析构，不暴露给其他全局单例持有对象，避免再次产生跨 so 生命周期耦合。

这里刻意不把 Python pass 实例做成进程级单例。原因是：

- 用户更容易自然地把 `self` 当成“本次 pass 执行的临时状态容器”
- 可以避免跨图、跨执行残留状态污染
- 可以降低多线程并发下实例共享导致的锁和重入要求

### 8.7 Python pass adapter 细化

V1 建议为三类 pass 分别提供 adapter：

- `PythonFusionBasePassAdapter`
- `PythonPatternFusionPassAdapter`
- `PythonDecomposePassAdapter`

三者共同特征：

- 构造时只接收 `descriptor_key` 或 `pass_name`
- 构造时不直接持有 Python 临时对象裸指针
- 构造期完成 descriptor 绑定，并为当前 adapter 创建独立 `instance_id`
- adapter 生命周期内独占自己的 Python pass 实例，不复用长期共享 holder
- 执行时通过 `instance_id` 在 bridge 实例仓库中查找当前 adapter 对应的 holder
- 析构时通过 `instance_id` 释放 holder
- 执行时统一做 GIL 获取、异常转译、状态映射

这样即使 adapter 本身由 GE 长期持有，它也只依赖 bridge 稳定管理的 holder，不依赖 creator 闭包对象。

三类 adapter 的分工还需要进一步明确：

- `PythonFusionBasePassAdapter`
- 直接覆盖 `Run()`，内部调用 Python `run(graph, context)`

- `PythonPatternFusionPassAdapter`
- 继承 C++ `PatternFusionPass`
- 不重写基类公共 `Run()` 主流程
- 只覆盖 `Patterns()` / `MeetRequirements()` / `Replacement()` 三个 hook，并在 hook 内部转调 Python

- `PythonDecomposePassAdapter`
- 继承 C++ `DecomposePass`
- 不重写基类公共 `Run()` 主流程
- 只覆盖 `MeetRequirements()` / `Replacement()`，并在 hook 内部转调 Python

这也是当前设计里“为什么不急着把 C++ pass 基类通过 `PYBIND11_MODULE` 暴露给 Python 继承”的核心原因：真正需要复用 C++ 非纯虚主流程的是 adapter，不是用户写的 Python pass 类。

### 8.8 执行期 session 设计

为避免对 Python pass 写法施加不必要限制，V1 建议引入“每次执行一个 session”的模型：

- 一个 adapter 的一次 `Run` 调用，对应一个 `PythonPassExecutionSession`
- session 内创建新的 Python pass 实例，并分配唯一 `instance_id`
- 同一 session 内，多次 Python 回调共用同一个实例
- session 结束时统一释放该实例及其临时包装对象

这意味着：

- `FusionBasePass`
- 一次 `Run` 对应一个 Python 实例

- `PatternFusionPass`
- 一次 `Run` 内部的 `Patterns`、`MeetRequirements`、`Replacement` 共用同一个 Python 实例

- `DecomposePass`
- 一次 `Run` 内部对多个匹配节点的处理共用同一个 Python 实例

这样设计后，Python 用户可以自然地使用：

- `self.xxx` 作为一次执行期间的临时缓存
- 普通 Python 对象作为辅助状态
- 普通异常作为失败信号

而无需理解“这个实例是不是跨图复用”这种 bridge 内部细节。

### 8.9 内存管理细化

V1 的内存管理目标是：

- 不要求 Python 用户手工释放任何 bridge 对象
- 不要求 Python 用户显式使用 `with`、`close()`、`release()` 之类接口
- 不允许因为用户把对象存在局部变量或成员变量里就触发双释放或悬挂指针

建议按三层对象分别处理。

#### 8.9.1 注册期对象

注册期对象包括：

- descriptor
- Python 模块对象
- Python 类对象
- descriptor 注册表

这些对象由 bridge 注册表统一持有，桥接层负责引用计数和清理。对 Python 用户透明。

#### 8.9.2 执行期对象

执行期对象包括：

- instance holder
- Python pass 实例
- callback 中创建的 `Graph` / `Node` / `MatchResult` / `NodeOutput` Python 包装对象
- 可能的临时 `TensorDesc` / `Shape` / `Tensor` 包装对象
- `instance_id`

这些对象都绑定到 execution session，而不是绑定到全局 descriptor。

session 结束时：

- Python pass 实例释放
- 执行期包装缓存释放
- 执行期有效性 token 失效

#### 8.9.3 borrowed 图对象

`Graph`、`Node`、`Tensor` 等对象很多是对 GE 当前执行图的借用视图。为保证 Python 体验不变差，建议：

- Python 包装对象内部持有一个执行期 owner token
- 在 owner token 有效时，所有访问都正常工作
- 一旦用户把对象跨 session 保存并再次访问，不允许崩溃，而是抛出明确的 Python 异常，例如：
- `RuntimeError: graph handle has expired`

这样做的效果是：

- 不要求文档里给用户增加“不要缓存这些对象”的硬限制
- 即使用户这么写，也应得到可理解的 Python 错误，而不是 coredump

#### 8.9.4 TensorDesc / Shape 的值语义

`TensorDesc`、`Shape` 这类对象建议按值语义暴露给 Python：

- Python 获得的是独立对象
- 可安全保存在局部变量或 `self` 上
- 不依赖原始 borrowed graph 句柄继续存活

这样更符合 Python 用户预期，也能减少悬挂引用问题。

#### 8.9.5 bridge 卸载顺序

为避免 `dlclose`、Python 解释器和全局析构之间的顺序问题，bridge 侧建议采用显式清理顺序：

1. 阻止新 session 创建
2. 等待或拒绝在途回调进入
3. 清理进程级注册表中的 holder
4. 若解释器由 bridge 自行初始化，则在 holder 清理完成后再做 Python finalize
5. 最后允许 so 卸载

如果发现解释器已经被外部提前 finalize：

- 不再对 Python 对象做 `DECREF`
- 仅清理 C++ 侧 descriptor 和状态
- 允许进程退出时由 OS 回收内存

这里优先保证“不崩溃”，而不是极限回收所有尾声内存。

### 8.10 锁与 GIL 策略细化

锁和 GIL 的设计目标是：

- 不把锁概念暴露给 Python 用户
- 不要求 Python pass 作者自己理解或管理 GIL
- 在 bridge 内部把锁粒度控制到最小，避免把整个 GE pass 执行路径串行化

建议分三类锁。

#### 8.10.1 bridge 管理锁

用于保护：

- 注册表初始化
- 插件发现
- holder 懒加载
- unload / finalize 状态切换

这类锁只包围 bridge 自己的状态管理，不包围用户 pass 逻辑执行。

#### 8.10.2 execution session 锁

每个 execution session 可有自己的轻量状态保护，但不建议让多个 session 共享粗粒度互斥锁。

目标是允许：

- 不同 pass 的不同执行互不阻塞
- 非 Python 的纯 C++ 匹配/改图逻辑继续按原有路径运行

#### 8.10.3 Python GIL

统一规则如下：

- 进入 Python 前获取 GIL
- 离开 Python 后立即释放 GIL
- 纯 C++ 图匹配、图遍历、数据整理逻辑不持有 GIL

对三类 pass 的具体策略：

- `FusionBasePass`
- 回调 `run` 时持有 GIL
- Python 返回后立刻释放 GIL

- `PatternFusionPass`
- C++ pattern 匹配过程不持有 GIL
- 调 `Patterns`、`MeetRequirements`、`Replacement` 时短时持有 GIL

- `DecomposePass`
- C++ 搜索匹配节点时不持有 GIL
- 调 `meet_requirements`、`replacement` 时短时持有 GIL

这样可以把 Python 执行和 C++ 执行边界清楚分开，减少不必要的全局串行化。

#### 8.10.4 回调重入策略

V1 建议默认支持“多 session 并发、单 session 内串行”：

- 一个 execution session 内部不做并发 Python 回调
- 不同 session 之间如果由 GE 上层并发触发，则通过 GIL 自然串行进入 Python

这对 Python 用户的含义是：

- 不需要为了 bridge 额外给 pass 写锁
- 如果用户自己使用模块级全局可变状态，仍需自行保证逻辑正确

bridge 不额外限制用户这么写，但也不为用户自己的全局共享状态提供自动事务语义。

### 8.11 Pythonic 体验约束

V1 的设计原则是“把生命周期和并发复杂度收敛在 bridge 内部”，尽量不给 Python 用户增加非 Pythonic 规则。具体要求如下：

- 不要求用户手工管理内存
- 不要求用户手工管理锁或 GIL
- 不要求用户通过特定上下文管理器才能写 pass
- 不要求用户为了避免复用问题而人为拆散普通 Python 写法

在可做到的范围内，Python 用户应当能按普通类来写：

- 用构造函数初始化固定配置
- 用 `self` 保存一次执行内的临时状态
- 用普通 Python 异常表示错误
- 用普通返回值表示结果

需要如实说明的边界只有两类：

- 注册协议边界
- 用户仍需通过装饰器或等价注册接口声明 pass，这属于框架接入协议，不属于非 Pythonic 限制

- 过期对象边界
- 如果用户跨执行长期保存 borrowed graph 视图对象，后续再次访问时会得到 Python 异常，而不是被静默支持到无限期

这两类边界是框架接入所必需的，但不应把用户逼到“必须按非 Pythonic 模式写代码”。

### 8.12 `REGISTER_CUSTOM_PASS` 后续支持设计

`REGISTER_CUSTOM_PASS` 需要支持，但建议放在三类 `PassRegistry` pass 稳定之后的扩展阶段实施。原因是：

- 其执行路径与 `FusionPassExecutor` 体系不同，当前更多走 `CustomPassHelper` / legacy custom pass 链路
- 首批优先打通三类 pass，能更快把 descriptor、session、bridge、holder、GIL、异常隔离这些公共底座做稳定
- 等底座稳定后，再接 `REGISTER_CUSTOM_PASS`，可以显著提高代码复用度，避免再做第二套 Python bridge

推荐复用方式如下：

- 继续复用同一套 Python 发现机制
  - `ge.pass.bootstrap`
  - 当前阶段以环境变量为主路径，后续再补 `entry_points`

- 继续复用同一套 Python 注册表与 descriptor 机制
  - 在 `PythonPassKind` 中新增 `legacy_custom`
  - descriptor 新增 legacy custom pass 所需元数据

- 继续复用同一套 pybind bridge
  - 不另起第二套 Python runtime 初始化
  - 不另起第二套 holder / session 管理

- 继续复用“静态 `descriptor_key` + 动态 `instance_id`”模型
  - 避免 legacy custom pass 再次引入共享 Python 实例导致的状态限制

- 在 C++ 侧新增 `PythonLegacyCustomPassAdapter`
  - 适配 `REGISTER_CUSTOM_PASS` 所需的接口与执行入口
  - 仅在最外层接口适配上与三类 pass 区分

换句话说，`REGISTER_CUSTOM_PASS` 的后续支持应该是：

- 复用同一套 `bootstrap`
- 复用同一套 `registry`
- 复用同一套 `pybind bridge`
- 复用同一套 `session / holder / instance_id`
- 仅新增一层 legacy custom path 的 adapter 和少量 descriptor 字段

这能保证后续扩展不需要再造一套平行体系。

建议把 legacy custom pass 的接入拆成两层：

- 发现与注册层
  - 继续复用 `ge.pass.bootstrap`、`ge.pass.registry`、`ge.pass._bridge`
  - Python 侧只需新增 `legacy_custom` descriptor 字段与装饰器/注册入口

- 执行适配层
  - 在现有 `CustomPassHelper` / legacy custom pass 链路上增加 `PythonLegacyCustomPassAdapter`
  - 该 adapter 继续复用同一套 pybind bridge、同一套 `descriptor_key -> instance_id` 生命周期协议

这样做的直接收益是：

- Python pass 的发现、模块加载、异常翻译、GIL、session、holder 回收只维护一套实现
- legacy custom pass 只新增最外层接口适配，而不复制 Python runtime 托管逻辑
- 后续若要同时支持 `PassRegistry` pass 与 `REGISTER_CUSTOM_PASS`，两边仍然共享同一份 Python 用户开发体验

## 9. Python 图接口补齐设计

### 9.1 必补能力

为支持 Python 改写现有 `examples/fusion_pass`，至少补齐：

- `Graph` borrowed/non-owning 句柄模式
- `Node.get_input_desc`
- `Node.get_output_desc`
- `Node.update_input_desc`
- `Node.update_output_desc`
- `Node.get_input_const_tensor`
- `Shape`
- `TensorDesc`
- `GeUtils.InferShape`
- `GeUtils.CheckNodeSupportOnAicore`

### 9.2 borrowed handle

运行时从 C++ 回传给 Python 的 `Graph`、`Node`、`Tensor` 很多都不应由 Python 析构。现有 `Graph._create_from()` 默认拥有句柄，这会导致双释放风险。V1 需要支持：

- `_create_from(handle, owns_handle=False)`

或等价 borrowed 模式。

## 10. 打包与发布设计

### 10.1 产物

当前仓负责构建：

- `ge_py` 主 wheel
- 多版本 native 子 wheel
- bridge artifact set 与其装载逻辑

这里的 bridge artifact set 指：

- `libge_python_pass_bridge.so`
- 由 GE 内部 loader `dlopen` 的私有 bridge so
- 负责 embed 路径、解释器管理、GIL、Python 回调、异常翻译

- `_ge_pass_native.so`
- 由 Python import 的 helper extension
- 负责 `Graph` / `PassContext` / `MatchResult` 等 native-backed wrapper 与 helper
- 不承载用户可继承的 pass 基类

### 10.2 版本策略

正式支持矩阵：

- `cp39`
- `cp310`
- `cp311`
- `cp312`

这些子 wheel 承载的是 Python pass bridge / adapter 相关的 `pybind11` 扩展，而不是替换现有 `ge.graph` 的全部 Python 封装。

发布链路需要覆盖上述 Python 版本的构建能力，但这不等价于“单机必须同时安装所有 Python 版本”。推荐按多版本构建矩阵组织：

- 每个构建 job/container 只负责一个 Python minor 版本
- 每个 job 产出对应 tag 的 native 子 wheel
- 主 wheel 仍保持单份构建

换句话说，要求的是“整体发布流水线覆盖 `cp39-cp312`”，而不是“每台开发机或构建机必须同时具备全部版本”。

### 10.3 安装策略

V1 不做安装时 codegen，也不规划单独的 `prepare` 预编译命令。原因包括：

- 标准 wheel 缺少稳定、通用的 post-install 编译机制
- 安装时的 Python 环境不一定就是最终运行时环境
- 安装机不一定具备编译器和开发头文件
- 一旦安装期自动编译失败，可能把纯 Python 部分的可用性也一起拖垮

因此建议采用两层策略：

1. 主流版本走预编译 native 子 wheel
2. 非覆盖版本走运行时 fallback codegen 兜底

也就是说，安装阶段只负责把主 wheel 和可用的 native 子 wheel 安装到位；若当前 Python 版本没有命中预编译产物，再由运行时按需触发 fallback。

### 10.4 fallback

当当前 Python 版本没有命中预编译子 wheel 时：

- 主 wheel 直接进入 runtime fallback 流程
- 在本地缓存目录生成并编译对应版本的 bridge artifact set
- 成功则启用 Python pass
- 失败则禁用 Python pass，但不影响原有 C++ pass 流程

这里需要特别约束 fallback 的边界：

- fallback codegen 不生成用户 pass 代码
- fallback codegen 不改写 `ge_compiler.so`
- fallback codegen 的目标是生成可替换的 bridge artifact set，而不是局部 patch
- fallback 产物需要同时覆盖 `libge_python_pass_bridge.so` 与 `_ge_pass_native.so`
- fallback 产物承载完整的 Python 版本敏感 bridge 逻辑，并复用与 `ge_compiler.so` 约定好的稳定协议

### 10.5 本地验证约束

当前开发环境中 Python 为 `3.13`，而正式矩阵为 `cp39-cp312`。因此本地验证必须依赖 fallback 或开发态本地编译能力，不能假定预编译包直接可用。

### 10.6 pybind 模块边界

V1 建议把 pybind 侧内容控制在“pass bridge 必需能力”范围，不扩大到整个 `ge.graph`。建议拆成以下边界：

- 主 wheel 中的纯 Python 代码
- `ge.pass.base`
- `ge.pass.registry`
- `ge.pass.bootstrap`
- `ge.pass.runtime`
- `ge.pass._bridge`

- `ge_compiler.so` 内部稳定核心
- `PassPluginLoader`
- `PassRegistry` 注册与运行期路由
- `descriptor_key + instance_id` 生命周期协议
- adapter 回调、异常翻译、错误码映射
- 与独立内部 bridge `.so` 交互的稳定接口

- 预编译 / fallback 生成的独立内部 bridge `.so`
- Python 版本敏感的 `Python.h` / `pybind11` 绑定代码
- Python 解释器初始化、GIL 管理、模块导入、异常转译
- 调用 `ge.pass._bridge` 的统一运行路径

- 预编译 / fallback 生成的 `_ge_pass_native.so`
- `Graph` / `PassContext` / `MatchResult` / `NodeOutput` 等正式 Python wrapper 的构造与转换
- Python 侧直接 import 的 helper 与工厂接口
- 对 `ge.pass.base` 提供可选的 native-backed 对象来源

换句话说：

- `libge_python_pass_bridge.so` 的职责是“支撑 Python pass 接入 GE”
- `_ge_pass_native.so` 的职责是“为 Python pass 暴露 native-backed 对象和 helper”
- 二者都不是“重写现有 Python 图 API”

不同 Python 版本之间的差异，原则上不体现在维护多份不同语义的 `.cc` 文件，而主要体现在：

- 使用同一套模板或同一套源码
- 编译时的 Python include / libpython / extension suffix / rpath 等构建参数不同
- 个别兼容宏、条件编译或生成元数据不同

也就是说，后续不建议按 `cp39/cp310/cp311/cp312` 长期维护多份手写 bridge 源码分支。

### 10.7 pybind 子 wheel 组织建议

建议采用“主 wheel + 内部 bridge native wheel”的组织方式：

- 主 wheel 包名
- 保持 `ge_py`

- native bridge wheel
- 以单独包名承载，例如逻辑上可命名为 `ge_py_pass_bridge`
- wheel tag 对应 `cp39-cp312`

主 wheel 中的 `ge.pass.runtime` 负责：

1. 识别当前 Python 版本
2. 解析并装载匹配的 bridge 产物元数据
3. 若未命中预编译模块，则进入 fallback codegen
4. 将最终 bridge 产物路径与入口信息提供给 GE 内部 loader
5. GE 内部 loader `dlopen` `libge_python_pass_bridge.so` 并建立回调入口
6. `libge_python_pass_bridge.so` 再从同目录加载 `_ge_pass_native.so`

这样主 wheel 逻辑固定，native wheel 只负责不同 Python 版本下的 bridge 实现。

这里要进一步明确一条兼容原则：

- 运行时最终选中的 bridge 产物，应以“预编译产物 > fallback 产物”的优先级覆盖
- 不能要求在 `ge_compiler.so` 链接期就决定要用哪一份生成产物
- 更合理的方式是先由 Python 侧或配置侧解析出目标 bridge 产物，再由 GE 内部 loader `dlopen`
- 因此生成产物需要通过稳定模块名或稳定 C ABI 被动态加载，而不是让 run 包内置 `.so` 成为唯一硬链接目标

从扩展性角度看，bridge 不应继续编入 `ge_compiler.so`。当前若存在这类实现，只能视为临时 bring-up 偏差，而不是正式架构。

### 10.8 fallback codegen 边界

fallback codegen 建议直接生成整套 bridge artifact set，而不是只生成某个局部 wrapper helper。输入固定为：

- 当前 Python 版本
- `libge_python_pass_bridge.so` / `_ge_pass_native.so` 的统一源码或模板
- 当前仓导出的稳定头文件
- 当前 Python 环境对应的 include / libpython / extension suffix 等构建参数
- 当前 run 包暴露的稳定链接依赖

输出固定为：

- 本地缓存目录中的 `libge_python_pass_bridge.so`
- 本地缓存目录中的 `_ge_pass_native.so`
- 对应 manifest / 元数据文件

缓存 key 建议至少包含：

- Python major.minor
- bridge 模板源码 hash
- 编译参数 hash
- GE 版本标识

这样可避免模板更新后误命中旧缓存。

推荐的链接与装载关系如下：

1. `ge_compiler.so` 不在链接期依赖某个 fallback 生成物
2. 运行时解析出最终要使用的 bridge 产物路径
3. GE 内部 loader `dlopen` 该 bridge `.so`
4. bridge `.so` 再通过稳定 ABI 与 `ge_compiler.so` 交互

这样才能保证“生成出来的 `.so` 优先生效”，而不是永远被 run 包里预置的版本覆盖。

### 10.9 当前工程与后续 codegen 的兼容策略

当前工程已经把 `python_fusion_base_pass_pybind_bridge.cc` 从 `ge_compiler.so` 中拆出，第一批改为由 `python_fusion_base_pass_bridge_loader.cc` 负责运行时装载 `libge_python_pass_bridge.so`。为了兼容后续 codegen 演进，后续实现仍需持续遵守以下边界：

- 不把 Python 版本敏感逻辑固化进 run 包自带的 `ge_compiler.so`
- `ge_compiler.so` 只保留稳定 loader、注册表、adapter 协议和最小交互面
- 独立 bridge `.so` 承担完整的 Python 敏感逻辑，并成为预编译 / fallback 的统一替换目标
- `descriptor_key + instance_id`、adapter 回调协议、错误码翻译、holder 生命周期等核心语义保持在 compiler 侧稳定

换句话说，若目标是产品化支持后续扩展，那么独立 bridge `.so` 不应作为“后面再挪”的优化项，而应作为一开始的正式架构边界。

## 11. ATC 扩展设计

为后续 Python ATC 入口做统一预留，当前建议分成两层：

- 当前主路径
- `ASCEND_GE_PY_PASS_PATH`

- 后续产品化入口
- CLI / 内部 option 可以再补显式参数，但最终都应归一到 `ge.pass.bootstrap.load_pass_plugins()` 的统一发现协议

- 与 native companion 模块相关的选择逻辑
- 不建议让用户直接指定某个 pybind bridge 源码或生成脚本
- 更适合由 `ge.pass.runtime` 统一决定“预编译 / fallback”产物选择

后续 Python ATC 入口不应再设计第二套发现机制，而是直接复用：

- `ge.pass.bootstrap.load_pass_plugins()`
- `ge.pass.bootstrap.get_registered_passes()`

## 12. 文件级开发计划

### 12.1 Python 包与发现层

修改和新增如下文件：

- `api/python/ge/setup.py`
- `api/python/ge/ge/__init__.py`
- `api/python/ge/ge/pass/__init__.py`
- `api/python/ge/ge/pass/base.py`
- `api/python/ge/ge/pass/registry.py`
- `api/python/ge/ge/pass/pattern.py`
- `api/python/ge/ge/pass/match_result.py`
- `api/python/ge/ge/pass/bootstrap.py`
- `api/python/ge/ge/pass/runtime.py`
- `api/python/ge/ge/pass/_bridge.py`

职责如下：

- 定义三类 pass 的 Python 基类
- 提供装饰器和注册表
- 实现环境变量主路径发现逻辑，并为后续 `entry_points` 预留扩展
- 统一 bridge 对外接口
- 承载 wheel 选择与 fallback 管理

其中 `base.py` 的正式方向需要明确分两层：

- 用户继承层
- 继续暴露纯 Python 的 `FusionBasePass` / `PatternFusionPass` / `DecomposePass`
- 这里不要求用户继承 native C++ 基类

- wrapper 来源层
- `PassContext` / `MatchResult` 等对象优先从 `_ge_pass_native` 取得 native-backed 实现
- 当 `_ge_pass_native` 尚未交付或本地 bring-up 验证时，允许 `base.py` 保留兼容 shim 或 placeholder，以便 bridge 拆分可先行联调

### 12.2 Python graph wrapper 补齐

修改和新增如下文件：

- `api/python/ge/ge/graph/__init__.py`
- `api/python/ge/ge/graph/graph.py`
- `api/python/ge/ge/graph/node.py`
- `api/python/ge/ge/graph/tensor.py`
- `api/python/ge/ge/graph/tensor_desc.py`
- `api/python/ge/ge/_capi/pygraph_wrapper.py`

职责如下：

- 补齐 borrowed handle
- 暴露 tensor desc/shape
- 增补 node 的输入输出 desc 能力
- 补常量 tensor 读取接口

### 12.3 C wrapper 与 native bridge

修改和新增如下文件：

- `api/python/ge/ge_api_c_wrapper/c_graph.cc`
- `api/python/ge/ge_api_c_wrapper/c_gnode.cc`
- `api/python/ge/ge_api_c_wrapper/c_tensor.cc`
- `api/python/ge/ge_api_c_wrapper/c_match_result.cc`
- `api/python/ge/ge_api_c_wrapper/ge_api_c_wrapper_utils.h`
- `compiler/graph/fusion/pass/pass_plugin_loader.cc`
- `compiler/graph/fusion/pass/pass_plugin_loader.h`
- `compiler/graph/fusion/pass/python_fusion_base_pass_bridge_c_api.h`
- `compiler/graph/fusion/pass/python_fusion_base_pass_bridge_loader.cc`
- `compiler/graph/fusion/pass/python_fusion_base_pass_pybind_bridge.cc`
- `compiler/graph/fusion/pass/python_fusion_base_pass_pybind_bridge.h`
- 新增 `_ge_pass_native.so` 的源码、导出头和构建脚本
- `api/python/ge/ge_api_c_wrapper/CMakeLists.txt`
- `api/python/ge/CMakeLists.txt`
- `compiler/CMakeLists.txt`

职责如下：

- 为 Python graph wrapper 提供 C 接口
- 提供基于 `pybind11` 的 Python pass bridge / helper so
- 接入 wheel 打包与安装

其中建议进一步拆分责任：

- `c_graph.cc` / `c_gnode.cc` / `c_tensor.cc` / `c_match_result.cc`
- 继续服务 `ge.graph` / `ge.es` 的 ctypes 路线

- 独立 bridge `.so`
- 负责 Python 运行时初始化、descriptor 同步、holder 管理、adapter 原生逻辑以及 Python/C++ 对象转换
- 负责承接预编译 / fallback 产物

- `_ge_pass_native.so`
- 负责 `Graph` / `PassContext` / `MatchResult` 等 native-backed wrapper 与 helper
- 负责与 `base.py` 的对象来源对接
- 不承载用户 pass 基类，也不要求用户直接 import C++ pass 基类继承

- `pass_plugin_loader.cc/.h`
- 负责定位并 `dlopen` bridge `.so`
- 负责和 bridge `.so` 的稳定 ABI 对接

- `python_fusion_base_pass_bridge_c_api.h`
- 定义 bridge loader 与 `libge_python_pass_bridge.so` 之间的稳定 C ABI
- 当前入口为 `GeGetPythonFusionBasePassBridgeApi()`

- `python_fusion_base_pass_bridge_loader.cc`
- 位于 `ge_compiler.so` 一侧
- 负责 `dladdr` 定位、`dlopen/dlsym`、缓存 bridge API、以及把 registrar 回调传入 bridge
- 当前显式使用 `RTLD_GLOBAL` 装载 bridge，以便 embedded CPython 后续导入标准库/native extension 时能解析到 `libpython` 符号

- `python_fusion_base_pass_pybind_bridge.cc/.h`
- 位于 `libge_python_pass_bridge.so` 一侧
- 负责 Python 运行时初始化、descriptor 同步、holder 生命周期和 `create/run/destroy` 回调实现
- 对 `pass_plugin_loader` 暴露稳定 ABI，对 Python 侧复用 `bootstrap / _bridge` 协议

正式架构边界应是“bridge artifact set 可替换，`ge_compiler.so` 稳定”。其中：

- `libge_python_pass_bridge.so` 是 GE 内部 loader 视角的主入口
- `_ge_pass_native.so` 是 Python 视角的 helper extension
- 二者必须作为同一版本、同一构建 key 的配套产物管理
- 当前第一批已把 `python_fusion_base_pass_pybind_bridge.cc` 从 `ge_compiler` target 中迁出，并新增 `ge_python_pass_bridge` target 产出 `libge_python_pass_bridge.so`
- `ge_compiler.so` 当前只保留 loader、adapter、registry/runtime entry 等稳定语义；bridge so 才直接依赖 `Python3::Python` 与 `pybind_options`

### 12.4 Pass 注册核心改造

修改如下文件：

- `compiler/graph/fusion/pass/pass_registry.cc`
- `compiler/graph/fusion/pass/fusion_pass_executor.cc`
- 新增创建期上下文管理文件，例如：
- `compiler/graph/fusion/pass/pass_create_context.h`
- `compiler/graph/fusion/pass/pass_create_context.cc`

职责如下：

- 在 `create_fn()` 调用点注入 TLS 创建上下文
- 让通用 creator 能按 `pass_name` 找到对应 Python descriptor
- 保持现有 C++ pass 行为不变

建议职责再细化为：

- `pass_create_context.h/.cc`
- 定义 TLS 上下文与 RAII scope

- `fusion_pass_executor.cc`
- 在 `InitPassesIfNeed` 中围绕 `create_fn()` 加 scope

- bridge 注册函数
- 将 Python pass descriptor 注册为“固定 creator 函数 + pass_name 元数据”

说明：

- `graph_fusion.cc` 属于 legacy 兼容链路，不纳入本方案后续支持范围
- `REGISTER_CUSTOM_PASS` 的后续支持走独立扩展阶段，但仍复用同一套 descriptor / bridge / session 机制

### 12.5 A/B 分工与联调边界

当前建议按以下边界并行推进：

- A 负责 `libge_python_pass_bridge.so`、`pass_plugin_loader`、`ge_compiler.so` 稳定 ABI、adapter 路由、fallback 装载，以及现有 `ge.graph.Graph` 的 borrowed view 接入
- B 负责 `_ge_pass_native.so`、`base.py`、`PassContext` / `MatchResult` 的 native-backed wrapper，以及 Python sample / Python API 的补齐

B 需要明确交付：

- `_ge_pass_native.so` 的构建脚本与模块导出
- `PassContext` borrowed view wrapper
- `MatchResult` 最小可用 wrapper
- 必要的 helper / 工厂接口，供 `libge_python_pass_bridge.so` 构造 Python 对象
- `base.py` 中 `PassContext` / `MatchResult` 的 native-backed 接入与兼容导出
- Python sample 和 Python API 补齐所需的最小能力清单

A 需要明确交付：

- `graph.py` 中 `Graph._create_from(handle, owns_handle, owner)` 的 borrowed / non-owning 语义
- `python_fusion_base_pass_pybind_bridge.cc` 中 `BuildPythonGraph()` 对现有 `ge.graph.Graph` 的正式接入
- `libge_python_pass_bridge.so` 与 `_ge_pass_native.so` 的桥接集成点

关于 `Graph` 这条边界，需要特别固定如下原则：

- `Graph` 优先复用当前已经存在的 `ge.graph.Graph`
- `_ge_pass_native.so` 不再引入第二套用户可见的 `Graph` 类型
- A 负责把 runtime `GraphPtr` 以 borrowed view 方式接到现有 `ge.graph.Graph`
- B 不直接拥有 `Graph` 类型本身，而是围绕 `PassContext` / `MatchResult` / helper 提供配套能力

B 完成后，`base.py` 应收敛为：

- `FusionBasePass` / `PatternFusionPass` / `DecomposePass` 仍然保持纯 Python 基类
- `PassContext` / `MatchResult` 优先 re-export 或包装 `_ge_pass_native` 提供的类型
- 仅在 `_ge_pass_native` 缺失的开发联调场景下保留兼容 shim

A 在本地拆分 bridge `.so` 与 loader 时，可先不依赖 `_ge_pass_native`，采用以下临时验证策略：

- 先继续使用 `FusionBasePass` 现有纯 Python 合同类
- `_bridge.py` 与 bridge `.so` 先验证 descriptor、holder、create/run/destroy、`dlopen`、fallback 产物选择
- 涉及 `PatternFusionPass` 的正式端到端验收，等 B 的 `_ge_pass_native` 落地后再合流完成

补充约束：

- A 不拥有 `base.py`，只消费 B 暴露出来的稳定 Python 接口
- B 不直接拥有 `libge_python_pass_bridge.so`，只提供 bridge 需要使用的稳定 Python / native helper 能力

### 12.6 ATC 参数接入

修改如下文件：

- `api/atc/main_impl.cc`

职责如下：

- 当前不新增新的用户 pass 路由参数
- 后续若补 CLI / option，也应最终归一到 `ASCEND_GE_PY_PASS_PATH` 或 `ge.pass.bootstrap` 的统一发现协议

### 12.7 文档、样例、测试

新增和修改如下文件：

- `examples/fusion_pass/README.md`
- `examples/fusion_pass/python_pass开发指南.md`
- `examples/fusion_pass/*/python/*`
- `tests/ge/ut/ge/graph/pyge_tests/*_test.py`
- `tests/ge/python_pass/*`

职责如下：

- 给出 Python sample
- 给出用户使用文档
- 完成单测与集成验证

## 13. 分阶段实施建议

说明：

- 本设计文档负责阶段定义、接口边界、A/B 协作约束与验收口径
- `PLAN.md` 只负责维护按阶段拆开的 checklist 与当前完成状态

### 13.1 并发拆分原则

建议按两条并行工作流推进，尽量做到“文件写集分离、接口先冻结、每两周形成一次可验收增量”。

并行拆分遵循以下原则：

- 先冻结两类公共接口，再并发开发：
  - `ge.pass._bridge` 与 native bridge 之间的 descriptor / callback 协议
  - `ge.graph` / `ge.es` 需要补齐的最小 Python API 清单
- Python 层与 native 层尽量使用不同写集，减少联调前的代码冲突。
- 每个阶段都可以做阶段内验收，但正式里程碑验收以“双周节点”为主，分别落在阶段二和阶段四结束时。
- 阶段一到阶段四按“先接口、再单链路、再全类型、再交付”的顺序推进，避免同时铺太多高风险改动。

### 13.2 并行工作流 A：native bridge 与注册核心

该工作流聚焦 C++/pybind/运行时接入，负责打通真正的执行链路。

建议承接内容如下：

- `FusionBasePass` / `PatternFusionPass` / `DecomposePass` 的 C++ bridge
- `CreateFusionPassFn + TLS 创建上下文 + 进程级注册表`
- pybind native 模块
- session、内存管理、GIL 与锁、异常隔离
- `MatchResult`、pattern / replacement 的 native 适配
- `--py_pass_path`、`--py_pass_module` 的 GE / ATC 参数接入
- native 构建、wheel 中 native 子包装配、fallback 编译入口

建议主要修改以下文件：

- `inc/external/ge/fusion/pass/fusion_pass_reg.h`
- `compiler/graph/fusion/pass/fusion_pass_reg.cc`
- `compiler/graph/fusion/pass/pass_registry.cc`
- `api/python/ge/ge_api_c_wrapper/py_pass_bridge.{h,cc}`
- `api/python/ge/ge_api_c_wrapper/*.cc`
- `api/python/ge/CMakeLists.txt`
- `api/python/ge/ge_api_c_wrapper/CMakeLists.txt`
- `api/atc/main_impl.cc`

### 13.3 并行工作流 B：Python API、样例与验证

该工作流聚焦 Python 用户接口、开发体验和验证资产，负责把“可写、可测、可交付”这条链补齐。

建议承接内容如下：

- `ge.pass` Python 包
- bootstrap / registry / decorator / descriptor
- `ge.graph` Python wrapper 补齐
- `TensorDesc` / `Shape` / `Node` 的 Python 侧接口整理
- 9 个 Python sample 对照版
- Python UT、样例验证脚本、用户文档
- `setup.py` 中 Python 包组织、entry_points、开发态加载逻辑

建议主要修改以下文件：

- `api/python/ge/setup.py`
- `api/python/ge/ge/__init__.py`
- `api/python/ge/ge/pass/*`
- `api/python/ge/ge/graph/graph.py`
- `api/python/ge/ge/graph/node.py`
- `api/python/ge/ge/graph/tensor.py`
- `api/python/ge/ge/_capi/pygraph_wrapper.py`
- `examples/fusion_pass/*/python/*`
- `api/python/ge/tests/*`
- `tests/ge/python_pass/*`
- `docs/ge_python_pass_v1_design.md`

### 13.4 阶段一

目标是先把 Python API 形态稳定下来，并冻结两条并发工作流之间的接口。

本阶段建议完成：

工作流 A：

- 定义 native bridge 与 `ge.pass._bridge` 之间的 descriptor / callback 协议
- 明确 `CreateFusionPassFn + TLS 创建上下文 + 进程级注册表` 的最小实现边界
- 梳理 `FusionBasePass` 首条链路所需的 C++ 注册与创建路径
- 输出 pybind native 模块的最小边界，明确哪些对象由 pybind 承载，哪些继续走 C wrapper

工作流 B：

- 落 `ge.pass` Python 包骨架
- 落 bootstrap、registry、decorator、descriptor 的 Python 侧实现
- 落 graph wrapper 最小补齐方案
- 冻结 `ge.graph` / `ge.es` 最小能力清单
- 给出至少 2 个 Python sample 的原型写法，验证接口风格是否顺手

本阶段结束时，应能做到：

- Python sample 能在纯 Python mock 环境完成导入与注册
- 环境变量主路径发现机制完成 Python 侧单测，`entry_points` 留到后续阶段
- 不依赖 native bridge，也能验证 Python API 设计没有明显阻塞点

### 13.5 阶段二

目标是打通第一条端到端链路，并形成第一次正式验收版本。

本阶段建议完成：

工作流 A：

- 落 `FusionBasePass` 所需的 C wrapper
- 落 pybind bridge
- 落上层统一 pass 插件加载入口
- 打通 descriptor 到 C++ 注册链路
- 接入最小 session、内存管理、锁/GIL 策略
- 打通 `FusionBasePass` 的 create / execute / destroy 全链路

工作流 B：

- 完成 `ge.pass` 首版可用实现，并与 native bridge 协议对齐
- 完成环境变量主路径的真实加载逻辑
- 提供至少 1 个 `FusionBasePass` Python sample
- 补齐 `FusionBasePass` 所需的 Python 侧最小 graph API
- 落首批 Python 单测和样例验证脚本

本阶段结束时，应能做到：

- 至少 1 个 `FusionBasePass` Python sample 端到端跑通
- Python 异常传播、导入失败隔离、重复初始化幂等具备可测结果
- 形成第一批可联调的 native + Python 组合产物

### 13.6 阶段三

目标是覆盖三类 pass，并把核心 wrapper 缺口补齐。

本阶段建议完成：

工作流 A：

- 打通 `PatternFusionPass` 的 native bridge
- 打通 `DecomposePass` 的 native bridge
- 接入 `MatchResult`
- 补齐 pattern / match / replacement 三段所需的 native 适配
- 补齐 `GeUtils.InferShape` 与 `GeUtils.CheckNodeSupportOnAicore` 的 native 暴露

工作流 B：

- 补齐 `Node` / `TensorDesc` / `Shape` / `GeUtils` 相关 Python 接口
- 完成 `PatternFusionPass` 与 `DecomposePass` 的 Python 基类与回调协定
- 开始迁移全部 9 个 sample，并优先迁移能覆盖核心语义的样例
- 补齐 `MatchResult` 的 Python 侧可读包装
- 增补集成测试和异常路径测试

本阶段结束时，应能做到：

- 三类 pass 都具备可执行的 Python 示例
- `PatternFusionPass` 的 pattern / match / replacement 三段语义可测
- `DecomposePass` 的 `meet_requirements` / `replacement` 可测

### 13.7 阶段四

目标是形成可交付版本，并完成第二次正式验收。

本阶段建议完成：

工作流 A：

- 接入 `--py_pass_path`、`--py_pass_module` 的 GE / ATC 参数
- 完成 native 子 wheel 组装
- 打通版本选择与 fallback 编译主流程
- 收口 bridge 卸载、重复加载、异常隔离等稳定性问题

工作流 B：

- 完成 9 个 sample 的 Python 对照版
- 完成 Python 单测、集成测试、打包与安装测试
- 完成 `entry_points` 自动发现与环境变量主路径验证
- 完成用户文档、样例文档和开发说明

本阶段结束时，应能做到：

- 9 个 sample 全部提供 Python 对照版
- 开发态与发布态两条使用路径都可验证
- 形成可用于评审和试用的交付件

### 13.8 扩展阶段：`REGISTER_CUSTOM_PASS`

目标是在不新增第二套 Python bridge 的前提下，把 legacy custom pass 也纳入同一套 Python 化基础设施。

本阶段建议完成：

工作流 A：

- 接入 `REGISTER_CUSTOM_PASS` 所在执行链路
- 新增 `PythonLegacyCustomPassAdapter`
- 复用现有 descriptor / TLS / bridge / session / `instance_id` 机制
- 补齐 legacy custom pass 所需的 C++ 适配层

工作流 B：

- 扩展 Python 注册元数据以覆盖 legacy custom pass 所需字段
- 提供至少 1 个 `REGISTER_CUSTOM_PASS` 的 Python 示例
- 补齐 legacy custom pass 对应的 Python 单测与集成测试
- 更新用户文档，说明三类 pass 与 legacy custom pass 的使用差异

本阶段结束时，应能做到：

- `REGISTER_CUSTOM_PASS` 具备 Python 化能力
- 不新增第二套 Python bridge / registry / bootstrap
- 与三类 pass 共享同一套生命周期和实例隔离语义

## 14. 验证与验收要求

### 14.1 测试分层

V1 的测试建议分四层组织：

- Python 单测：
  - `registry`、`decorator`、`bootstrap`
  - 环境变量主路径、后续 `entry_points` 自动发现
  - descriptor 规范化
  - borrowed handle 的 stale 检查
- C++ / native 单测：
  - bridge 初始化与重复初始化
  - TLS 创建上下文
  - 动态注册
  - session 生命周期
  - 异常隔离
- 集成测试：
  - `FusionBasePass`
  - `PatternFusionPass`
  - `DecomposePass`
  - `MatchResult`
  - `GeUtils.InferShape`
  - `GeUtils.CheckNodeSupportOnAicore`
- 打包与安装测试：
  - 主 wheel 安装
  - native 子 wheel 选择
  - 无匹配版本时 fallback 编译
  - 开发态路径 / 模块直传

### 14.2 阶段验收口径

每个阶段都可以做阶段内验收，建议采用“必过项 + 可选项”方式。

阶段一验收必过项：

- `ge.pass` 包可导入
- 装饰器注册链路可用
- 四种发现机制具备 Python 单测
- 至少 2 个 Python sample 能在 mock runner 中完成注册

阶段二验收必过项：

- `FusionBasePass` 端到端打通
- 路径模式与模块模式可真实驱动 native bridge
- Python pass 导入失败可隔离
- Python pass 执行异常可隔离
- 重复初始化不崩溃

阶段三验收必过项：

- `PatternFusionPass` 可执行
- `DecomposePass` 可执行
- `MatchResult` 可读命中节点与 captured tensor
- `GeUtils.InferShape` 与 `GeUtils.CheckNodeSupportOnAicore` Python wrapper 可用

阶段四验收必过项：

- 9 个 sample 的 Python 对照版全部可执行
- `entry_points` 自动发现可用
- 环境变量兜底可用
- wheel 打包和安装链路可验证
- 无匹配版本时 fallback 可用或至少具备可复现实验结果

### 14.3 双周里程碑验收

考虑到项目以“两周”为节奏推进，建议把正式验收节点落在阶段二和阶段四结束时。

第一个双周验收点对应阶段一 + 阶段二：

- 目标：形成第一条完整链路
- 通过标准：
  - `FusionBasePass` 端到端跑通
  - Python API 和 native bridge 的接口已冻结
  - 环境变量主路径具备真实可用性
  - Python 单测与 native 核心单测形成首批稳定用例

第二个双周验收点对应阶段三 + 阶段四：

- 目标：形成可交付版本
- 通过标准：
  - 三类 pass 全覆盖
  - 9 个 sample 完整跑通
  - 开发态与发布态都具备验证结果
  - 打包、安装、fallback、异常隔离有完整测试记录

扩展阶段验收建议单独进行，不与阶段四的首批交付验收绑死。原因是 `REGISTER_CUSTOM_PASS` 复用度高，但执行路径与首批三类 pass 不同，单独验收更有利于控制风险和排查边界问题。

### 14.4 建议验收输出物

每次正式验收建议至少沉淀以下输出物：

- 测试结果汇总表：
  - 用例名称
  - 覆盖能力点
  - 执行结果
  - 失败原因与结论
- sample 执行记录：
  - 输入模型或脚本
  - 触发的 pass
  - 关键日志或结果摘要
- 已知问题列表：
  - 是否阻塞下一阶段
  - 规避方式
  - 计划修复阶段

### 14.5 总体验收维度

V1 最终建议按以下维度做总体验收：

- 开发态环境变量主路径可用
- `entry_points` 自动发现可用
- 环境变量主路径可用
- `FusionBasePass` 可执行
- `PatternFusionPass` 可执行
- `DecomposePass` 可执行
- `GeUtils.InferShape` Python wrapper 可用
- `GeUtils.CheckNodeSupportOnAicore` Python wrapper 可用
- Python pass 导入失败可隔离
- Python pass 执行异常可隔离
- 无匹配版本时 fallback 可用

### 14.6 当前实现与待完成差异

截至当前阶段，已经打通并完成验证的主链是：

- `FusionBasePass` 的最小端到端链路
- Python 侧环境变量主路径发现
- C++ 侧 `PassRegistry -> FusionPassExecutor -> adapter -> pybind bridge -> Python pass` 的端到端 UT

当前已具备的实现特征：

- `PassRegistry` 已支持 Python descriptor 注册与创建期 TLS 上下文
- 已有 `PythonFusionBasePassAdapter`
- 已有独立 `libge_python_pass_bridge.so` 及其 loader / C ABI
- Python 侧已有 `bootstrap / registry / _bridge`
- `FusionBasePass` 相关 Python 单测与 C++ 端到端 UT 已可通过
- `FusionBasePass` 已收敛到“静态 `descriptor_key` + 动态 `instance_id`”模型，adapter 默认独占自己的 Python pass 实例，不再复用共享 holder
- Python bridge 的公开接口已收口到正式生命周期方法，不再暴露 `Reset...ForUt` 这类测试专用 API；UT 通过复用 `UnloadPythonFusionBasePasses()` 做清理
- `ge_compiler.so` 已不再直接链接 `Python3::Python`；Python 版本敏感依赖已收敛到 `libge_python_pass_bridge.so`
- 当前第一批本地验证仍先不依赖 `_ge_pass_native.so`，`PatternFusionPass` 的最终验收仍需等 B 的 native helper 合流

当前仍待完成的关键项包括：

- `PatternFusionPass` 的 native bridge 与 Python 执行链路
- `DecomposePass` 的 native bridge 与 Python 执行链路
- `MatchResult`、`Graph/Node/Tensor/TensorDesc/Shape` 的正式 wrapper
- 环境变量主路径与后续 `entry_points` 的产品化入口
- 让 `libge_python_pass_bridge.so` 与 `_ge_pass_native.so` 形成正式的 bridge artifact set，并补齐同目录装载 / fallback / manifest 协议
- 多版本 native 子 wheel 与 fallback codegen
- `PatternFusionPass`、`DecomposePass`、`REGISTER_CUSTOM_PASS` 继续沿用“静态 `descriptor_key` + 动态 `instance_id`”模型完成收敛
- 更完整的 session / 生命周期 / 卸载语义产品化落地
- `REGISTER_CUSTOM_PASS` 的后续扩展支持

结合当前方案选择，后续实现任务还需要特别补齐：

- 新增 `PythonPatternFusionPassAdapter`，并明确其只覆盖 `Patterns()` / `MeetRequirements()` / `Replacement()`
- 新增 `PythonDecomposePassAdapter`，并明确其只覆盖 `MeetRequirements()` / `Replacement()`
- 为 `MatchResult`、`Pattern`、`replacement graph` 补专用的 Python/C++ 转换层
- 在 bridge 中为三类 pass 分别提供更细粒度的回调入口，而不是继续复用 `FusionBasePass` 当前的单一 `run()` 调用路径
- 明确 `libge_python_pass_bridge.so`、`_ge_pass_native.so`、`ge_compiler.so` 稳定核心三者之间的职责边界，避免后续在 `ge_compiler.so` 中继续堆积 Python 版本敏感逻辑

当前联调分工也需要明确：

- A 先完成独立 `libge_python_pass_bridge.so`、loader、fallback 装载与 `FusionBasePass` 回归验证
- B 并行完成 `_ge_pass_native.so`、`Graph` / `PassContext` / `MatchResult` wrapper 与 `base.py` 的 native-backed 接入
- `PatternFusionPass` 的正式端到端验收以两边合流后的 bridge artifact set 为准

另外需要特别说明的是：

- `FusionBasePass` 这条链已经不再使用“一个静态 key 对应一份共享 Python 实例”的旧语义
- 本文档定义的“静态 `descriptor_key` + 动态 `instance_id`”模型已在 `FusionBasePass` 上落地
- 后续阶段需要让 `PatternFusionPass`、`DecomposePass` 与 `REGISTER_CUSTOM_PASS` 对齐这套模型，避免把“Python pass 必须无状态”固化成产品约束
- `REGISTER_CUSTOM_PASS` 的设计也以这一目标为前提，不应再引入“一个静态 key 对应一份共享 Python 实例”的旧语义

## 15. 风险与关注点

- `CreateFusionPassFn` 如果直接改成 `std::function`，可能引入 `dlclose` 与全局析构顺序耦合风险，优先采用“函数指针 + TLS 创建上下文 + 进程级注册表”的方案。
- 当前 `Graph._create_from()` 默认拥有句柄，必须先修 borrowed 语义，否则运行时会有双释放风险。
- 本地开发环境是 Python 3.13，而正式 wheel 规划是 `cp39-cp312`，本地验证必须依赖 fallback 或开发态编译。
- V1 需要在文档和实现中明确区分两类 native 策略：`ge.graph` 继续沿用 ctypes/C wrapper，Python pass bridge 采用 `pybind11`。
- 如果继续把更多 Python 版本敏感逻辑直接编进 `ge_compiler.so`，后续 bridge artifact set 与 fallback 的演进空间会被压缩；因此后续实现必须把版本差异收敛到可替换的 `libge_python_pass_bridge.so` / `_ge_pass_native.so` 中。
- `PatternFusionPass` 的 Python 化不是简单函数回调，必须保证 pattern/match/replacement 三段语义与现有 C++ 框架一致。
- 在 B 的 `_ge_pass_native` 落地前，本地验证可以先不依赖它，但这只能用于独立 bridge `.so` 拆分与 `FusionBasePass` 回归；不能替代 `PatternFusionPass` 的最终验收。
- 9 个 sample 全部提供 Python 对照版会扩大 wrapper 覆盖面，需要优先保证主链路可用，再逐步补齐边角接口。

## 16. 与后续自定义算子 Python 化的复用边界

本方案不只是为 Python pass 单点服务，更是在铺设“GE/CANN 主框架安全调用 Python 扩展能力”的通用底座。

后续如果推进“自定义算子 Python 化”，本方案中的一大部分基础设施可以直接复用，但算子定义、交付和下沉相关能力仍然需要新增专属设计。

### 16.1 可直接复用的能力

以下能力后续可以直接复用到自定义算子 Python 化中：

- Python 插件发现协议：当前以环境变量主路径为基线，后续再补 `entry_points` 自动发现，这套协议可以抽象成通用的 Python 扩展发现框架。
- 主 wheel + native 子 wheel + fallback codegen：这一套“纯 Python 主包 + 多 Python 版本 native 伴生包 + 未命中版本本地兜底编译”的发布模式，本质上与 pass/custom op 无关。
- bridge 生命周期管理：Python 解释器初始化、重复初始化幂等、异常隔离、卸载顺序控制、日志与诊断都可以复用。
- GIL 与锁策略：当前文档中定义的“管理锁 + session 轻量状态 + GIL 精确包围 Python 回调”的策略，适用于后续绝大多数 Python 扩展接入点。
- 执行期 session / holder 模型：运行期对象和 Python wrapper 的 owner token、stale handle 检查、borrowed 对象失效后转 Python 异常而不是崩溃，这一套机制同样适用于自定义算子回调期对象。
- Python 注册表与 descriptor 模型：当前 pass 设计中的 registry、descriptor、bootstrap、bridge 出口可以演化为通用“Python extension registry”。
- Pythonic 约束：不要求用户手动释放对象、不要求手动管理 GIL、不要求用户显式 close/release 的体验目标，后续应继续保持。

如果只看“Python 能力正式接入 GE/CANN”的底座层，这一层的复用度预估可达到 `60%~70%`。

### 16.2 可部分复用的能力

以下能力可以复用一部分，但需要根据自定义算子的语义重新裁剪：

- `ge.graph` / `ge.es` wrapper：如果后续自定义算子 Python 化需要表达 schema、infer 逻辑、图级 replacement 或 eager 入图过程，这些 graph wrapper 仍然有价值；但它们不能替代算子 schema 自身的建模。
- 插件路径与安装路径管理：当前仓已经存在 custom opp 路径和 plugin manager 能力，例如 `graph_metadef/base/common/plugin/plugin_manager.cc` 中的 `custom_op_lib_path_` 相关逻辑，这说明“插件发现”和“自定义交付件安装路径”有现成基础；但 Python custom op 还需要定义更明确的 Python 包和 OPP 包之间的映射规则。
- 错误传播与降级策略：当前 pass 里的“单插件失败不拖垮主链路”思路仍然适用，但 custom op 往往比 pass 更靠近编译主流程，哪些错误允许降级、哪些错误必须 hard fail，需要重新分级。
- ATC 参数入口：本方案里为 `--py_pass_path`、`--py_pass_module` 预留的参数接入方式，后续可扩展到 Python custom op；但参数命名、优先级和与现有 custom opp 目录配置的关系还需要再定。

这一层更像“机制复用”，不是“实现直接拷贝”。复用比例大致在 `20%~30%`。

### 16.3 需要为自定义算子新增的能力

以下部分基本不能直接从 Python pass 方案里获得，后续需要单独设计：

- 自定义算子的 schema/OpDef 注册模型：包括输入输出、属性、约束、默认值、版本、命名空间。
- shape/type inference 的 Python 注册与执行模型。
- kernel 交付链路：例如 AscendC/Triton/TBE/host 侧实现、编译产物、二进制布局、版本校验。
- OPP 包布局与安装协议：Python 包、op proto、kernel 二进制、tiling 文件、配置文件之间的目录组织关系。
- 编译/运行时识别逻辑：ATC 和在线编译阶段如何发现、校验、下沉 Python custom op。
- 自定义算子与 framework adaptor 的衔接：例如当前 `examples/custom_op` 中展示的 PyTorch/TensorFlow 入图方式，这部分明显超出 pass 的职责范围。

如果后续目标只做到“Python 写 schema + infer + 注册”，那么当前 pass 方案带来的复用会更高；如果目标还包括“Python 侧完整驱动 kernel 开发、打包、发布”，新增工作量会明显增大。

### 16.4 复用结论

建议把“Python pass 化”和“Python custom op 化”看成两个阶段：

- 第一阶段先完成 Python pass，把 Python 插件接入、生命周期、内存管理、锁/GIL、打包与 fallback 这些通用底座做稳定。
- 第二阶段在这个底座上补自定义算子专属模型，包括 schema、infer、kernel 交付和 OPP 布局。

从项目维度粗估：

- 基础设施层复用：`60%~70%`
- 项目整体复用：`40%~50%`

这个比例已经足够说明，当前 Python pass 设计不是一次性方案，而是在提前建设后续 Python custom op 可以持续复用的公共底座。
