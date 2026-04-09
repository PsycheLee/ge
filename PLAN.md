# GE Pass Python化 V1 计划与当前进展

## 1. 目标范围

- 不强制用户先把 pass 打成 whl。
- 当前阶段先以环境变量方式作为主发现路径：
  - `ASCEND_GE_PY_PASS_PATH`
- `entry_points` 放到后续阶段补齐。
- Python pass 复用现有 GE pass 执行框架与 `ge.es` 构图能力，不新增第二套执行机制。
- 当前仓直接产出 `ge_py` 主 wheel 和多版本 native 子 wheel；未命中版本时由运行时 fallback 兜底。
- 正式产品化边界按 bridge artifact set 设计：
  - `libge_python_pass_bridge.so`
  - `_ge_pass_native.so`
- 当前最高优先级已切换为：
  - 把 Python 版本敏感逻辑从 `ge_compiler.so` 拆到独立 bridge artifact set
  - 为 `PatternFusionPass` 端到端打通准备 `Graph` / `PassContext` / `MatchResult` 的 native-backed wrapper
- `REGISTER_CUSTOM_PASS` 需要支持，但放在后续扩展阶段实施，并复用同一套 Python bridge / registry / session 机制。
- 后续主链路只围绕 `FusionPassExecutor` 演进，不再扩展到 `graph_fusion.cc`。

## 2. 当前已落地范围

当前真正打通并验证通过的范围是：

- Python `FusionBasePass` 的最小注册链路
- Python `FusionBasePass` 的最小创建/执行/销毁链路
- Python 侧发现骨架已经存在；当前需求已调整，后续要收敛为先支持环境变量主路径，再补 `entry_points`
- C++ 侧 `PassRegistry -> FusionPassExecutor -> Python adapter -> pybind bridge -> Python pass` 的端到端 UT
- 上层统一 pass 插件加载入口，统一收口 legacy custom pass 装载和 Python pass 注册
- `ge_compiler.so -> python_fusion_base_pass_bridge_loader.cc -> libge_python_pass_bridge.so -> ge.pass._bridge` 的拆分链路已在工作区打通并完成本地验证
- `ge_compiler.so` 已不再直接链接 `Python3::Python`；Python 版本敏感依赖已收敛到 `libge_python_pass_bridge.so`

当前还没有完成的范围是：

- `PatternFusionPass` 的 Python 化执行链路
- `DecomposePass` 的 Python 化执行链路
- `Graph/Node/Tensor/TensorDesc/Shape/MatchResult` 的正式 Python wrapper
- 环境变量主路径的产品化入口与 `entry_points` 后续补齐
- `_ge_pass_native.so` 合流后的完整 bridge artifact set
- 多版本 native 子 wheel与 fallback codegen
- `examples/fusion_pass` 的 Python 对照 sample

## 2.1 当前第一优先级目标

当前第一优先级的明确目标是：

- 先把 Python pass bridge 从 `ge_compiler.so` 中拆出，收敛为独立 bridge artifact set
- 在此基础上为 `PatternFusionPass` 端到端打通准备 native-backed `Graph` / `PassContext` / `MatchResult`
- 最终以 `PatternFusionPass` 端到端作为后续正式验收目标

为了达到这个目标，以下内容属于“必须正式完成”的范围：

- 发现机制先收敛到环境变量主路径
- 独立 `libge_python_pass_bridge.so` 的 loader / ABI / fallback 装载
- `_ge_pass_native.so` 的 `Graph` / `PassContext` / `MatchResult` 首批 wrapper
- `Graph` 的 borrowed / non-owning 语义补齐
- `base.py` 向 native-backed wrapper 收敛，但用户 pass 基类保持纯 Python
- 与之对应的 Python/C++ 测试和文档同步

以下内容不属于当前第一优先级的必须完成范围：

- `DecomposePass`
- `REGISTER_CUSTOM_PASS`
- `entry_points`
- 全量多版本 native 子 wheel 发布链

补充说明：

- 我本地拆分独立 bridge `.so` 和 loader 时，可以先不依赖 `_ge_pass_native.so`
- 这条本地验证路径只用于 `FusionBasePass` 回归和 bridge artifact set 装载验证
- `PatternFusionPass` 的最终验收仍依赖 B 交付 `_ge_pass_native.so`

## 2.2 当前代码量口径

截至当前工作区，Python pass 主链相关代码量建议按 `cloc` 的“有效代码量”口径看，也就是默认扣掉空行和注释后的代码行数。

- 纯新增文件有效代码量：约 `1060+` 行
  - `compiler/graph/fusion/pass/python_fusion_base_pass_adapter.h`
  - `compiler/graph/fusion/pass/python_fusion_base_pass_adapter.cc`
  - `compiler/graph/fusion/pass/python_fusion_base_pass_pybind_bridge.h`
  - `compiler/graph/fusion/pass/python_fusion_base_pass_pybind_bridge.cc`
  - `compiler/graph/fusion/pass/pass_plugin_loader.h`
  - `compiler/graph/fusion/pass/pass_plugin_loader.cc`
  - `api/python/ge/ge/pass/base.py`
  - `api/python/ge/ge/pass/registry.py`
  - `api/python/ge/ge/pass/bootstrap.py`
  - `api/python/ge/ge/pass/_bridge.py`
  - `api/python/ge/ge/pass/__init__.py`
  - `api/python/ge/ge/passes/__init__.py`
  - `api/python/ge/ge/__init__.py`
  - `api/python/ge/setup.py`
  - 上述 `15` 个新增文件，`cloc` 统计结果为 `1150+` 行有效代码
- 当前实现主链有效代码量：约 `1320+` 行
  - C++ 主链相关文件约 `937` 行有效代码
  - Python 主链相关文件约 `379` 行有效代码
- 当前测试相关有效代码量：约 `1080+` 行
  - `reg_pass_unittest.cc`
  - `fusion_pass_executor_unittest.cc`
  - `python_pass_bootstrap_test.py`
  - 上述 `3` 个测试文件，`cloc` 统计结果为 `1085` 行有效代码
- 当前“实现 + 验证”主链有效代码量：约 `2400+` 行
  - 这是更适合评审和排期参考的口径

说明：

- 这里不再使用整文件 `wc -l` 体量，因为那会把许可证头、空行、注释全部算进去，偏大。
- 这里也没有把整份 `compiler/CMakeLists.txt` 和 `tests/ge/ut/ge/CMakeLists.txt` 的全文件体量算入“新增代码量”，因为这两个文件是老文件上的局部改动，直接按整文件统计会继续放大数字。

## 3. 工作任务状态

### 3.1 已完成

| 工作流 | 阶段 | 任务 | 当前状态 | 代码位置 | 说明 |
| --- | --- | --- | --- | --- | --- |
| A | 阶段 1 | Python pass descriptor 注册表 | 已完成 | `compiler/graph/fusion/pass/pass_registry.h` `compiler/graph/fusion/pass/pass_registry.cc` | 当前 C++ 侧已维护 `PythonPassDescriptor`、`descriptor_key -> descriptor`、`pass_name -> create_context` |
| A | 阶段 1 | 创建期 TLS 上下文注入 | 已完成 | `compiler/graph/fusion/pass/pass_registry.h` `compiler/graph/fusion/pass/pass_registry.cc` | 通过 `PythonPassCreateScope` 在调用通用 creator 前注入当前 Python pass 路由信息 |
| A | 阶段 1 | `PassRegistry::CreatePass` 统一创建入口 | 已完成 | `compiler/graph/fusion/pass/pass_registry.cc` `compiler/graph/fusion/pass/fusion_pass_executor.cc` | 新 pass 流程已不直接裸调 `create_fn()` |
| A | 阶段 1 | C++ 侧注册链路 UT | 已完成 | `tests/ge/ut/ge/fusion/pass/reg_pass_unittest.cc` | 已覆盖 TLS 恢复、descriptor 解析、重复静态 key 拒绝等场景 |
| A | 阶段 2 | `FusionBasePass` adapter/runtime registry | 已完成 | `compiler/graph/fusion/pass/python_fusion_base_pass_adapter.h` `compiler/graph/fusion/pass/python_fusion_base_pass_adapter.cc` | 引入 `adapter` 和 `holder` 两层，并收敛为“descriptor 注册共享、holder/instance 按 adapter 独占”的运行时模型 |
| A | 阶段 2 | `FusionBasePass` pybind bridge | 已完成 | `compiler/graph/fusion/pass/python_fusion_base_pass_pybind_bridge.h` `compiler/graph/fusion/pass/python_fusion_base_pass_pybind_bridge.cc` | 已可初始化解释器、导入 `ge.pass._bridge`、按 `descriptor_key + instance_id` 创建 holder、执行 Python `run` |
| A | 阶段 2 | Python bridge 清理接口收口 | 已完成 | `compiler/graph/fusion/pass/python_fusion_base_pass_pybind_bridge.h` `compiler/graph/fusion/pass/python_fusion_base_pass_pybind_bridge.cc` `tests/ge/ut/ge/fusion/pass/fusion_pass_executor_unittest.cc` | 已移除对外 `Reset...ForUt` 测试专用接口，UT 改为复用正式 `UnloadPythonFusionBasePasses()` 生命周期入口 |
| A | 阶段 2 | 上层统一 pass 插件加载入口 | 已完成 | `compiler/graph/fusion/pass/pass_plugin_loader.h` `compiler/graph/fusion/pass/pass_plugin_loader.cc` | 保持“一个调用入口闭环”，同时避免把 Python 逻辑反向塞进 `graph_metadef/register` |
| A | 阶段 2 | 编译目标接入 | 已完成（待提交） | `compiler/CMakeLists.txt` | `ge_compiler` 已收敛为 `python_fusion_base_pass_adapter.cc + python_fusion_base_pass_bridge_loader.cc`，并新增 `ge_python_pass_bridge` target 产出 `libge_python_pass_bridge.so` |
| A | 阶段 2 | 产品初始化调用点统一接入 | 已完成 | `api/session/client/ge_api_v2.cc` `compiler/api/generator/ge_generator.cc` `compiler/api/aclgrph/ge_ir_build.cc` | 三个初始化入口已统一改为 `fusion::LoadPassPlugins(options)` / `fusion::UnloadPassPlugins()` |
| A | 阶段 2 | 端到端 UT 构建链打通 | 已完成 | `tests/ge/ut/ge/CMakeLists.txt` | `ut_fusion_pass_executor_utest` 已显式依赖 `es_ge_test`，并补齐 ES 生成头 include |
| A | 阶段 2 | `FusionBasePass` 端到端 UT | 已完成 | `tests/ge/ut/ge/fusion/pass/fusion_pass_executor_unittest.cc` | 已通过 native mock 和真实 Python bridge 两组用例 |
| B | 阶段 1 | Python pass 基类与装饰器 | 已完成 | `api/python/ge/ge/pass/base.py` `api/python/ge/ge/pass/registry.py` | 已提供 `FusionBasePass`、`PatternFusionPass`、`DecomposePass`、`PassStage`、注册装饰器 |
| B | 阶段 1 | Python 发现入口 | 已完成 | `api/python/ge/ge/pass/bootstrap.py` | 当前代码已收敛到环境变量 `ASCEND_GE_PY_PASS_PATH` 主路径；`entry_points` 放到后续阶段补齐 |
| B | 阶段 1 | Python bridge 辅助层 | 已完成 | `api/python/ge/ge/pass/_bridge.py` | 已提供 descriptor 导出、holder 创建、运行、销毁 |
| B | 阶段 1 | 用户 import 别名 | 已完成 | `api/python/ge/ge/pass/__init__.py` `api/python/ge/ge/passes/__init__.py` `api/python/ge/ge/__init__.py` | 内部用 `ge.pass`，用户侧用 `ge.passes` |
| B | 阶段 1 | 打包入口骨架 | 已完成 | `api/python/ge/setup.py` | 当前仍只有主包骨架，bridge artifact set 的正式装配待后续补齐 |
| B | 阶段 2 | Python 侧 UT | 已完成 | `tests/ge/ut/ge/graph/pyge_tests/python_pass_bootstrap_test.py` | 已迁移到 pyge pytest 目录，并按前端脚本约定覆盖 env-driven discovery 与 bridge smoke case |
| A | 阶段 2 | 独立 `libge_python_pass_bridge.so` 拆分 | 已完成（待提交） | `compiler/graph/fusion/pass/` `compiler/CMakeLists.txt` `tests/ge/ut/ge/CMakeLists.txt` | 已新增 bridge C ABI、loader、独立 so target，并通过 `FusionBasePass` gtest + pytest 本地验证；全量 `ge_compiler` target 仍受无关 runtime 编译问题阻塞 |

### 3.2 未完成

| 工作流 | 阶段 | 任务 | 当前状态 | 计划代码位置 | 备注 |
| --- | --- | --- | --- | --- | --- |
| A | 阶段 2 | `PatternFusionPass` Python adapter / bridge | 未开始 | `compiler/graph/fusion/pass/` | 复用 C++ `PatternFusionPass::Run()`，只覆盖 `Patterns()` / `MeetRequirements()` / `Replacement()` |
| A | 阶段 2 | `DecomposePass` Python bridge | 未开始 | `compiler/graph/fusion/pass/` | 当前只支持 `FusionBasePass` |
| A | 阶段 3 | 解释器生命周期、卸载顺序、长期 session 收敛 | 部分完成 | `compiler/graph/fusion/pass/` | 迁出独立 bridge `.so` 后仍需继续收敛 unload / `dlclose` / session 边界 |
| A | 阶段 3 | bridge artifact set fallback 装载与缓存 | 未开始 | `compiler/graph/fusion/pass/` `api/python/ge/ge/pass/runtime.py` | `libge_python_pass_bridge.so` 与 `_ge_pass_native.so` 需要成套选择与缓存；当前第一批只先把 `libge_python_pass_bridge.so` 独立出来 |
| B | 阶段 2 | `_ge_pass_native.so` 首批落地 | 未开始 | `api/python/ge/` `api/python/ge/ge/pass/` | 负责 `Graph` / `PassContext` / `MatchResult` 的 native-backed wrapper 与 helper |
| B | 阶段 2 | `PatternFusionPass` Python 接口补齐 | 未开始 | `api/python/ge/ge/pass/` | 用户基类保持纯 Python，不直接继承 native C++ pass 基类 |
| B | 阶段 2 | `DecomposePass` Python 接口补齐 | 未开始 | `api/python/ge/ge/pass/` | 基类已在，但未进入可执行态 |
| B | 阶段 2 | `base.py` 向 native-backed wrapper 收敛 | 未开始 | `api/python/ge/ge/pass/base.py` | `FusionBasePass` / `PatternFusionPass` / `DecomposePass` 保持纯 Python，`PassContext` / `MatchResult` 优先接 `_ge_pass_native` |
| B | 阶段 2 | `MatchResult` 正式绑定 | 未开始 | `api/python/ge/ge/pass/base.py` `api/python/ge/ge/graph/` | 当前 `MatchResult` 还是 placeholder，需要与 `_ge_pass_native` 对齐 |
| B | 阶段 3 | `Graph/Node/Tensor/TensorDesc/Shape` Python wrapper | 未开始 | `api/python/ge/ge/graph/` | 当前还没有给 Python pass 暴露正式图编辑接口 |
| B | 阶段 3 | `examples/fusion_pass` Python 对照 sample | 未开始 | `examples/fusion_pass/` | 当前只有 UT 里的临时 Python pass 文件 |
| A+B | 阶段 3 | 环境变量主路径与 `entry_points` 产品化入口 | 未开始 | `api/atc/` 或 CLI option 注册点 | 当前先收敛 `ASCEND_GE_PY_PASS_PATH`，后续再补 `entry_points` |
| A+B | 阶段 4 | 多版本 native 子 wheel与 fallback codegen | 未开始 | `api/python/ge/setup.py` 与后续打包脚本 | 需要同时覆盖 `libge_python_pass_bridge.so` 与 `_ge_pass_native.so` |
| A+B | 阶段 4 | ST 与安装态验证 | 未开始 | `tests/ge/st/` | 当前只完成 UT 和 Python unittest |
| A+B | 扩展阶段 | `REGISTER_CUSTOM_PASS` Python 化支持 | 未开始 | `compiler/`、`api/python/ge/ge/pass/` | 复用现有 `bootstrap / registry / _bridge / pybind bridge / session`，只新增 legacy custom 适配层 |

### 3.3 关键改动点的必要性

| 改动点 | 为什么需要 | 代码位置 |
| --- | --- | --- |
| `PythonPassDescriptor` | C++ 现有 `PassRegistry` 只认识静态 C++ pass；Python pass 必须先被正规化成一份可注册、可路由、可校验的 descriptor，才能复用现有 pass 执行框架 | `compiler/graph/fusion/pass/pass_registry.h` `compiler/graph/fusion/pass/pass_registry.cc` |
| 创建期 `TLS` | 当前 `CreateFusionPassFn` 还是无参函数指针，通用 Python creator 本身不知道“当前要创建哪个 Python pass”；TLS 用来在不改外部 ABI 的前提下，把最小路由信息临时透传给 creator。当前已收敛到 `descriptor_key/pass_name/kind` | `compiler/graph/fusion/pass/pass_registry.h` `compiler/graph/fusion/pass/pass_registry.cc` |
| `PassRegistry::CreatePass` 统一入口 | 如果仍然在 executor 里直接裸调 `create_fn()`，就没有地方注入 Python 创建上下文；统一入口是把新老 pass 创建行为收口到一个可扩展的内部 helper 里 | `compiler/graph/fusion/pass/pass_registry.cc` `compiler/graph/fusion/pass/fusion_pass_executor.cc` |
| 上层 pass 插件 loader | 如果直接把 Python 注册塞进 `CustomPassHelper::Load()`，会让 `graph_metadef/register` 反向依赖 `compiler + pybind + Python runtime`；上层统一 loader 保持“一个调用入口闭环”，同时不破坏现有分层 | `compiler/graph/fusion/pass/pass_plugin_loader.h` `compiler/graph/fusion/pass/pass_plugin_loader.cc` |
| `adapter` | `FusionPassExecutor` 只认 `FusionBasePass *`，不能直接执行 Python 对象；adapter 的职责是对外伪装成一个普通 C++ pass，对内把 `Run` 调用转发到 Python runtime | `compiler/graph/fusion/pass/python_fusion_base_pass_adapter.h` `compiler/graph/fusion/pass/python_fusion_base_pass_adapter.cc` |
| `holder` | 真正的 Python pass instance、GIL、异常、引用计数都不适合直接挂在 executor 持有的 `FusionBasePass` 对象上；holder 负责托管 Python runtime 资源，把 C++ pass 生命周期和 Python 实例生命周期隔开 | `compiler/graph/fusion/pass/python_fusion_base_pass_adapter.cc` `api/python/ge/ge/pass/_bridge.py` |
| runtime registry | 需要一个运行时中心统一管理 descriptor、callback、活跃 adapter 计数与卸载保护；holder/instance 生命周期已经从共享 registry 里剥离，收敛到“静态 `descriptor_key` + 动态 `instance_id`”模型，避免把共享实例语义固化成产品约束 | `compiler/graph/fusion/pass/python_fusion_base_pass_adapter.cc` |
| pybind bridge | C++ 侧需要真正跨到 Python：初始化解释器、拿 GIL、导入 Python 模块、把 descriptor 和 run 参数传过去、再把 Python 异常翻译回 GE `Status`；这层职责既不是 executor，也不该放到纯 Python 包里 | `compiler/graph/fusion/pass/python_fusion_base_pass_pybind_bridge.h` `compiler/graph/fusion/pass/python_fusion_base_pass_pybind_bridge.cc` |
| `bootstrap.py` | Python 发现机制必须统一，否则 C++ GE 入口、未来 Python ATC 入口、UT 和用户手工加载会分裂成多套协议；当前阶段应先收敛到环境变量主路径，后续再补 `entry_points` | `api/python/ge/ge/pass/bootstrap.py` |
| `registry.py` 装饰器注册 | 用户侧需要 Pythonic 的写法，不能要求每个 Python 用户手写 descriptor；装饰器把“类定义”自动转换成 bridge 可消费的 `PassDescriptor` | `api/python/ge/ge/pass/registry.py` |
| `_bridge.py` | C++ bridge 直接操控用户 pass 包细节会太重，也不利于后续 Python ATC 复用；`_bridge.py` 负责提供稳定的 Python 侧协议面：导 descriptor、建 holder、run、destroy | `api/python/ge/ge/pass/_bridge.py` |
| `ge.passes` 别名 | `pass` 是 Python 关键字，用户没法自然写 `from ge.pass import ...`；保留内部 `ge.pass` 给 bridge 用，再通过 `ge.passes` 暴露给用户，能兼顾实现和 Python 语法体验 | `api/python/ge/ge/pass/__init__.py` `api/python/ge/ge/passes/__init__.py` |
| UT 显式依赖 `es_ge_test` | 当前 `fusion_pass_executor_unittest.cc` 依赖 `es_ge_test_ops.h`，如果 UT 目标不显式依赖 ES 代码生成，就会出现“本地偶现缺头”的伪失败；把这条依赖写死后，UT 才能稳定复现和验收 | `tests/ge/ut/ge/CMakeLists.txt` |

### 3.4 视角：如果删掉这一层会出什么问题

#### 如果删掉 `PythonPassDescriptor`

- C++ 侧无法把 Python pass 正规化成统一的注册单元。
- `PassRegistry` 只能看到一个“通用 Python creator”，却不知道它对应哪个 pass、哪个 stage、哪个 kind。
- 后续做去重、日志、错误定位、按 stage 过滤时都没有稳定主键。

对应代码位置：

- `compiler/graph/fusion/pass/pass_registry.h`
- `compiler/graph/fusion/pass/pass_registry.cc`

#### 如果删掉创建期 `TLS`

- 当前 `CreateFusionPassFn` 还是无参函数指针，通用 creator 在被调用时拿不到“现在到底要创建哪个 Python pass”。
- 结果要么必须改对外 ABI，要么 creator 里只能写死一个 pass，无法支持多 Python pass 并存。
- 也就没法在不改外部接口的前提下，把 Python pass 动态挂进现有注册体系。

对应代码位置：

- `compiler/graph/fusion/pass/pass_registry.h`
- `compiler/graph/fusion/pass/pass_registry.cc`

#### 如果删掉 `PassRegistry::CreatePass` 统一入口

- executor 仍然会直接裸调 `create_fn()`，那就没有一个集中位置可以做 TLS 注入、后续也没法插入统计、审计、实例化策略扩展。
- Python pass 和 C++ pass 的创建路径会在 executor 里分叉，后续维护成本会越来越高。

对应代码位置：

- `compiler/graph/fusion/pass/pass_registry.cc`
- `compiler/graph/fusion/pass/fusion_pass_executor.cc`

#### 如果删掉 `adapter`

- `FusionPassExecutor` 只认 `FusionBasePass *`，不能直接持有和调用 Python 对象。
- 那就只能改 executor 的核心接口去理解 Python，这会把整个 pass 框架都拖进多语言分支逻辑里。
- adapter 的作用就是把“对 executor 来说还是一个普通 C++ pass”这件事保住。

对应代码位置：

- `compiler/graph/fusion/pass/python_fusion_base_pass_adapter.h`
- `compiler/graph/fusion/pass/python_fusion_base_pass_adapter.cc`

#### 如果删掉 `holder`

- Python pass instance、GIL、异常信息、引用计数就只能直接挂在 adapter 上。
- adapter 会同时承担“GE pass 对象”和“Python runtime 资源容器”两种职责，生命周期会强耦合。
- 一旦未来接 `dlclose`、解释器收敛、重复初始化，很容易在析构顺序上踩雷。

对应代码位置：

- `compiler/graph/fusion/pass/python_fusion_base_pass_adapter.cc`
- `api/python/ge/ge/pass/_bridge.py`

#### 如果删掉 runtime registry

- `create/run/destroy` 的 callback、holder 懒创建、引用计数、并发控制都只能散落在 adapter 里。
- 多个 adapter 实例之间就无法共享同一个 holder 生命周期，也没地方统一做 `Acquire/Release`。
- 后续想支持更多 pass kind 时，会把 adapter 代码膨胀成一坨不可维护的状态机。

对应代码位置：

- `compiler/graph/fusion/pass/python_fusion_base_pass_adapter.cc`

#### 如果删掉 pybind bridge

- C++ 就没有正式路径进入 Python：没法初始化解释器、拿 GIL、导入 Python 模块、翻译 Python 异常。
- 只能退化成纯 mock callback UT，证明不了真正的 Python 端到端执行链。
- 也就是说可以测到“C++ 插槽存在”，但测不到“Python pass 真能跑”。

对应代码位置：

- `compiler/graph/fusion/pass/python_fusion_base_pass_pybind_bridge.h`
- `compiler/graph/fusion/pass/python_fusion_base_pass_pybind_bridge.cc`

#### 如果删掉 `bootstrap.py`

- 多套发现逻辑如果不收敛，会分散到多个入口里。
- GE C++ 入口、未来 Python ATC 入口、单测入口可能各自实现一套加载顺序，最终行为不一致。
- 用户今天在 UT 里能加载，明天在产品入口里不一定还能加载。

对应代码位置：

- `api/python/ge/ge/pass/bootstrap.py`

#### 如果删掉 `registry.py` 装饰器注册

- 用户必须手工拼 descriptor，或用非 Pythonic 的显式注册语句。
- 这会直接拉高 Python pass 的编写门槛，也会让用户代码和 bridge 协议耦合得太死。
- 装饰器的意义是把“声明一个 pass 类”和“完成注册”收成同一件自然的 Python 事情。

对应代码位置：

- `api/python/ge/ge/pass/registry.py`

#### 如果删掉 `_bridge.py`

- C++ pybind bridge 就得直接操作用户 pass 包内部实现细节。
- 一旦 Python 侧注册表、holder 组织方式、返回格式有调整，C++ 就要跟着改，边界会非常脆。
- `_bridge.py` 的价值是给 C++ 提供一个稳定、很薄的协议面。

对应代码位置：

- `api/python/ge/ge/pass/_bridge.py`

#### 如果删掉 `ge.passes` 别名

- 用户只能面对内部模块名 `ge.pass`，但 `pass` 是 Python 关键字，用户体验很差，也容易踩语法边界。
- 内部桥接层仍然需要 `ge.pass` 这个稳定模块名，所以不能简单重命名整个内部实现。
- `ge.passes` 的必要性在于兼顾实现稳定性和用户侧 Pythonic 体验。

对应代码位置：

- `api/python/ge/ge/pass/__init__.py`
- `api/python/ge/ge/passes/__init__.py`

#### 如果删掉 UT 对 `es_ge_test` 的显式依赖

- `ut_fusion_pass_executor_utest` 在一些 build tree 下会找不到 `es_ge_test_ops.h`。
- 这种失败不是功能问题，而是构建依赖没收口，会让阶段验收结果变成偶现。
- 评审时这类问题最容易被误判成“新功能不稳定”，所以必须在 CMake 里把依赖写死。

对应代码位置：

- `tests/ge/ut/ge/CMakeLists.txt`

## 4. 当前实现的关键边界

- 当前已实现的 Python pass 执行范围仅限 `FusionBasePass`。
- 当前 pybind bridge 只把 `graph` 以轻量 dict 形式传给 Python，暂未暴露真实 Graph/Node/Tensor 对象。
- 当前 bridge 逻辑仍编在 `ge_compiler.so` 中，这只是 bring-up 形态；正式产品化边界应迁移到 bridge artifact set。
- 当前 `setup.py` 只提供最小包骨架，还没有 bridge artifact set 的正式装配、多 Python 版本子 wheel 和 fallback 编译流程。

## 5. 验收与当前结果

### 5.1 已完成验证

- Python 单测通过：
  - 命令：`PYTHONPATH=api/python/ge python3 -m pytest tests/ge/ut/ge/graph/pyge_tests/python_pass_bootstrap_test.py -vv -s`
  - 结果：env-driven discovery 与 bridge smoke 用例通过
- `FusionBasePass` 端到端 UT 通过：
  - 目标：`cmake-build-gcov-mypkg6/tests/ge/ut/ge/ut_fusion_pass_executor_utest`
  - 命令：`PYTHONPATH=api/python/ge ASAN_OPTIONS=detect_leaks=0 LSAN_OPTIONS=detect_leaks=0 ./cmake-build-gcov-mypkg6/tests/ge/ut/ge/ut_fusion_pass_executor_utest --gtest_filter=UtestFusionPassExecutor.PythonFusionBasePass_* --gtest_color=no`
  - 结果：新增 `4` 个用例全部通过

### 5.2 已验证通过的用例

- `PythonFusionBasePass_Run_CreateExecuteDestroy`
- `PythonFusionBasePass_Run_Failed`
- `PythonFusionBasePass_PybindBridge_RunSuccess`
- `PythonFusionBasePass_PybindBridge_RunFailedOnPythonException`

对应代码位置：

- `tests/ge/ut/ge/fusion/pass/fusion_pass_executor_unittest.cc`

## 6. 一个 Python FusionBasePass 的端到端流程

### 6.1 流程图

```mermaid
flowchart TD
    Z[GE 初始化入口<br/>LoadPassPlugins options] --> Z1[legacy CustomPassHelper::Load]
    Z --> Z2[Python RegisterPythonFusionBasePassesFromPlugin]
    A[用户 Python pass 文件<br/>@register_fusion_pass] --> B[Python registry.py<br/>生成 PassDescriptor]
    B --> C[bootstrap.py<br/>当前先按环境变量加载模块<br/>后续再补 entry_points]
    C --> D[_bridge.py<br/>load_and_get_pass_descriptors]
    Z2 --> E[C++ pybind bridge<br/>RegisterPythonFusionBasePassesFromPlugin]
    D --> E
    E --> F[C++ runtime registry<br/>RegisterPythonFusionBasePass]
    F --> G[PassRegistry<br/>RegisterPythonPass]
    G --> H[FusionPassExecutor::InitPassesIfNeed]
    H --> I[PassRegistry::CreatePass<br/>TLS 注入 create_context]
    I --> J[CreatePythonFusionBasePassAdapter]
    J --> K[PythonFusionBasePassRuntimeRegistry::Acquire]
    K --> L[pybind bridge CreateHolder]
    L --> M[_bridge.py create_pass_holder<br/>实例化 Python pass]
    M --> N[FusionPassExecutor::RunPasses]
    N --> O[PythonFusionBasePassAdapter::Run]
    O --> P[PythonFusionBasePassRuntimeRegistry::Run]
    P --> Q[pybind bridge Run]
    Q --> R[_bridge.py run_fusion_base_pass]
    R --> S[Python pass instance.run]
    S --> T[状态返回到 C++ executor]
    T --> U[executor 析构]
    U --> V[PythonFusionBasePassAdapter 析构]
    V --> W[PythonFusionBasePassRuntimeRegistry::Release]
    W --> X[pybind bridge DestroyHolder]
    X --> Y[_bridge.py destroy_pass_holder]
```

### 6.2 分段说明与代码位置

#### 注册阶段

- 用户在 Python 文件里写：
  - `@register_fusion_pass(...)`
  - `class XxxPass(FusionBasePass):`
- 产品入口当前通过统一 loader 收口，而不是直接在 `CustomPassHelper::Load()` 内部塞 Python 逻辑：
  - `compiler/graph/fusion/pass/pass_plugin_loader.h`
  - `compiler/graph/fusion/pass/pass_plugin_loader.cc`
- 注册装饰器把类转换成 `PassDescriptor`：
  - `api/python/ge/ge/pass/registry.py`
- 模块发现由 `bootstrap.py` 完成：
  - `api/python/ge/ge/pass/bootstrap.py`
- Python 侧向 C++ 导出 descriptor 列表：
  - `api/python/ge/ge/pass/_bridge.py`
- C++ pybind bridge 拉取 descriptor 并逐个注册：
  - `compiler/graph/fusion/pass/python_fusion_base_pass_pybind_bridge.cc`
- C++ 运行时 registry 保存 callback 与活跃 adapter 管理单元：
  - `compiler/graph/fusion/pass/python_fusion_base_pass_adapter.cc`
- `PassRegistry` 当前已保存 `pass_name -> create_context` 和 `descriptor_key -> descriptor`：
  - `compiler/graph/fusion/pass/pass_registry.cc`

#### 创建实例阶段

- `FusionPassExecutor` 在初始化 pass 时拿到 `FusionPassRegistrationData`：
  - `compiler/graph/fusion/pass/fusion_pass_executor.cc`
- `PassRegistry::CreatePass` 在调用通用 creator 前注入 TLS：
  - `compiler/graph/fusion/pass/pass_registry.cc`
- `CreatePythonFusionBasePassAdapter()` 从 TLS 解析当前 Python pass descriptor：
  - `compiler/graph/fusion/pass/python_fusion_base_pass_adapter.cc`
- `PythonFusionBasePassRuntimeRegistry::Acquire` 为当前 adapter 获取 descriptor 对应的 callback，并记录活跃 adapter：
  - `compiler/graph/fusion/pass/python_fusion_base_pass_adapter.cc`
- adapter 构造时调用 pybind bridge 创建独立 holder；当前已是 `create_pass_holder(instance_id, descriptor_key)`：
  - `compiler/graph/fusion/pass/python_fusion_base_pass_pybind_bridge.cc`
  - `api/python/ge/ge/pass/_bridge.py`

#### 运行阶段

- `FusionPassExecutor::RunPasses` 调 `pass->Run(graph, context)`：
  - `compiler/graph/fusion/pass/fusion_pass_executor.cc`
- `PythonFusionBasePassAdapter::Run` 直接用 adapter 自己持有的 holder 调运行 callback：
  - `compiler/graph/fusion/pass/python_fusion_base_pass_adapter.cc`
- pybind bridge 把 `GraphPtr` 和 `CustomPassContext` 转成 Python 参数并调用 `_bridge.run_fusion_base_pass(...)`：
  - `compiler/graph/fusion/pass/python_fusion_base_pass_pybind_bridge.cc`
- `_bridge.py` 当前已按 `instance_id` 查找该次执行的 Python instance，并调用 `instance.run(graph, context)`：
  - `api/python/ge/ge/pass/_bridge.py`

#### 销毁阶段

- `FusionPassExecutor` 析构时释放 C++ pass：
  - `compiler/graph/fusion/pass/fusion_pass_executor.cc`
- `PythonFusionBasePassAdapter` 析构时先销毁自己持有的 holder，再走 `Release`：
  - `compiler/graph/fusion/pass/python_fusion_base_pass_adapter.cc`
- pybind bridge 当前按执行期 `instance_id` 调 `_bridge.destroy_pass_holder(instance_id)`：
  - `compiler/graph/fusion/pass/python_fusion_base_pass_pybind_bridge.cc`
  - `api/python/ge/ge/pass/_bridge.py`

## 7. 下一阶段建议

- 第一优先级先把当前 embed bridge 从 `ge_compiler.so` 中拆出，落成独立 `libge_python_pass_bridge.so`。
- 这一步先以 `FusionBasePass` 回归为本地验证目标，验证 loader、`dlopen`、descriptor、holder、create/run/destroy 与 fallback 产物选择链路。
- B 并行补 `_ge_pass_native.so`，优先交付 `Graph` / `PassContext` / `MatchResult` 的 native-backed wrapper。
- B 完成后，再把 `base.py` 收敛到“纯 Python pass 基类 + native-backed wrapper 来源”的正式形态。
- `PatternFusionPass` 的正式端到端验收放在两边合流之后完成，确保继续复用 C++ `PatternFusionPass::Run()`，而不是把 C++ pass 基类直接暴露给 Python 继承。
- `DecomposePass`、`REGISTER_CUSTOM_PASS`、`entry_points` 与全量多版本发布链，在上述主链稳定后再推进。
