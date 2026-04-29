# GE Pass Python化 V1 Checklist

## 1. 使用说明

- `[x]` 已完成
- `[ ]` 未完成
- `[~]` 部分完成或受外部依赖阻塞
- A 负责 compiler / native bridge / loader / adapter / fallback / 现有 `ge.graph.Graph` 接入
- B 负责 `_ge_pass_native.so`、`base.py`、`PassContext` / `MatchResult`、Python sample 与 Python API 补齐
- 阶段 2 收口后，`PassContext` / `MatchResult` / `Pattern` / `PatternMatcherConfig` 的正式 Python 形态统一直接依赖 `_ge_pass_native.so`，不再为 bring-up 保留兼容 shim
- `PLAN.md` 只维护阶段目标、checklist 和完成状态
- 设计边界、接口约束、fallback 路线、A/B 协作原则统一维护在 `docs/ge_python/design/ge_python_pass_design.md`

## 2. V1 总目标

- [ ] 阶段 1：`FusionBasePass` 正式打通
- [x] 阶段 2：`PatternFusionPass` 打通
- [x] 阶段 3：`DecomposePass` 打通
- [ ] 阶段 4：fallback 与预制版本打通
- [ ] 阶段 5：sample 的 Python 等价实现
- [ ] 阶段 6：配套文档、验证与交付资料完成

## 3. 当前三件最高优先级

- [x] A 完成 `Graph` borrowed 语义与 `BuildPythonGraph()` 正式化
- [x] B 完成 `PassContext` 的稳定 Python 接口与 `_ge_pass_native.so` 首版接入
- [ ] A+B 用统一 sample 完成 `FusionBasePass` 阶段验收

## 4. 阶段 1：`FusionBasePass` 正式打通

### 4.1 阶段完成定义

- [x] Python `FusionBasePass` 的最小注册 / 创建 / 执行 / 销毁闭环已打通
- [x] 发现机制已先收敛到 `ASCEND_GE_PY_PASS_PATH`
- [x] 独立 `libge_python_pass_bridge.so` 已拆出并接入主链
- [x] Python pass 收到的 `graph` 为正式 `ge.graph.Graph`
- [x] Python pass 收到的 `context` 为正式 `PassContext`
- [ ] 测试内正式 sample 已统一到可复用路径
- [ ] 阶段验收文档、用例和清单全部收口

### 4.2 A 子目标

- [x] `PythonPassDescriptor`、`PassRegistry`、创建期 TLS、统一 `CreatePass` 入口
- [x] `PythonFusionBasePassAdapter` 和 runtime registry
- [x] 上层统一 pass 插件加载入口
- [x] 独立 `libge_python_pass_bridge.so`、bridge C ABI、loader `dlopen` 链路
- [x] `FusionBasePass` gtest / 定向端到端验证
- [x] `ut_fusion_pass_executor_utest` 工程依赖已收敛，`es_ge_test` 仅保留链接依赖，不再手工维护额外 include 路径
- [x] `Graph._create_from(handle, owns_handle, owner)` borrowed / non-owning 语义
- [x] `BuildPythonGraph()` 改为正式构造 `ge.graph.Graph`
- [x] 相关 gtest / pytest 已从 dict graph 切换到正式 `Graph` / `graph.name`
- [x] `FusionBasePass` 阶段的最终验收收口

### 4.3 B 子目标

- [x] `base.py` 中 `FusionBasePass` / `PatternFusionPass` / `DecomposePass` 纯 Python 合同类
- [x] `registry.py`、`bootstrap.py`、`_bridge.py`
- [x] Python discovery / bridge smoke pytest
- [x] `base.py` 中 `PassContext` 的正式稳定接口（native-only，无 shim）
- [x] `_ge_pass_native.so` 首版 `PassContext` 支撑能力
- [x] 与 A 侧对齐 `FusionBasePass` 阶段正式 sample


## 5. 阶段 2：`PatternFusionPass` 打通

### 5.1 已具备的前置

- [x] `PythonPassKind::kPatternFusion` 已存在
- [x] Python `PatternFusionPass` 合同类已存在
- [x] C++ `PatternFusionPass::Run()` 现成可复用
- [x] bridge descriptor 解析已能识别 `pattern_fusion`

### 5.2 A 子目标

- [x] 新增 `PythonPatternFusionPassAdapter`
- [x] 提取 `PythonPassHolder` 公共类，消除 FusionBase / PatternFusion adapter 的重复生命周期代码
- [x] 让 `kPatternFusion` 进入正式注册 / 创建 / 执行链路
- [x] 复用 C++ `PatternFusionPass::Run()`，只覆盖 `Patterns()` / `MeetRequirements()` / `Replacement()`
- [x] 补 pattern / match / replacement 的 C++ 回调适配（adapter 层 + callback 签名 + kind 分发）
- [x] Bridge C API / Loader / Pybind Bridge 扩展：移除 kFusionBase 过滤、GetCallbacks 按 kind 分发
- [x] 基础 gtest：CreateAndDestroy / MeetRequirements / InvalidCallbacks / ReusedAcrossAdapters
- [x] `PatternFusionPass` 端到端 gtest（依赖 native binding 就绪）

### 5.3 B 子目标

- [x] `_ge_pass_native.so` 添加 `Pattern` 的 Python binding（构造、CaptureTensor、GetCapturedTensors）
- [x] `_ge_pass_native.so` 添加 `MatchResult` 的 Python binding（GetMatchedNodes、GetCapturedTensor 等）
- [x] `_ge_pass_native.so` 添加 `PatternMatcherConfig` 的 Python binding
- [ ] `_ge_pass_native.so` 提供 `PatternBuilder` 流式 API（可选，提升易用性）
- [x] `base.py` 中 `MatchResult` 与 native binding 对接，收敛为正式接口（native-only，无 shim）
- [x] `api/python/ge/ge/passes/pattern.py` - Pattern 构建辅助函数与 native `Pattern` 直接导出
- [x] `api/python/ge/ge/passes/replacement.py` - Replacement 构建辅助函数
- [x] `_bridge.py` 实现 PatternFusionPass 桥接协议函数：`get_pass_patterns` / `call_meet_requirements` / `call_replacement`，确立 Pattern 所有权转移语义与 MatchResult 生命周期约定
- [x] `_ge_pass_native.so` 的单元测试（pytest）
- [x] `PatternFusionPass` Python 侧端到端测试
- [x] 提供完整的 `PatternFusionPass` 使用示例

### 5.4 阶段完成定义

- [x] Python `PatternFusionPass` 能被发现、注册、创建和执行
- [x] `patterns -> match -> replacement` 三段语义可测
- [x] 继续复用 C++ `PatternFusionPass::Run()`，不引入“Python 直接继承 C++ pass 基类”的新路线

## 6. 阶段 3：`DecomposePass` 打通

### 6.1 已具备的前置

- [x] `PythonPassKind::kDecompose` 已存在
- [x] Python `DecomposePass` 合同类已存在
- [x] C++ `DecomposePass` 基础能力已存在

### 6.2 A 子目标

- [x] 新增 `PythonDecomposePassAdapter`
- [x] 让 `kDecompose` 进入正式注册 / 创建 / 执行链路
- [x] 打通 `MeetRequirements()` / `Replacement()` 两段 native 回调
- [x] `DecomposePass` 端到端 gtest

### 6.3 B 子目标

- [x] `base.py` 中 `DecomposePass` 收敛到正式接口
- [x] 提供 `DecomposePass` 所需的 node / graph / replacement helper
- [x] `DecomposePass` Python 侧测试与 sample

### 6.4 阶段完成定义

- [x] Python `DecomposePass` 能被发现、注册、创建和执行
- [x] `meet_requirements -> replacement` 语义可测

## 7. 阶段 4：fallback 与预制版本打通

### 7.1 已具备的前置

- [x] 独立 `libge_python_pass_bridge.so`
- [x] bridge loader + C ABI v1
- [x] discovery 已先收敛到环境变量主路径
- [x] packaged default 路径已将 `libge_python_pass_bridge.so` 纳入 `ge-compiler/lib64` 安装/打包

### 7.2 A 子目标

- [x] runtime Python key 获取与日志：若进程内已有 `Py_*` 符号，以当前进程 Python `cpXY` 为准；否则按 `PATH` 中 `python3`、`python` 探测即将初始化的 Python
- [x] bridge 加载后一致性校验：`dlopen` 后再次读取进程内 Python tag，发现与选择目标不一致则跳过该 candidate
- [x] `libge_python_pass_bridge.so` / `_ge_pass_native.so` 的 artifact set 选择器：从安装态或当前 wheel 内 `ge` 包目录下的 `ge/passes/python_pass_artifacts` 推导，不新增用户环境变量
- [~] packaged default 作为预制候选参与匹配：`ge_py` wheel 已按当前构建 Python 生成单版本默认 artifact set，legacy default 收口待接入
- [x] manifest / ABI version / build key 校验：已校验 `python_tag` / `platform` / `bridge_abi` / `ge_build_key` / `artifacts`
- [ ] fallback 触发语义：预制 artifact set 未命中时现场 codegen；不设计跨进程持久缓存路径
- [x] 进程内重复加载语义：同一进程已加载 bridge 时复用现有 handle，不重新选择或编译
- [ ] loader / `dlclose` / session 生命周期收口

### 7.3 B 子目标

- [ ] `_ge_pass_native.so` 的多版本产物输出
- [ ] Python 侧 `_ge_pass_native` runtime helper / import 选择逻辑，确保 native module 来自 selector 选中的 artifact set
- [ ] `base.py` 与 Python helper 适配多版本 native 产物
- [~] 打包脚本对 `_ge_pass_native.so` 的装配：当前构建 Python 的默认 native 已随 `ge_py` wheel artifact set 装配，多版本产物待接入

### 7.4 A+B 联合子目标

- [x] bridge artifact set 的统一目录布局：`ge/passes/python_pass_artifacts/<python_tag>-<platform>/manifest.json`
- [x] artifact set manifest 统一字段：selector 已按 `python_tag`、`platform`、`bridge_abi`、`ge_build_key`、`artifacts` 解析，打包已生成同一套字段
- [ ] native 子 wheel / 主 wheel 装配
- [ ] 安装态 / 升级态 / 版本不命中 fallback 现场编译验证
- [ ] `entry_points` 的产品化接入

### 7.5 阶段完成定义

- [ ] 预制版本可直接命中加载
- [ ] 版本不命中时 fallback 可触发现场编译；不依赖持久缓存命中
- [ ] `libge_python_pass_bridge.so` 与 `_ge_pass_native.so` 作为同一 artifact set 成套生效

### 7.6 建议实施顺序

1. runtime Python key：先固化“一个进程只允许一个 Python minor”的判断、日志与失败边界。
2. artifact set manifest：定义目录布局与 manifest 校验，拒绝 Python ABI / bridge ABI / build key 不匹配的产物。
3. prebuilt selector：优先打通预制 artifact set 精确命中加载，packaged default 只作为匹配候选。
4. native import 同源化：确保 `ge.passes._ge_pass_native` 从 selector 选中的 artifact set 装载，避免 bridge/native 混用。
5. fallback codegen：预制未命中时使用当前 Python 现场编译临时 artifact set，并复用同一套 selector/load 逻辑。

### 7.7 PR 拆分边界

- 当前阶段性 PR 只交付 artifact set 协议、运行时 Python key 选择、manifest 校验、单版本默认 artifact set 打包和 loader 选择闭环。
- `cp39-cp312` 多版本预制矩阵与 native 子 wheel 属于构建/发布阶段能力，后续单独 PR 接入，不放入 fallback codegen PR。
- runtime fallback codegen 属于预制未命中时的临时现场编译能力，后续单独 PR 接入，不承担发布矩阵产出。

## 8. 阶段 5：sample 的 Python 等价实现

### 8.1 当前已完成

- [x] UT 内已有临时 `FusionBasePass` Python sample

### 8.2 A 子目标

- [ ] 为 sample 迁移补齐 bridge / adapter / compiler 侧必要钩子
- [ ] 提供测试内可复用 sample 的接线能力

### 8.3 B 子目标

- [ ] 盘点现有 C++ sample 对 Python API 的依赖缺口
- [ ] 为 sample 迁移补齐所需 Python API
- [ ] 提供 `examples/fusion_pass` 的 Python 对照版
- [ ] 为 sample 编写基础说明与使用方式

### 8.4 A+B 联合子目标

- [ ] 确定 sample 迁移优先级：`FusionBasePass` -> `PatternFusionPass` -> `DecomposePass`
- [ ] 提供测试内正式 sample 与 `examples/` 正式 sample 的对应关系

### 8.5 阶段完成定义

- [ ] 至少每类 pass 都有一个正式 Python sample
- [ ] `examples/fusion_pass` 中具备可维护的 Python 对照实现

## 9. 阶段 6：配套文档、验证与交付资料

### 9.1 已完成

- [x] 主设计文档已建立
- [x] 阶段 checklist 已建立
- [x] `FusionBasePass` 当前最小链路的 UT / pytest 基础验证已建立
- [x] 阶段 1A 的临时验收说明已回收，阶段进展统一收敛到 `PLAN.md`

### 9.2 仍需完成

- [ ] Python pass 开发指南
- [ ] A/B 联调接口说明与交付约定
- [ ] sample 使用说明与限制说明
- [ ] UT / ST / 安装态 / 升级态验证矩阵
- [ ] 已知限制、故障排查、版本兼容说明
- [ ] 阶段验收记录与最终交付清单

## 10. 当前不纳入本轮主目标的扩展项

- [ ] `REGISTER_CUSTOM_PASS` Python 化
- [ ] `graph_fusion.cc` 路径支持
- [ ] 非 `FusionPassExecutor` 主链的额外产品入口
