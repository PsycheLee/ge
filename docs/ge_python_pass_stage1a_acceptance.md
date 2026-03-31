# GE Python Pass 阶段 1A 验收说明

## 1. 交付范围

阶段 1A 仅覆盖新 pass 流程中的“Python pass 注册描述符 + 创建期 TLS 上下文注入 + 内部统一创建入口”，不包含：

- `pybind11` bridge `.so`
- Python runtime 初始化
- Python pass 实例生命周期管理
- legacy `graph_fusion` 兼容链路改造

本阶段对应的代码范围为：

- `compiler/graph/fusion/pass/pass_registry.h`
- `compiler/graph/fusion/pass/pass_registry.cc`
- `compiler/graph/fusion/pass/fusion_pass_executor.cc`
- `tests/ge/ut/ge/fusion/pass/reg_pass_unittest.cc`

## 2. 完成内容

- 在内部 `PassRegistry` 中新增 Python pass 描述符注册能力
- 在内部 `PassRegistry` 中新增 `CreatePass` 统一入口
- 为 Python pass 创建链路增加 TLS 创建上下文
- 使用 `PythonPassCreateScope` 负责创建期上下文的注入与恢复
- 新 pass 执行链路改为统一走 `PassRegistry::CreatePass`
- 新增阶段 1A 的 UT，用于验证：
  - TLS 上下文嵌套恢复
  - Python pass descriptor 注册
  - 通过统一创建入口触发 TLS 注入
  - 重复 `holder_key` 注册拦截

## 3. 自验证口径

### 3.1 UT 口径

已完成源码级自验证，覆盖：

- `compiler/graph/fusion/pass/pass_registry.cc`
- `compiler/graph/fusion/pass/fusion_pass_executor.cc`
- `tests/ge/ut/ge/fusion/pass/reg_pass_unittest.cc`

其中 `reg_pass_unittest.cc` 的新增用例重点验证：

- `PythonPassCreateScope_RestorePreviousContext`
- `PythonPassDescriptor_Reg_CreatePassWithTlsContext`
- `PythonPassDescriptor_Reg_DuplicateHolderKeyRejected`

### 3.2 ST 口径

已按 ST 对应编译参数对 `reg_pass_unittest.cc` 与 `tests/ge/st/testcase/test_main.cc` 完成源码级检查，用于确认阶段 1A 新增接口不会引入 ST 编译面异常。

## 4. 当前未完成项

以下内容不属于阶段 1A，本次不纳入验收：

- Python bridge 原生模块
- Python adapter 与三类 pass 真正回调
- `MatchResult` / `NodeOutput` 原生桥接
- `--py_pass_path` / `--py_pass_module` 参数接入
- wheel 选择、`prepare` 与 runtime fallback

## 5. 当前公共 blocker

整仓二进制级 UT/ST 尚未在当前仓跑通，原因是仓内存在与本次改动无关的公共编译 blocker，包括但不限于：

- `tests/depends/runtime/src/runtime_stub.cc` 中缺失 `FEATURE_TYPE_PERSISTENT_STREAM_UNLIMITED_DEPTH`
- `graph_metadef/register/op_tiling/op_tiling_py.cc` 中 `OpImplFunctionsV2` 缺失 `IsNullableOutput`
- `graph_metadef/graph/normal_graph/ge_tensor.cc` 中缺失 `DT_HIFLOAT4`

因此阶段 1A 当前采用“源码级 UT/ST 自检 + 新增测试用例覆盖”的方式完成自验证；待公共 blocker 消除后，再补整仓二进制级验收。
