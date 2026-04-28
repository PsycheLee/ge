# DumpDebugJSONPrint 设计说明（2026-03-27）

## 1. 背景与目标

`ModelManager::DumpDebugJSONPrint(uint32_t model_id, uint32_t graph_id, uint32_t flags, std::string *json_result)` 在头文件已声明但未实现：
- 声明位置：`runtime/v1/graph/load/model_manager/model_manager.h:328`

当前在线调用链已经具备：
`Session -> InnerSession -> UserGraphsManager -> GraphManager -> Executor -> ModelExecutor -> ModelManager`

本设计目标：
1. 补齐 `ModelManager::DumpDebugJSONPrint` 实现；
2. 成功路径返回 JSON 字符串（写入 `json_result`）；
3. 与现有错误码风格保持一致，尤其是 model 未找到场景；
4. 最小改动，不扩散到上层接口与调用逻辑。

---

## 2. 范围

### 2.1 In-Scope
- 在 `runtime/v1/graph/load/model_manager/model_manager.cc` 实现 `ModelManager::DumpDebugJSONPrint`。
- 完成流程：参数校验 -> 获取模型与 rtModel -> 调用 `aclmdlRIDebugJsonPrint` -> 读取文件 -> 回填 `json_result`。
- 补充/更新对应 UT（`model_manager_unittest`）。

### 2.2 Out-of-Scope
- 不改 `Session/InnerSession/GraphManager/Executor` 接口签名与行为。
- 不做 `GE_DUMP_DEBUG_JSON` 宏路径重构。
- 不新增公开错误码定义。

---

## 3. 现状与调用链

现有关键路径：
- `api/session/client/ge_api.cc:743` `Session::DumpDebugJSONPrint`
- `api/session/session/inner_session.cc:874` `InnerSession::DumpDebugJSONPrint`
- `compiler/graph/manager/graph_manager.cc:3831` `GraphManager::DumpDebugJSONPrint`
- `runtime/v1/graph/execute/model_executor.cc:339` `ModelExecutor::DumpDebugJSONPrint`
- 终点（待实现）：`runtime/v1/graph/load/model_manager/model_manager.h:328`

`GraphManager` 已完成图状态校验（compiled/load）和 `model_id` 获取后透传，`ModelManager` 只需完成 runtime dump 与字符串回填即可。

---

## 4. 方案选型

采用方案A（确认方案）：
- `ModelManager` 完整闭环实现（生成文件 + 读回字符串）。

不采用方案B（仅触发 RTS 不返回字符串）的原因：
- 与接口形态（`std::string *json_result`）和目标能力不匹配。

不采用方案C（抽公共 helper 做大范围复用）的原因：
- 当前任务是补实现，优先最小改动与稳定交付。

---

## 5. 详细设计

### 5.1 函数职责

`ModelManager::DumpDebugJSONPrint` 唯一负责：
1. 入参合法性检查；
2. `model_id` 对应 `DavinciModel` 查询；
3. `rtModel_t` 获取；
4. dump 文件路径生成；
5. 调 `aclmdlRIDebugJsonPrint`；
6. 读取 JSON 文件并回填 `json_result`。

### 5.2 关键流程

1) 参数校验
- 若 `json_result == nullptr`，返回 `PARAM_INVALID`。

2) 获取模型对象
- `auto davinci_model = GetModel(model_id);`
- 若为空，返回 `ACL_ERROR_GE_EXEC_MODEL_ID_INVALID`。
- 该行为与已有 `GetModel` 使用风格保持一致（如 `model_manager.cc:1281/1302/1349/1367` 一类分支）。

3) 获取 rtModel 句柄
- `auto rt_model = davinci_model->GetRtModelHandle();`
- 为空返回 `FAILED`。

4) 生成路径
- 输出目录优先 `DUMP_GRAPH_PATH` 环境变量，空则使用当前目录 `.`。
- 文件名包含 `graph_id + model_id + timestamp`，保证并发调用下低冲突概率。

5) 调用 RTS
- `aclmdlRIDebugJsonPrint(rt_model, path, flags)`
- 若失败，返回 `FAILED`（与现有 UT 期望一致）。

6) 回读文件
- 打开并读取 dump 文件内容。
- 成功则 `*json_result = file_content` 并返回 `SUCCESS`；
- 打开/读取失败返回 `FAILED`。

### 5.3 错误码矩阵

| 场景 | 返回码 |
|---|---|
| `json_result == nullptr` | `PARAM_INVALID` |
| `GetModel(model_id)` 为空 | `ACL_ERROR_GE_EXEC_MODEL_ID_INVALID` |
| `rtModel_t` 为空 | `FAILED` |
| `aclmdlRIDebugJsonPrint` 失败 | `FAILED` |
| 文件打开/读取失败 | `FAILED` |
| 成功 | `SUCCESS` |

---

## 6. 并发与可靠性

- 不引入全局可变共享状态；
- 通过文件名包含时间戳等信息降低并发覆盖概率；
- 不改变上层锁与线程模型；
- 错误统一向上透传，保持现有日志与错误处理路径。

---

## 7. 测试设计

### 7.1 保留现有用例
- `DumpDebugJSONPrint_param_invalid`
- `DumpDebugJSONPrint_invalid_model_id`
- `DumpDebugJSONPrint_acl_failed`

位置：`tests/ge/ut/ge/graph/load/model_manager_unittest.cc:2292`

### 7.2 新增用例
1. `DumpDebugJSONPrint_success`
- 目标：RTS成功且可读文件时返回 `SUCCESS`，`json_result` 非空。

2. `DumpDebugJSONPrint_read_file_failed`
- 目标：RTS成功但读文件失败时返回 `FAILED`。

### 7.3 验收标准
- `model_manager_unittest` 中 `DumpDebugJSONPrint` 相关用例全部通过；
- 调用链相关既有 UT 不回归（`graph_manager_unittest`、`inner_session_unittest` 相关用例通过）；
- model 不存在场景严格返回 `ACL_ERROR_GE_EXEC_MODEL_ID_INVALID`。

---

## 8. 实施清单（实现阶段）

1. 在 `model_manager.cc` 添加 `ModelManager::DumpDebugJSONPrint` 定义；
2. 按上述流程实现参数检查、RTS调用、文件读回；
3. 新增/更新 `model_manager_unittest` 用例；
4. 运行对应 UT 验证；
5. 如 UT 反馈错误码偏差，优先修正为本设计定义。