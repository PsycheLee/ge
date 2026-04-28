# DumpDebugJSONPrint Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在不改上层接口的前提下，补齐 `ModelManager::DumpDebugJSONPrint`，实现“dump到文件并回读字符串”的完整闭环，并补充 UT 覆盖成功与读文件失败分支。

**Architecture:** 保持既有调用链 `Session -> InnerSession -> GraphManager -> Executor -> ModelExecutor -> ModelManager` 不变，仅在 `ModelManager` 落地运行时 dump 与文件回读。错误码对齐现有风格：model 不存在返回 `ACL_ERROR_GE_EXEC_MODEL_ID_INVALID`，ACL dump失败/文件回读失败返回 `FAILED`，空指针返回 `PARAM_INVALID`。

**Tech Stack:** C++17, GE runtime (ModelManager/DavinciModel), ACL RTS `aclmdlRIDebugJsonPrint`, gtest/gmock, GE UT target `ut_libge_distinct_load_utest`

---

## File Structure

- **Modify:** `runtime/v1/graph/load/model_manager/model_manager.cc`
  - 责任：新增 `ModelManager::DumpDebugJSONPrint` 实现；生成 dump 路径、调用 `aclmdlRIDebugJsonPrint`、读取 JSON 文件内容回填 `json_result`。
- **Modify:** `tests/depends/ascendcl/src/ascendcl_stub.cc`
  - 责任：增强 `AclRuntimeStub::aclmdlRIDebugJsonPrint` 测试行为，在默认成功路径下向 `filePath` 写入最小 JSON，支持 UT 验证回读成功。
- **Modify:** `tests/ge/ut/ge/graph/load/model_manager_unittest.cc`
  - 责任：保留现有3个用例并新增2个用例：成功回读、文件读失败。
- **Reference (no code change):** `docs/superpowers/specs/2026-03-27-dump-debug-json-print-design.md`
  - 责任：实现与测试对照依据。

---

### Task 1: 先写失败测试（TDD）

**Files:**
- Modify: `tests/ge/ut/ge/graph/load/model_manager_unittest.cc:2292-2317`（现有 DumpDebugJSONPrint 测试段后新增）
- Test: `tests/ge/ut/ge/graph/load/model_manager_unittest.cc`

- [ ] **Step 1: 写“成功回读”失败用例骨架（先不改实现）**

```cpp
TEST_F(UtestModelManagerModelManager, DumpDebugJSONPrint_success_read_json) {
  ModelManager mm;
  const uint32_t model_id = 2U;
  auto davinci_model = MakeShared<DavinciModel>(0, nullptr);
  ASSERT_NE(davinci_model, nullptr);
  davinci_model->SetId(model_id);
  davinci_model->rt_model_handle_ = reinterpret_cast<rtModel_t>(0x2);
  mm.InsertModel(model_id, davinci_model);

  std::string json_result;
  EXPECT_EQ(mm.DumpDebugJSONPrint(model_id, 11U, 0U, &json_result), SUCCESS);
  EXPECT_FALSE(json_result.empty());

  EXPECT_EQ(mm.Unload(model_id), SUCCESS);
}
```

- [ ] **Step 2: 写“读文件失败”失败用例骨架（先不改实现）**

```cpp
TEST_F(UtestModelManagerModelManager, DumpDebugJSONPrint_read_file_failed) {
  ModelManager mm;
  const uint32_t model_id = 3U;
  auto davinci_model = MakeShared<DavinciModel>(0, nullptr);
  ASSERT_NE(davinci_model, nullptr);
  davinci_model->SetId(model_id);
  davinci_model->rt_model_handle_ = reinterpret_cast<rtModel_t>(0x3);
  mm.InsertModel(model_id, davinci_model);

  // 读文件失败场景：把 DUMP_GRAPH_PATH 指到无效目录（路径不存在）
  setenv("DUMP_GRAPH_PATH", "/path/not_exist_for_dump_debug_json_print", 1);
  std::string json_result;
  EXPECT_EQ(mm.DumpDebugJSONPrint(model_id, 12U, 0U, &json_result), FAILED);
  unsetenv("DUMP_GRAPH_PATH");

  EXPECT_EQ(mm.Unload(model_id), SUCCESS);
}
```

- [ ] **Step 3: 运行单测，确认新用例失败**

Run:
```bash
bash build.sh --build_type=Debug --ge_executor && ctest --test-dir build_ut/tests/ge/ut/ge -R ut_libge_distinct_load_utest --output-on-failure
```

Expected:
- 新增 `DumpDebugJSONPrint_success_read_json` 失败（函数未实现或未回填 `json_result`）
- 新增 `DumpDebugJSONPrint_read_file_failed` 失败或行为不符合预期

- [ ] **Step 4: 提交（仅测试骨架）**

```bash
git add tests/ge/ut/ge/graph/load/model_manager_unittest.cc
git commit -m "test: add failing cases for DumpDebugJSONPrint readback behavior"
```

---

### Task 2: 实现 ModelManager::DumpDebugJSONPrint 最小可行版本

**Files:**
- Modify: `runtime/v1/graph/load/model_manager/model_manager.cc`（建议加在 `GetCurrentShape`/`GetNodeAttr` 附近同类查询接口区域）
- Test: `tests/ge/ut/ge/graph/load/model_manager_unittest.cc`

- [ ] **Step 1: 在 `model_manager.cc` 新增必要 include（文件/流/时间）**

```cpp
#include <fstream>
#include <sstream>
#include <ctime>
```

- [ ] **Step 2: 添加函数定义并先实现参数/模型/句柄校验**

```cpp
Status ModelManager::DumpDebugJSONPrint(uint32_t model_id, uint32_t graph_id, uint32_t flags, std::string *json_result) {
  GE_CHK_BOOL_RET_STATUS(json_result != nullptr, PARAM_INVALID,
                         "[Check][Param] json_result is nullptr, model_id:%u, graph_id:%u.", model_id, graph_id);

  const auto &davinci_model = GetModel(model_id);
  GE_CHK_BOOL_RET_STATUS(davinci_model != nullptr, ACL_ERROR_GE_EXEC_MODEL_ID_INVALID,
                         "[Get][Model] Failed, Invalid Model ID %u!", model_id);

  const auto rt_model = davinci_model->GetRtModelHandle();
  GE_CHK_BOOL_RET_STATUS(rt_model != nullptr, FAILED,
                         "[Get][RtModel] Failed, model_id:%u, graph_id:%u.", model_id, graph_id);
```

- [ ] **Step 3: 加入 dump 路径生成与 RTS 调用**

```cpp
  const char_t *dump_graph_path = std::getenv("DUMP_GRAPH_PATH");
  const std::string output_dir = ((dump_graph_path != nullptr) && (dump_graph_path[0] != '\0'))
                                 ? dump_graph_path : ".";

  const auto ts = static_cast<uint64_t>(time(nullptr));
  const std::string json_path = output_dir + "/ge_graph_" + std::to_string(graph_id) +
                                "_model_" + std::to_string(model_id) +
                                "_DebugJsonPrint_" + std::to_string(ts) + ".json";

  const auto acl_ret = aclmdlRIDebugJsonPrint(rt_model, json_path.c_str(), flags);
  GE_CHK_BOOL_RET_STATUS(acl_ret == ACL_SUCCESS, FAILED,
                         "[Call][aclmdlRIDebugJsonPrint] failed, acl_ret:%d, model_id:%u, graph_id:%u, path:%s",
                         acl_ret, model_id, graph_id, json_path.c_str());
```

- [ ] **Step 4: 加入文件读取与返回**

```cpp
  std::ifstream ifs(json_path);
  GE_CHK_BOOL_RET_STATUS(ifs.is_open(), FAILED,
                         "[Open][File] failed, path:%s, model_id:%u, graph_id:%u.",
                         json_path.c_str(), model_id, graph_id);

  std::stringstream ss;
  ss << ifs.rdbuf();
  *json_result = ss.str();

  GE_CHK_BOOL_RET_STATUS(!json_result->empty(), FAILED,
                         "[Read][File] empty content, path:%s, model_id:%u, graph_id:%u.",
                         json_path.c_str(), model_id, graph_id);
  return SUCCESS;
}
```

- [ ] **Step 5: 运行目标UT，确认至少错误码路径对齐**

Run:
```bash
bash build.sh --build_type=Debug --ge_executor && ctest --test-dir build_ut/tests/ge/ut/ge -R ut_libge_distinct_load_utest --output-on-failure
```

Expected:
- `DumpDebugJSONPrint_param_invalid` PASS
- `DumpDebugJSONPrint_invalid_model_id` PASS（必须返回 `ACL_ERROR_GE_EXEC_MODEL_ID_INVALID`）
- `DumpDebugJSONPrint_acl_failed` PASS
- `DumpDebugJSONPrint_success_read_json` 可能仍失败（stub 还未写文件）

- [ ] **Step 6: 提交（实现初版）**

```bash
git add runtime/v1/graph/load/model_manager/model_manager.cc
git commit -m "feat: implement ModelManager::DumpDebugJSONPrint core flow"
```

---

### Task 3: 让 stub 在成功路径生成最小JSON文件

**Files:**
- Modify: `tests/depends/ascendcl/src/ascendcl_stub.cc:983-988`（`AclRuntimeStub::aclmdlRIDebugJsonPrint`）
- Test: `tests/ge/ut/ge/graph/load/model_manager_unittest.cc`

- [ ] **Step 1: 在 stub 增加写文件逻辑（保持失败mock行为不变）**

```cpp
aclError AclRuntimeStub::aclmdlRIDebugJsonPrint(rtModel_t model, const char *filePath, uint32_t flag) {
  if (__FUNCTION__ == g_acl_stub_mock) {
    return ACL_ERROR_RT_INTERNAL_ERROR;
  }
  if (filePath != nullptr) {
    std::ofstream ofs(filePath);
    if (ofs.is_open()) {
      ofs << "{\"debug\":\"ok\",\"flag\":" << flag << "}";
      ofs.close();
    }
  }
  return ACL_SUCCESS;
}
```

- [ ] **Step 2: 增加必要 include**

```cpp
#include <fstream>
```

- [ ] **Step 3: 运行相关UT验证成功回读分支**

Run:
```bash
bash build.sh --build_type=Debug --ge_executor && ctest --test-dir build_ut/tests/ge/ut/ge -R ut_libge_distinct_load_utest --output-on-failure
```

Expected:
- `DumpDebugJSONPrint_success_read_json` PASS（`json_result` 非空）
- `DumpDebugJSONPrint_acl_failed` 仍 PASS（失败mock仍生效）

- [ ] **Step 4: 提交（stub增强）**

```bash
git add tests/depends/ascendcl/src/ascendcl_stub.cc
git commit -m "test: make aclmdlRIDebugJsonPrint stub emit json file on success"
```

---

### Task 4: 完成“读文件失败”分支稳定验证并收敛测试

**Files:**
- Modify: `tests/ge/ut/ge/graph/load/model_manager_unittest.cc`
- Test: `tests/ge/ut/ge/graph/load/model_manager_unittest.cc`

- [ ] **Step 1: 固化读文件失败用例，确保环境恢复**

```cpp
TEST_F(UtestModelManagerModelManager, DumpDebugJSONPrint_read_file_failed) {
  ModelManager mm;
  const uint32_t model_id = 3U;
  auto davinci_model = MakeShared<DavinciModel>(0, nullptr);
  ASSERT_NE(davinci_model, nullptr);
  davinci_model->SetId(model_id);
  davinci_model->rt_model_handle_ = reinterpret_cast<rtModel_t>(0x3);
  mm.InsertModel(model_id, davinci_model);

  setenv("DUMP_GRAPH_PATH", "/path/not_exist_for_dump_debug_json_print", 1);
  std::string json_result;
  EXPECT_EQ(mm.DumpDebugJSONPrint(model_id, 12U, 0U, &json_result), FAILED);
  unsetenv("DUMP_GRAPH_PATH");

  EXPECT_EQ(mm.Unload(model_id), SUCCESS);
}
```

- [ ] **Step 2: 运行 UT，确认全部 DumpDebugJSONPrint 用例通过**

Run:
```bash
bash build.sh --build_type=Debug --ge_executor && ctest --test-dir build_ut/tests/ge/ut/ge -R ut_libge_distinct_load_utest --output-on-failure
```

Expected:
- `DumpDebugJSONPrint_param_invalid` PASS
- `DumpDebugJSONPrint_invalid_model_id` PASS
- `DumpDebugJSONPrint_acl_failed` PASS
- `DumpDebugJSONPrint_success_read_json` PASS
- `DumpDebugJSONPrint_read_file_failed` PASS

- [ ] **Step 3: 运行调用链回归子集（inner_session / graph_manager）**

Run:
```bash
bash build.sh --build_type=Debug --ge_executor && ctest --test-dir build_ut/tests/ge/ut/ge -R "ut_libge_distinct_load_utest" --output-on-failure
```

Expected:
- 不出现 `inner_session_unittest`、`graph_manager_unittest` 中 DumpDebugJSONPrint 相关回归。

- [ ] **Step 4: 提交（测试收敛）**

```bash
git add tests/ge/ut/ge/graph/load/model_manager_unittest.cc
git commit -m "test: cover DumpDebugJSONPrint success and file-read-fail branches"
```

---

### Task 5: 最终一致性检查与交付

**Files:**
- Modify: `runtime/v1/graph/load/model_manager/model_manager.cc`
- Modify: `tests/depends/ascendcl/src/ascendcl_stub.cc`
- Modify: `tests/ge/ut/ge/graph/load/model_manager_unittest.cc`

- [ ] **Step 1: 代码一致性检查（签名、错误码、日志）**

核对点：
- `ModelManager::DumpDebugJSONPrint` 签名与 `model_manager.h:328` 完全一致；
- model 未找到返回 `ACL_ERROR_GE_EXEC_MODEL_ID_INVALID`；
- 其他失败路径返回 `FAILED` / `PARAM_INVALID` 与计划一致；
- 不修改上层调用链签名与逻辑。

- [ ] **Step 2: 运行完整目标UT一次**

Run:
```bash
bash build.sh --build_type=Debug --ge_executor && ctest --test-dir build_ut/tests/ge/ut/ge -R ut_libge_distinct_load_utest --output-on-failure
```

Expected:
- 目标测试通过，无新增回归。

- [ ] **Step 3: 最终提交（整体验收）**

```bash
git add runtime/v1/graph/load/model_manager/model_manager.cc tests/depends/ascendcl/src/ascendcl_stub.cc tests/ge/ut/ge/graph/load/model_manager_unittest.cc
git commit -m "feat: complete DumpDebugJSONPrint with json readback and UT coverage"
```

---

## Spec Coverage Self-Review

- [x] `ModelManager::DumpDebugJSONPrint` 实现：Task 2 覆盖。
- [x] `json_result` 成功回填：Task 2 + Task 3 + Task 4 覆盖。
- [x] model 不存在返回 `ACL_ERROR_GE_EXEC_MODEL_ID_INVALID`：Task 2/5 明确校验。
- [x] ACL失败返回 `FAILED`：Task 2 与现有UT/Task4覆盖。
- [x] 文件读失败返回 `FAILED`：Task 1/4 覆盖。
- [x] 调用链不改：Task 5 显式检查。

Placeholder scan:
- 未使用 TBD/TODO/“类似TaskX”占位表达。
- 每个代码步骤均给出具体代码片段；每个验证步骤给出明确命令与期望。

Type consistency:
- 函数签名、参数名、错误码名称与现有代码一致。
