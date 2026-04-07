# Cross-Compile Custom Op SO Matching And Demo Adaptation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 修复交叉编译场景下 `CheckAndSetCustomOpSo` 可能误收集编译机架构 so 的问题，并将 `examples/custom_op/portable_add_custom` 改造成可稳定演示“host 注册库 + target 打包库”双产物流程。

**Architecture:** 业务代码侧在 `GeRootModel` 中引入“目标环境 vs 当前环境”判定，交叉编译时强制走 `FindCustomOpSoFromEnvPath`，并新增 so 架构校验与歧义命中保护；同构场景保持 `dladdr` 快路径。demo 侧新增 `custom_opp` 打包布局，显式区分 host 与 target 产物，并通过 `--host_env_os/--host_env_cpu` 驱动目标目录扫描。

**Tech Stack:** C++17, GE `GeRootModel`/`ModelHelper` save pipeline, PluginManager path resolution, gtest, Bash, CMake.

---

### Task 1: Add RED tests for cross-compile custom-op so selection

**Files:**
- Modify: `tests/ge/ut/ge/graph/load/model_helper_unittest.cc`

- [ ] **Step 1: Add failing test for cross mode forcing env-path resolution**

Add a UT that sets target env to non-current cpu (for example `linux/aarch64`), constructs a root graph containing one registered `PortableOp`, prepares a fake custom opp directory with target path file, and asserts selected so path is from env path instead of `dladdr` path.

```cpp
TEST_F(UtestModelHelper, CheckAndSetNeedSoInOMCrossCompileShouldUseEnvPath) {
  std::map<std::string, std::string> env_options;
  env_options[OPTION_HOST_ENV_OS] = "linux";
  env_options[OPTION_HOST_ENV_CPU] = "aarch64";
  GetThreadLocalContext().SetGlobalOption(env_options);

  // 准备: <custom_opp>/op_proto/lib/linux/aarch64/libPortableAddCustomOp_target.so
  // 并保证文件可读。

  RegisterCustomOpCreatorForModelHelperUt("PortableAddCustomOp", []() -> std::unique_ptr<BaseCustomOp> {
    return std::make_unique<ModelHelperPortableOpForUt>();
  });

  const auto ge_root_model = CreateGeRootModelForModelHelperUt("PortableAddCustomOp", "PortableAddCustomOp");
  ASSERT_NE(ge_root_model, nullptr);
  EXPECT_EQ(ge_root_model->CheckAndSetNeedSoInOM(), SUCCESS);

  const auto &custom_sos = ge_root_model->GetCustomOpSoSet();
  ASSERT_EQ(custom_sos.size(), 1U);
  EXPECT_NE(custom_sos.begin()->find("/op_proto/lib/linux/aarch64/"), std::string::npos);
}
```

- [ ] **Step 2: Add failing test for ambiguous op_type match**

Add a UT that creates two files containing same op type substring under same target directory and expects `FindCustomOpSoFromEnvPath` to fail with ambiguity.

```cpp
TEST_F(UtestModelHelper, FindCustomOpSoFromEnvPathMultiMatchShouldFail) {
  GeRootModel ge_root_model;
  std::string so_path;
  // 目录中放置:
  // libPortableAddCustomOp_v1.so
  // libPortableAddCustomOp_v2.so
  EXPECT_NE(ge_root_model.FindCustomOpSoFromEnvPath("PortableAddCustomOp", so_path), SUCCESS);
}
```

- [ ] **Step 3: Add failing test for target arch mismatch**

Add a UT that provides a readable file with ELF header machine type intentionally mismatched with `host_env_cpu`, and expects `CheckAndSetNeedSoInOM` to fail.

```cpp
TEST_F(UtestModelHelper, CheckAndSetNeedSoInOMTargetArchMismatchShouldFail) {
  // target cpu = aarch64, 文件头 e_machine = EM_X86_64
  // 期待在 so 校验阶段失败。
  EXPECT_NE(ge_root_model->CheckAndSetNeedSoInOM(), SUCCESS);
}
```

- [ ] **Step 4: Run focused UT to verify RED**

Run:

```bash
ctest -R ut_libge_distinct_load_utest --output-on-failure
```

Expected: 新增 3 个用例至少有 2 个失败（交叉模式选择/歧义匹配/架构校验尚未实现）。

- [ ] **Step 5: Commit RED tests**

```bash
git add tests/ge/ut/ge/graph/load/model_helper_unittest.cc
git commit -m "test: add red cases for cross-compile custom op so selection"
```

### Task 2: Implement business fix in GeRootModel for cross-compile selection

**Files:**
- Modify: `base/common/model/ge_root_model.h`
- Modify: `base/common/model/ge_root_model.cc`

- [ ] **Step 1: Add helper APIs for env detection and path resolution**

Declare private helpers:

```cpp
Status GetTargetHostEnv(std::string &host_env_os, std::string &host_env_cpu) const;
bool IsCrossCompileTarget(const std::string &target_os, const std::string &target_cpu) const;
Status ResolvePortableOpSoPath(const std::string &op_type, PortableOp *portable_op, std::string &so_path);
Status CheckSoArchMatchesTarget(const std::string &so_path, const std::string &target_cpu) const;
```

- [ ] **Step 2: Force env-path branch in cross mode**

Implement `ResolvePortableOpSoPath` with explicit strategy:

```cpp
Status GeRootModel::ResolvePortableOpSoPath(const std::string &op_type,
                                            PortableOp *portable_op,
                                            std::string &so_path) {
  std::string target_os;
  std::string target_cpu;
  GE_ASSERT_SUCCESS(GetTargetHostEnv(target_os, target_cpu));

  const bool is_cross = IsCrossCompileTarget(target_os, target_cpu);
  if (!is_cross) {
    Dl_info dl_info;
    auto **vtable = reinterpret_cast<void ***>(portable_op);
    if ((vtable != nullptr) && (*vtable != nullptr) && ((*vtable)[0] != nullptr) &&
        (dladdr((*vtable)[0], &dl_info) != 0) && (dl_info.dli_fname != nullptr)) {
      so_path = dl_info.dli_fname;
    }
  }
  if (so_path.empty()) {
    GE_ASSERT_SUCCESS(FindCustomOpSoFromEnvPath(op_type, so_path));
  }
  GE_ASSERT_SUCCESS(CheckSoArchMatchesTarget(so_path, target_cpu));
  return SUCCESS;
}
```

- [ ] **Step 3: Harden `FindCustomOpSoFromEnvPath` to detect ambiguity**

Replace first-hit behavior with deterministic unique-match behavior:

```cpp
std::vector<std::string> matched_files;
for (const auto &file : so_files) {
  const auto base_pos = file.find_last_of('/');
  const std::string base = (base_pos == std::string::npos) ? file : file.substr(base_pos + 1U);
  if (base.find(op_type) != std::string::npos) {
    matched_files.emplace_back(file);
  }
}
if (matched_files.size() == 1U) {
  so_path = matched_files[0U];
  return SUCCESS;
}
if (matched_files.size() > 1U) {
  GELOGE(FAILED, "[CustomOp] Multiple so match op[%s] in vendor path[%s]", op_type.c_str(), vendor_path.c_str());
  return FAILED;
}
```

- [ ] **Step 4: Add ELF e_machine check for target cpu**

Implement minimal ELF header read and cpu mapping:

```cpp
// cpu -> expected e_machine
// x86_64 -> EM_X86_64
// aarch64 / arm64 -> EM_AARCH64

Status GeRootModel::CheckSoArchMatchesTarget(const std::string &so_path,
                                             const std::string &target_cpu) const {
  // 读取 ELF64 header, 比较 e_machine。
  // 未识别 cpu 时返回 SUCCESS 并打印告警（不阻断存量平台）。
}
```

- [ ] **Step 5: Wire the helper into `CheckAndSetCustomOpSo`**

Replace direct `dladdr`/fallback block with a single call:

```cpp
GE_ASSERT_SUCCESS(ResolvePortableOpSoPath(op_type, portable_op, so_path),
                  "Resolve custom op so path failed for op[%s]", op_type.c_str());
```

- [ ] **Step 6: Run focused UT to verify GREEN for Task 1 tests**

Run:

```bash
ctest -R ut_libge_distinct_load_utest --output-on-failure
```

Expected: Task 1 新增用例通过。

- [ ] **Step 7: Commit business fix**

```bash
git add base/common/model/ge_root_model.h base/common/model/ge_root_model.cc
git commit -m "feat: enforce target-env custom op so selection in cross compile"
```

### Task 3: Add business-level regression tests for same-arch compatibility

**Files:**
- Modify: `tests/ge/ut/ge/graph/load/model_helper_unittest.cc`

- [ ] **Step 1: Add passing test for same-arch preserving dladdr fast path**

Add test where `host_env_os/cpu` equals current env and assert behavior remains successful without requiring env directory.

```cpp
TEST_F(UtestModelHelper, CheckAndSetNeedSoInOMSameArchShouldKeepExistingBehavior) {
  // host_env 与当前环境一致；不准备 op_proto/lib 目录。
  // 预期仍可成功（走 dladdr 快路径）。
  EXPECT_EQ(ge_root_model->CheckAndSetNeedSoInOM(), SUCCESS);
}
```

- [ ] **Step 2: Run targeted tests**

Run:

```bash
ctest -R ut_libge_distinct_load_utest --output-on-failure
```

Expected: 新增 same-arch 回归用例通过。

- [ ] **Step 3: Commit regression test update**

```bash
git add tests/ge/ut/ge/graph/load/model_helper_unittest.cc
git commit -m "test: cover same-arch compatibility for custom op so selection"
```

### Task 4: Adapt portable_add_custom demo to dual-artifact layout

**Files:**
- Modify: `examples/custom_op/portable_add_custom/src/custom_op.cpp`
- Modify: `examples/custom_op/portable_add_custom/ir/demo.cc`
- Modify: `examples/custom_op/portable_add_custom/CMakeLists.txt`
- Modify: `examples/custom_op/portable_add_custom/run.sh`
- Modify: `examples/custom_op/portable_add_custom/build_atc.sh`
- Modify: `examples/custom_op/portable_add_custom/README.md`
- Add: `examples/custom_op/portable_add_custom/scripts/package_custom_opp.sh`

- [ ] **Step 1: Rename demo custom op type to a unique identifier**

Change class and registration to avoid generic `Add` collisions:

```cpp
class PortableAddCustomOp : public PortableOp { ... };
REG_AUTO_MAPPING_OP(PortableAddCustomOp);
```

- [ ] **Step 2: Update AIR graph builder to use custom op type explicitly**

Switch from built-in `op::Add` to generic `Operator(name, type)` form:

```cpp
Operator custom_add("custom_add", "PortableAddCustomOp");
custom_add.SetInput("x1", data);
custom_add.SetInput("x2", data);
custom_add.UpdateOutputDesc("y", desc_data);
```

- [ ] **Step 3: Add packaging script for `custom_opp` layout**

Create `scripts/package_custom_opp.sh` to produce:

```text
output/custom_opp/
├── libcust_opapi.so
└── op_proto/lib/<host_env_os>/<host_env_cpu>/libPortableAddCustomOp_target.so
```

Script contract:

```bash
bash scripts/package_custom_opp.sh \
  --host-lib output/libcust_opapi.so \
  --target-lib "${PORTABLE_ADD_TARGET_SO:-output/libcust_opapi.so}" \
  --target-os "${PORTABLE_ADD_HOST_ENV_OS:-linux}" \
  --target-cpu "${PORTABLE_ADD_HOST_ENV_CPU:-x86_64}" \
  --op-type PortableAddCustomOp \
  --out output/custom_opp
```

- [ ] **Step 4: Wire `run.sh` to call packaging script after custom-op build**

Add step in `--compile-custom-op` flow:

```bash
HOST_ENV_OS="${PORTABLE_ADD_HOST_ENV_OS:-linux}"
HOST_ENV_CPU="${PORTABLE_ADD_HOST_ENV_CPU:-x86_64}"
TARGET_SO="${PORTABLE_ADD_TARGET_SO:-${OUTPUT_DIR}/libcust_opapi.so}"

bash "${PROJECT_DIR}/scripts/package_custom_opp.sh" \
  --host-lib "${OUTPUT_DIR}/libcust_opapi.so" \
  --target-lib "${TARGET_SO}" \
  --target-os "${HOST_ENV_OS}" \
  --target-cpu "${HOST_ENV_CPU}" \
  --op-type "PortableAddCustomOp" \
  --out "${OUTPUT_DIR}/custom_opp"
```

- [ ] **Step 5: Update `build_atc.sh` to use packaged directory and explicit target host env**

```bash
export ASCEND_CUSTOM_OPP_PATH="${OUTPUT_DIR}/custom_opp"
HOST_ENV_OS="${PORTABLE_ADD_HOST_ENV_OS:-linux}"
HOST_ENV_CPU="${PORTABLE_ADD_HOST_ENV_CPU:-x86_64}"

"${ATC_BIN}" \
  --model="${AIR_PATH}" \
  --framework=1 \
  --output="${OM_PATH%.*}" \
  --soc_version=Ascend910B1 \
  --host_env_os="${HOST_ENV_OS}" \
  --host_env_cpu="${HOST_ENV_CPU}" \
  --log=debug
```

- [ ] **Step 6: Update README with two usage profiles**

Add clear docs for:
1. same-arch quick run (no `PORTABLE_ADD_TARGET_SO` needed)
2. cross compile run (`PORTABLE_ADD_TARGET_SO` points to target-arch library)

- [ ] **Step 7: Run demo smoke tests**

Run same-arch:

```bash
bash examples/custom_op/portable_add_custom/run.sh --compile-custom-op --gen-air --convert-om
```

Run cross-profile (requires prebuilt target so):

```bash
PORTABLE_ADD_HOST_ENV_OS=linux \
PORTABLE_ADD_HOST_ENV_CPU=aarch64 \
PORTABLE_ADD_TARGET_SO=/abs/path/to/aarch64/libcust_opapi.so \
bash examples/custom_op/portable_add_custom/run.sh --compile-custom-op --gen-air --convert-om
```

Expected:
- `output/custom_opp/op_proto/lib/<os>/<cpu>/` exists.
- ATC logs contain configured `host_env_os/host_env_cpu`.

- [ ] **Step 8: Commit demo adaptation**

```bash
git add \
  examples/custom_op/portable_add_custom/src/custom_op.cpp \
  examples/custom_op/portable_add_custom/ir/demo.cc \
  examples/custom_op/portable_add_custom/CMakeLists.txt \
  examples/custom_op/portable_add_custom/run.sh \
  examples/custom_op/portable_add_custom/build_atc.sh \
  examples/custom_op/portable_add_custom/README.md \
  examples/custom_op/portable_add_custom/scripts/package_custom_opp.sh

git commit -m "feat: adapt portable_add_custom for cross-target custom opp packaging"
```

### Task 5: End-to-end verification and guardrail checks

**Files:**
- Modify (if needed): `tests/ge/ut/ge/graph/load/model_helper_unittest.cc`
- Modify (if needed): `examples/custom_op/portable_add_custom/README.md`

- [ ] **Step 1: Run full focused UT suite for model load/save**

```bash
ctest -R ut_libge_distinct_load_utest --output-on-failure
```

Expected: all related custom-op so and custom-kernel tests pass.

- [ ] **Step 2: Verify no regression in existing custom-op so load path**

Run existing targeted tests that load from `SO_BINS` (same binary, gtest filter for `CustomOp`/`SO_BINS`).

```bash
<ut_binary> --gtest_filter='*CustomOp*:*SO_BINS*'
```

Expected: pass.

- [ ] **Step 3: Capture evidence in logs and README troubleshooting section**

Document these checks:
1. how to confirm packed so path from logs
2. how to diagnose arch mismatch (`readelf -h`, `file`)
3. how to resolve multi-match file name ambiguity

- [ ] **Step 4: Commit final verification/doc updates**

```bash
git add tests/ge/ut/ge/graph/load/model_helper_unittest.cc examples/custom_op/portable_add_custom/README.md
git commit -m "docs: add troubleshooting for cross-compile custom op so packaging"
```

---

## Self-Review Checklist (Completed)

- Spec coverage: 已覆盖业务代码修复与 demo 改造两条主线，并补充回归、验证与文档更新。
- Placeholder scan: 无 `TODO/TBD/implement later` 占位语句。
- Type consistency: 统一使用 `PortableAddCustomOp` 作为示例 op type，脚本和匹配规则一致。

## Implementation Notes

- 本方案假设目标环境是“单架构 OM”策略；不引入 per-so 架构标签字段。
- 若后续需要多架构共包，请另起 V2 方案（新增 so metadata + runtime selector）。
