# Custom Op SO Persistence Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Enable PortableOp custom-op shared libraries to be saved into `SO_BINS` as `kCustomOp` and restored+`dlopen`ed before `CUSTOM_KERNELS` deserialization.

**Architecture:** Extend `GeRootModel` to detect and record used PortableOp `.so` files (dladdr first, env-path fallback), then extend `ModelHelper` save/load so `kCustomOp` participates in `SO_BINS` write and load lifecycle. Introduce a dedicated `CustomOpSoLoader` helper to restore binary blobs to disk and manage `dlopen`/cleanup.

**Tech Stack:** C++17, GE model save/load pipeline, OpSoStore, gtest, Docker-based GE UT/ST.

---

### Task 1: Add RED tests for custom-op so persistence behavior

**Files:**
- Modify: `tests/ge/ut/ge/graph/load/model_helper_unittest.cc`

- [ ] **Step 1: Write failing tests for new behavior**
Add UTs that assert:
1. `CheckAndSetNeedSoInOM` sets `kCustomOp` bit when graph uses registered `PortableOp`.
2. `SaveSoStoreModelPartitionInfo` saves `kCustomOp` entries into `SO_BINS`.
3. `LoadOpSoBin` returns failure when `kCustomOp` extraction/load fails (strict load policy).

- [ ] **Step 2: Run focused UT and verify RED**
Run (Docker): `ctest -R ut_libge_distinct_load_utest --output-on-failure` (or direct binary with gtest filter for new tests).
Expected: new tests fail for missing `kCustomOp` pipeline.

- [ ] **Step 3: Commit red tests**
`git add tests/ge/ut/ge/graph/load/model_helper_unittest.cc`
`git commit -m "test: add failing ut for custom op so persistence"`

### Task 2: Implement GeRootModel custom-op so discovery (GREEN)

**Files:**
- Modify: `inc/graph_metadef/graph/op_so_bin.h`
- Modify: `base/common/model/ge_root_model.h`
- Modify: `base/common/model/ge_root_model.cc`

- [ ] **Step 1: Add minimal production changes**
Implement:
1. `SoBinType::kCustomOp`.
2. `GeRootModel::CheckAndSetCustomOpSo`.
3. `GeRootModel::FindCustomOpSoFromEnvPath`.
4. `GeRootModel::GetCustomOpSoSet`.
5. Call `CheckAndSetCustomOpSo` from `CheckAndSetNeedSoInOM`.

- [ ] **Step 2: Run focused UT and verify still failing only on load/save integration gaps**
Run (Docker): same focused UT command with new test filter.
Expected: tests covering detection bit and set behavior turn green; integration tests may still fail.

- [ ] **Step 3: Commit**
`git add inc/graph_metadef/graph/op_so_bin.h base/common/model/ge_root_model.h base/common/model/ge_root_model.cc`
`git commit -m "feat: detect portable custom op so and mark kCustomOp"`

### Task 3: Implement ModelHelper save/load integration with CustomOpSoLoader

**Files:**
- Add: `base/common/helper/custom_op_so_loader.h`
- Add: `base/common/helper/custom_op_so_loader.cc`
- Modify: `inc/framework/common/helper/model_helper.h`
- Modify: `base/common/helper/model_helper.cc`
- Modify: `base/CMakeLists.txt`

- [ ] **Step 1: Add loader utility**
Implement `CustomOpSoLoader`:
1. Restore directory selection (`GE_CUSTOM_OP_CACHE_DIR` then `/tmp/ge_custom_ops/...`).
2. Extract `kCustomOp` bins to files.
3. `dlopen` restored files (`RTLD_NOW | RTLD_GLOBAL`).
4. Handle cleanup for temporary files/handles.

- [ ] **Step 2: Integrate save path**
Add `ModelHelper::SaveCustomOpSoBin` and invoke it from `SaveSoStoreModelPartitionInfo`.

- [ ] **Step 3: Integrate load path**
Add `ModelHelper::LoadCustomOpSoBins` and route `LoadOpSoBin` to strict-fail on custom-op so restore/load error.

- [ ] **Step 4: Run focused UT and verify GREEN**
Run (Docker): new-test filter + related existing `model_helper_unittest` cases.
Expected: all target UTs pass.

- [ ] **Step 5: Commit**
`git add base/common/helper/custom_op_so_loader.h base/common/helper/custom_op_so_loader.cc inc/framework/common/helper/model_helper.h base/common/helper/model_helper.cc base/CMakeLists.txt`
`git commit -m "feat: persist and restore custom op so from SO_BINS"`

### Task 4: Regression and compatibility verification in Docker

**Files:**
- Modify (if needed): `tests/ge/ut/ge/graph/load/model_helper_unittest.cc`
- Modify (if needed): `tests/ge/st/testcase/test_model_custom_kernels_helper.cc`

- [ ] **Step 1: Run focused GE UT in Docker**
Run only relevant target and gtest filter for `model_helper_unittest` custom-op coverage.

- [ ] **Step 2: Run focused GE ST in Docker**
Run closest available custom-kernels/custom-op ST target.

- [ ] **Step 3: Fix regressions with TDD loop**
If failures occur: add/adjust failing test first, then minimal code, then rerun.

- [ ] **Step 4: Final verify command set**
Record exact Docker commands and pass/fail evidence for:
1. build step
2. UT step
3. ST step

- [ ] **Step 5: Commit final test updates (if any)**
`git add tests/ge/ut/... tests/ge/st/...`
`git commit -m "test: cover custom op so persistence and load regressions"`
