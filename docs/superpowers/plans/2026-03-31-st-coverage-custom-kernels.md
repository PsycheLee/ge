# ST Incremental Coverage (Custom Kernels) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Raise incremental ST line coverage to at least 95% for current branch changes.

**Architecture:** Focus on two low-coverage files first (`model_custom_kernels_helper.cc`, `custom_op_factory_impl.cc`), add minimal ST cases that hit uncovered branches, then run targeted ST in Docker and re-check incremental coverage report.

**Tech Stack:** C++, gtest, CMake, Docker, GE test harness.

---

### Task 1: Reconfirm uncovered incremental lines

**Files:**
- Read: `/Users/changan/Downloads/st_cov_graphengine/inc_cov/result/index.html`
- Read: `/Users/changan/code/ge/base/common/helper/model_custom_kernels_helper.cc`
- Read: `/Users/changan/code/ge/graph_metadef/graph/normal_graph/custom_op_factory_impl.cc`

- [ ] **Step 1: Parse current incremental coverage report**

Run: `python3 /tmp/parse_cov.py` (or equivalent script)  
Expected: exact totals and per-file uncovered line numbers.

- [ ] **Step 2: Map uncovered lines to executable branches**

Expected: branch list with corresponding test entry points.

### Task 2: Build and run focused ST in Docker

**Files:**
- Modify/Build context: `/Users/changan/code/ge/tests/ge/st/testcase/test_model_custom_kernels_helper.cc`
- Modify/Build context: `/Users/changan/code/ge/tests/ge/st/testcase/test_custom_kernels_partition.cc`

- [ ] **Step 1: Build `graph_engine_test` inside Docker**

Run: `docker run ... cmake --build build_st --target graph_engine_test -j8`  
Expected: build succeeds.

- [ ] **Step 2: Run focused tests for new scenarios**

Run: `docker run ... build_st/tests/ge/st/graph_engine_test --gtest_filter='*custom_kernels_partition*:*model_custom_kernels_helper*'`  
Expected: all targeted tests pass.

### Task 3: Fill remaining coverage gaps and verify 95%

**Files:**
- Potential modify: `/Users/changan/code/ge/tests/ge/st/testcase/test_model_custom_kernels_helper.cc`
- Potential modify: `/Users/changan/code/ge/tests/ge/st/testcase/test_custom_kernels_partition.cc`
- Output check: `/Users/changan/Downloads/st_cov_graphengine/inc_cov/result/index.html`

- [ ] **Step 1: Add minimal extra ST only for remaining uncovered lines**

Expected: each added case corresponds to specific uncovered branch.

- [ ] **Step 2: Re-run focused ST and regenerate incremental report**

Expected: updated incremental total.

- [ ] **Step 3: Confirm target**

Expected: incremental ST line coverage `>= 95%`.
