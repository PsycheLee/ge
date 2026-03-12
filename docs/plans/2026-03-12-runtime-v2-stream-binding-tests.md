# Runtime V2 Stream Binding Tests Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Add focused UT/ST coverage for the branch's new execute-stream propagation logic and the hybrid runtime v2 fallback path.

**Architecture:** Extend existing runtime stubs and nearby test fixtures instead of adding production-only hooks. Keep coverage centered on externally observable behavior: scheduler success on legacy fixtures, worker bind/unbind call sequencing, and hybrid executor success through the new aclnn fallback path.

**Tech Stack:** C++, GTest/GMock, existing fast_v2 scheduler tests, hybrid executor tests, runtime stub infrastructure

---

### Task 1: Protect Legacy Scheduler Fixtures

**Files:**
- Modify: `tests/ge/ut/ge/runtime/fast_v2/core/multi_thread_executor/schedule/task_scheduler_unittest.cc`
- Modify: `tests/ge/ut/ge/runtime/fast_v2/core/multi_thread_executor/schedule/fake_execution_data.h`
- Test: `tests/ge/ut/ge/runtime/fast_v2/core/multi_thread_executor/schedule/task_scheduler_unittest.cc`

**Step 1: Write the failing test**

Add a UT that builds `FakeExecutionData` without execute args and asserts `Prepare()` plus `Schedule()` both succeed.

```cpp
TEST_F(TaskSchedulerUnitTest, should_schedule_without_execute_args) {
  TaskSchedulerConfig cfg;
  cfg.producer_cfg.type = TaskProducerType::SINGLE;
  cfg.AddWorkers(1, ExecTaskType::NORMAL, TaskThreadMode::LOW_LOAD, 1);

  FakeExecutionData execution_data(2);
  execution_data.Chain({3, 7, 6}).StartNodes({3});

  auto scheduler = TaskSchedulerFactory::GetInstance().Create(cfg);
  ASSERT_NE(scheduler, nullptr);
  ASSERT_EQ(ge::GRAPH_SUCCESS, scheduler->Prepare(TaskScheduler::ScheduleData{execution_data.Data()}));
  ASSERT_EQ(kStatusSuccess, scheduler->Schedule());
  delete scheduler;
}
```

**Step 2: Run test to verify it fails**

Run: `ctest -R ut_fast_runtime2_test --output-on-failure`

Expected: failure in `TaskScheduler::GetExecuteMainStream()` or the new legacy-fixture test before the fixture initialization fix.

**Step 3: Write minimal implementation**

Ensure `FakeExecutionData` zero-initializes `ExecutionData` so legacy fixtures without execute args expose `input_num == 0` and `input_values == nullptr`.

```cpp
ExecutionData executionData{};
```

**Step 4: Run test to verify it passes**

Run: `ctest -R ut_fast_runtime2_test --output-on-failure`

Expected: the legacy scheduler test passes and no null-dereference occurs in `GetExecuteMainStream()`.

**Step 5: Commit**

```bash
git add tests/ge/ut/ge/runtime/fast_v2/core/multi_thread_executor/schedule/fake_execution_data.h \
        tests/ge/ut/ge/runtime/fast_v2/core/multi_thread_executor/schedule/task_scheduler_unittest.cc
git commit -m "test: cover scheduler legacy execute arg fixture"
```

### Task 2: Cover Worker Stream Bind/Unbind Behavior

**Files:**
- Modify: `tests/depends/runtime/src/runtime_stub.h`
- Modify: `tests/depends/runtime/src/runtime_stub.cc`
- Modify: `tests/framework/ge_runtime_stub/include/stub/runtime_stub_impl.h`
- Modify: `tests/framework/ge_runtime_stub/src/runtime_stub_impl.cc`
- Modify: `tests/ge/ut/ge/runtime/fast_v2/core/multi_thread_executor/schedule/task_scheduler_unittest.cc`
- Test: `tests/ge/ut/ge/runtime/fast_v2/core/multi_thread_executor/schedule/task_scheduler_unittest.cc`

**Step 1: Write the failing test**

Add a scheduler UT that provides execute args with a concrete stream, schedules work, then asserts the runtime stub recorded bind/unbind calls for that stream. Add a second case that switches streams across scheduling phases if the fixture can reuse the worker threads, otherwise assert bind on execute and unbind on worker exit.

```cpp
TEST_F(TaskSchedulerUnitTest, should_bind_and_unbind_execute_stream_for_worker_threads) {
  // Build scheduler + execute args containing one rtStream_t.
  // Run schedule.
  // Assert runtime stub recorded rtsUseStreamResInCurrentThread(stream)
  // and rtsNotUseStreamResInCurrentThread(stream).
}
```

**Step 2: Run test to verify it fails**

Run: `ctest -R ut_fast_runtime2_test --output-on-failure`

Expected: failure because the current runtime stub does not yet expose enough recording for the new assertions, or because the expected bind/unbind sequence is not asserted yet.

**Step 3: Write minimal implementation**

Extend the runtime stub implementation with minimal recording APIs for:

- streams passed to `rtsUseStreamResInCurrentThread`
- streams passed to `rtsNotUseStreamResInCurrentThread`

Use those records in the new scheduler UT without changing production code.

**Step 4: Run test to verify it passes**

Run: `ctest -R ut_fast_runtime2_test --output-on-failure`

Expected: new scheduler stream-binding tests pass together with existing fast_v2 tests.

**Step 5: Commit**

```bash
git add tests/depends/runtime/src/runtime_stub.h \
        tests/depends/runtime/src/runtime_stub.cc \
        tests/framework/ge_runtime_stub/include/stub/runtime_stub_impl.h \
        tests/framework/ge_runtime_stub/src/runtime_stub_impl.cc \
        tests/ge/ut/ge/runtime/fast_v2/core/multi_thread_executor/schedule/task_scheduler_unittest.cc
git commit -m "test: cover worker execute stream bind sequence"
```

### Task 3: Cover Hybrid RT V2 Fallback Path

**Files:**
- Modify: `tests/ge/ut/ge/hybrid/executor/hybrid_model_rt2_executor_unittest.cc`
- Modify: `tests/ge/st/hybrid_model_exec/test_hybrid_model_async_exec.cc` (only if the existing UT fixture cannot observe the new path)
- Test: `tests/ge/ut/ge/hybrid/executor/hybrid_model_rt2_executor_unittest.cc`
- Test: `tests/ge/st/hybrid_model_exec/test_hybrid_model_async_exec.cc` (optional fallback)

**Step 1: Write the failing test**

Add a focused case near existing `HybridModelRtV2Executor` tests that enables the aclnn fallback global core-control path and asserts execution succeeds while the runtime stub shows the execute stream was propagated into the scheduler/worker path.

```cpp
TEST(HybridModelRt2ExecutorUT, should_propagate_execute_stream_in_aclnn_fallback_path) {
  // Build hybrid model fixture for the fallback path.
  // Execute with rt v2 executor.
  // Assert SUCCESS and relevant runtime stub stream bind observations.
}
```

**Step 2: Run test to verify it fails**

Run: `ctest -R "ut_libge_.*|hybrid_model_async_exec_test|ut_fast_runtime2_test" --output-on-failure`

Expected: failure because the new path is not yet observed by the test or the runtime stub assertions are missing.

**Step 3: Write minimal implementation**

Reuse the existing hybrid executor fixture helpers and only add the inputs/options/stubs needed to enter the new fallback branch. Prefer UT coverage first; use the ST file only if the UT fixture cannot observe the scheduler-side propagation.

**Step 4: Run test to verify it passes**

Run: `ctest -R "ut_libge_.*|hybrid_model_async_exec_test|ut_fast_runtime2_test" --output-on-failure`

Expected: new hybrid executor coverage passes and no existing related case regresses.

**Step 5: Commit**

```bash
git add tests/ge/ut/ge/hybrid/executor/hybrid_model_rt2_executor_unittest.cc \
        tests/ge/st/hybrid_model_exec/test_hybrid_model_async_exec.cc
git commit -m "test: cover hybrid rt v2 fallback stream propagation"
```
