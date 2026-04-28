# Task completion checklist

After implementing code changes:
1. Build the impacted targets (prefer incremental target build in `build_ut`).
2. Run focused UTs for changed modules first.
3. If needed, run broader UT/ST via `tests/run_test.sh`.
4. Verify no regressions in task-distribution paths and stubs when runtime interfaces change.
5. Summarize pass/fail and blockers (e.g., env/link/runtime issues) clearly.
