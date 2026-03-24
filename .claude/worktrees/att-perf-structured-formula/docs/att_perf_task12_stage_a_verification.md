# Task 12 Stage A naming/structure verification

- Status: DONE_WITH_CONCERNS
- Repo: `/home/zhangshengjie/code/GE3/ge`

## Scan scope

- Real regenerated ST outputs under `/home/zhangshengjie/code/GE3/ge/build/tests/autofuse/st/att` only:
  - `/home/zhangshengjie/code/GE3/ge/build/tests/autofuse/st/att/add_layer_norm_autofuse_tiling_func_asc_graph0_schedule_result0_g0_3.cpp`
  - `/home/zhangshengjie/code/GE3/ge/build/tests/autofuse/st/att/add_layer_norm_autofuse_tiling_func_asc_graph0_schedule_result0_g1_3.cpp`
  - `/home/zhangshengjie/code/GE3/ge/build/tests/autofuse/st/att/add_layer_norm_autofuse_tiling_func_asc_graph0_schedule_result1_g0_3.cpp`
- Baseline contract reference remains Task 0 artifacts:
  - `/home/zhangshengjie/code/GE3/ge/.claude/worktrees/att-perf-structured-formula/docs/att_perf_task0_ternary_baseline_summary.json`
  - `/home/zhangshengjie/code/GE3/ge/.claude/worktrees/att-perf-structured-formula/docs/att_perf_task0_ternary_baseline.csv`
- Evidence boundary:
  - This verification is intentionally scoped to real regenerated ST outputs under `build/tests/autofuse/st/att`.
  - Baseline denominator `40` is retained as Task 0 contract.
  - No false one-to-one closure is claimed without a reconciler.

## Commands / methods

- Compile validation from `/home/zhangshengjie/code/GE3/ge/build/compile_commands.json` for:
  - `/home/zhangshengjie/code/GE3/ge/compiler/graph/optimize/autofuse/att/util/ternary_op.cpp`
  - `/home/zhangshengjie/code/GE3/ge/compiler/graph/optimize/autofuse/att/generator/solver_pass_gen/axes_reorder_solver/axes_reorder_solver_gen.cpp`
- Rebuild:
  - `cmake --build /home/zhangshengjie/code/GE3/ge/build/tests/autofuse --target att -j2`
- Regeneration trigger / validation run:
  - `/home/zhangshengjie/code/GE3/ge/build/tests/autofuse/st/att/att_st --gtest_filter='TestGenAddLayerNormalModelInfo.test_autofuse_v2_axes_reorder'`
- Output scan checks over the 3 regenerated target files:
  - forbidden placeholder families: `*_condN`, `*_caseN`, `*_branchN`
  - flat ternary rendering: `double x = TernaryOp(...)`
  - positive naming evidence: `bool is_*`, semantic locals such as `*_perf`, `dim_product`, `block_count`, `throughput`
  - structure evidence: explicit block-based rendering with local declarations / nested `if`
- trivial alias block flatten evidence: single-line initialization for former `semantic_perf -> result` alias blocks after regenerated ST run

## Regenerated target file conclusion

- Rendering path switched successfully.
- The regenerated target files are no longer old flat `double x = TernaryOp(...)` output.
- The regenerated target files now use structured blocks with explicit locals and nested `if` flow where needed.
- Trivial alias blocks of the form `double result; { double semantic_perf = ...; result = semantic_perf; }` are now flattened into single-line initialization where applicable.
- Stage A major regression is resolved for these regenerated target files.

## Forbidden placeholder scan

- Result: PASS
- Scope: only the 3 regenerated ST target files above.
- Observed counts:
  - `*_condN`: `0`
  - `*_caseN`: `0`
  - `*_branchN`: `0`
  - `_perf_perf`: `0`
  - flat `double x = TernaryOp(...)`: `0`
- Conclusion:
  - Old placeholder family no longer appears in the regenerated target files.
  - Old flat ternary rendering path is no longer active for these regenerated targets.

## Block structure coverage

- Result: PASS_WITH_TARGETED_FLATTEN
- Representative evidence from regenerated targets:
  - `/home/zhangshengjie/code/GE3/ge/build/tests/autofuse/st/att/add_layer_norm_autofuse_tiling_func_asc_graph0_schedule_result0_g0_3.cpp:60-63`
  - `/home/zhangshengjie/code/GE3/ge/build/tests/autofuse/st/att/add_layer_norm_autofuse_tiling_func_asc_graph0_schedule_result0_g1_3.cpp:60-69`
  - `/home/zhangshengjie/code/GE3/ge/build/tests/autofuse/st/att/add_layer_norm_autofuse_tiling_func_asc_graph0_schedule_result1_g0_3.cpp:60-63`
- Conclusion:
  - The rendering form has switched from flat ternary assignment to structured-path rendering in regenerated ST outputs.
  - Block rendering still exists where needed.
  - A subset of simple branch outer blocks is now flattened into readable branch-local initializers instead of outer `{}` blocks.

## Positive naming constraints

- Result: PASS
- Evidence:
  - `bool is_*` names are present throughout regenerated targets, including unique readable names such as `is_small_load_for_betaLocal_Load_load_node`, `is_small_load_for_biasLocal_Load_load_node`, `is_small_mte2_head`, `is_aligned_32b`, `is_lt_512b`, `is_lt_32b`.
  - Semantic locals such as `small_load_perf_for_betaLocal_Load_load_node`, `normal_load_perf_for_betaLocal_Load_load_node`, `small_load_perf_for_biasLocal_Load_load_node`, `normal_load_perf_for_biasLocal_Load_load_node`, `aligned_perf`, `dim_product`, `block_count`, `throughput`, `head_cost`, `penalty`, `store_a_slope` are present.
- Note:
  - Readable branch-local perf names are now uniquified by result variable suffix when multiple same-family load branches coexist in one generated function, avoiding redeclaration while preserving semantic readability.

## Sample-specific recheck

### `betaLocal_Load_load_node`

- Status: FLATTENED_READABLE
- Evidence:
  - `/home/zhangshengjie/code/GE3/ge/build/tests/autofuse/st/att/add_layer_norm_autofuse_tiling_func_asc_graph0_schedule_result0_g0_3.cpp:60-63`
  - `/home/zhangshengjie/code/GE3/ge/build/tests/autofuse/st/att/add_layer_norm_autofuse_tiling_func_asc_graph0_schedule_result0_g1_3.cpp:60-63`
  - `/home/zhangshengjie/code/GE3/ge/build/tests/autofuse/st/att/add_layer_norm_autofuse_tiling_func_asc_graph0_schedule_result1_g0_3.cpp:60-63`
- Current state:
  - Old flat `TernaryOp(cond, case1, case2)` form is gone.
  - Outer block is no longer required for this sample family.
  - Output now uses readable branch-local naming and final selection form:
    - `bool is_small_load_for_betaLocal_Load_load_node = ...;`
    - `double small_load_perf_for_betaLocal_Load_load_node = ...;`
    - `double normal_load_perf_for_betaLocal_Load_load_node = ...;`
    - `double betaLocal_Load_load_node = is_small_load_for_betaLocal_Load_load_node ? ... : ...;`

### `mean_out_Store_AIV_MTE3_contrib` / `rstd_out_Store_AIV_MTE3_contrib`

- Status: FLATTENED
- Evidence:
  - `/home/zhangshengjie/code/GE3/ge/build/tests/autofuse/st/att/add_layer_norm_autofuse_tiling_func_asc_graph0_schedule_result0_g0_3.cpp:83`
  - `/home/zhangshengjie/code/GE3/ge/build/tests/autofuse/st/att/add_layer_norm_autofuse_tiling_func_asc_graph0_schedule_result0_g0_3.cpp:94`
- Current state:
  - Former trivial alias blocks now render as single-line initialization.
  - Example shape: `double mean_out_Store_AIV_MTE3_contrib = ...;`
  - No intermediate `semantic_perf` local remains in this regenerated sample family.

## Baseline cross-check

- Result: PARTIAL
- Safe conclusions:
  - Task 0 denominator `40` remains the baseline contract.
  - For the 3 regenerated target files, rendering path migration is confirmed.
  - Stage A major regression is resolved for regenerated target files.
- Remaining limitation:
  - A strict baseline-40 one-to-one accounting report is still unavailable from this verification alone.
  - Therefore this artifact does not claim full `40/40` closure.

## Real compile / run result

- Compile command validation: PASS
- Rebuild `att_ut` target for focused generator verification: PASS
- Targeted ST execution: PASS
  - Command:
    - `/home/zhangshengjie/code/GE3/ge/build/tests/autofuse/st/att/att_st --gtest_filter='TestGenAddLayerNormalModelInfo.test_autofuse_v2_axes_reorder'`
  - Result:
    - `[  PASSED  ] 1 test.`
  - Note:
    - gcov `.gcda` timestamp warnings were emitted but did not affect pass/fail.

## Pass summary

- forbidden placeholder scan: PASS
- block structure coverage: PASS_WITH_TARGETED_FLATTEN
- positive naming constraints: PASS
- baseline cross-check: PARTIAL

## Remaining gaps

- Baseline `40` strict one-to-one accounting remains open.
