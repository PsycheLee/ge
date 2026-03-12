---
name: ge-cmake-triage
description: Diagnose and fix GE/CANN CMake failures after code sync, branch update, or run package update. Use when users mention configure/build/link/runtime errors such as Could NOT find securec, missing MINIZIP_INCLUDE/MINIZIP_LIBRARY, undefined __gcov_init/__gcov_exit, fatal error proto/*.pb.h not found, or runtime missing shared libraries like libunified_dlog.so.
---

# GE CMake Triage

Diagnose CMake failures in GE quickly, then apply the smallest CMake-side fix instead of source-code bypasses.

## Workflow

1. Classify failure stage.
- `configure`: `Could NOT find ...`
- `compile`: `fatal error: ... No such file or directory`
- `link`: `undefined reference ...`
- `runtime`: `error while loading shared libraries ...`

2. Capture reproducible command and target.
- Keep the exact `cmake -S/-B` and `cmake --build --target ...` command.
- Reproduce with one failing target first.

3. Verify toolchain and key cache flags.
- Check `CMAKE_BUILD_TYPE`, `ENABLE_GCOV`, `ENABLE_OPEN_SRC`, `ASCEND_INSTALL_PATH`, `ASCEND_3RD_LIB_PATH`.
- Prefer `-DENABLE_GCOV=true -DCMAKE_BUILD_TYPE=GCOV` together.

4. Inspect generated build facts, not only source CMake.
- Read target `flags.make`, `build.make`, `link.txt`, and top-level `CMakeFiles/Makefile2`.
- Confirm include path, link libs, and dependency edges are present in generated files.

5. Apply minimal target-level fix.
- Add missing include path with `target_include_directories(...)`.
- Add missing generation dependency with `add_dependencies(...)`.
- Add missing runtime/link dependency in `target_link_libraries(...)`.

6. Rebuild the same target and confirm.
- Use the same target command to avoid false positives from full-build side effects.
- Report exact changed files and root cause.

## Quick Checks

Run these checks after reproducing:

```bash
git status --short
grep -n "ut_graph_construction.dir/all\\|metadef_protos.dir/all" <build_dir>/CMakeFiles/Makefile2
sed -n '1,200p' <build_dir>/<target_path>/CMakeFiles/<target>.dir/flags.make
sed -n '1,200p' <build_dir>/<target_path>/CMakeFiles/<target>.dir/link.txt
```

Use `VERBOSE=1` build when compile/link command details are missing.

## Fix Patterns

Load [references/error-signatures.md](references/error-signatures.md) and match the current error signature directly.

## Patch Rules

- Prefer fixing CMake dependencies/paths over editing test or business code to avoid includes.
- Do not hide errors by removing includes or changing test logic.
- Keep fixes local to the failing target when possible.

