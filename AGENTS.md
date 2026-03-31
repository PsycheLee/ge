# Repository Guidelines

## Project Structure & Module Organization
GE is a C++/CMake codebase for the Ascend Graph Engine. Core modules live in `compiler/`, `runtime/`, `parser/`, `graph_metadef/`, `api/`, `dflow/`, and shared support code in `base/` and `inc/`. Tests are organized under `tests/` by domain, with separate `ut/` and `st/` trees such as `tests/ge/ut`, `tests/parser/st`, and `tests/python_tests/v1`. Developer scripts live in `scripts/`; reference docs and architecture notes live in `docs/`; runnable samples live in `examples/`. Build outputs are typically written to `build/`, `build_out/`, `build_ut/`, `build_st/`, `output/`, and `cov/`.

## Build, Test, and Development Commands
- Persistent constraint: GE compilation and all UT/ST verification must run in Docker, not on the host. Use `$build-ge-in-docker` for builds, test execution, and environment troubleshooting.
- `pip3 install -r requirements.txt`: install Python-side tooling required by scripts and tests.
- `bash scripts/check_env.sh`: verify GCC, CMake, Python, and other required dependencies before building.
- `source /usr/local/Ascend/cann/set_env.sh`: load the CANN toolkit environment before build or test.
- Use `$build-ge-in-docker` when GE components must be built or debugged inside Docker with the repository’s approved Ubuntu 22.04, CANN volume, and isolated output-volume workflow.
- `bash build.sh`: build all packages (`ge-compiler`, `ge-executor`, and `dflow`).
- `bash build.sh --ge_compiler` or `bash build.sh --ge_executor`: build one component when iterating locally.
- `bash tests/run_test.sh --ut=ge_common`: run a focused unit-test target; use `--st=<target>` for system tests.
- `bash tests/run_test.sh -c --ut=ge`: generate coverage data in `cov/`.

## Coding Style & Naming Conventions
Follow Google-style C++ conventions as enforced by [`.clang-format`](/Users/changan/code/ge/.clang-format): 2-space indentation, no tabs, attached braces, and a 120-column limit. Match existing local naming: file names are usually `lower_snake_case`, C++ tests commonly end with `_ut.cc` or `_st.cc`, and Python tests use `test_*.py`. Before submitting, run `bash scripts/check_clang_format.sh -c`; use `bash scripts/format_source_code.sh -c` when applicable to repo-managed paths.

## Testing Guidelines
GE UT/ST execution is Docker-only in this repository. Do not claim local host-side UT/ST results as validation.
Prefer targeted UT/ST runs over full suites. Choose the narrowest `tests/run_test.sh` target that covers your change, for example `--ut=parser`, `--ut=dflow`, or `--st=ge`. Add tests beside the affected subsystem and follow the surrounding naming pattern. For risky compiler or runtime changes, include both a focused UT and the closest available ST.

## Commit & Pull Request Guidelines
Use commit titles in the repository’s existing format: `<type>: <short description>` such as `feat: add parser fallback` or `fix: handle empty attr list`. Common types are `feat`, `fix`, `docs`, `refactor`, `test`, `perf`, `style`, `chore`, and `ci`. For non-trivial features, interfaces, config changes, or flow changes, open an Issue first. PRs should follow [`.gitcode/PULL_REQUEST_TEMPLATE.zh-CN.md`](/Users/changan/code/ge/.gitcode/PULL_REQUEST_TEMPLATE.zh-CN.md): describe intent, mark the change type, link the Issue, list test steps, and complete the checklist.
