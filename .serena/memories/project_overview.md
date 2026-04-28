# GE project overview

- Purpose: GE (Graph Engine) is CANN's graph compiler/executor for Ascend AI processors, supporting graph optimization, stream/memory planning, and runtime execution.
- Main modes: offline compile (ATC) and online runtime backend integration.
- Core stack: C++ (primary), CMake-based build, Python helper scripts.
- Major modules:
  - `compiler/`: graph compilation and optimization.
  - `runtime/`: model loading, task distribution, runtime execution.
  - `graph_metadef/`: graph metadata/types/register.
  - `api/`: public interfaces (ACL/ATC/session/python bindings).
  - `tests/`: UT/ST and stubs.

Docs read: `README.md`, `docs/build.md`, `AGENTS.md`.
