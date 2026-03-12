# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**GE (Graph Engine)** is a graph compiler and executor for Huawei Ascend AI processors, part of the CANN (Compute Architecture for Neural Networks) ecosystem. This is a C++ project with Python bindings that:

- Compiles neural network models (from PyTorch, TensorFlow, ONNX, Caffe, MindSpore) to AscendIR
- Optimizes graphs through operator fusion, memory optimization, and multi-stream parallelization
- Executes compiled models on Ascend AI hardware

**Language**: C++ (primary), Python (bindings via pybind11)
**Build System**: CMake (minimum 3.16.0, 3.20.0 recommended)
**Version**: 9.0.0

## Prerequisites

Before building or working with this codebase:

1. **Install CANN Toolkit** first (required dependency)
2. Source the CANN environment: `source /usr/local/Ascend/cann/set_env.sh` (or custom install path)
3. GCC >= 7.3.x, Python3 >= 3.9.x, CMake >= 3.16.0

## Build Commands

```bash
# Build all components (ge-compiler, ge-executor, dflow-executor)
bash build.sh

# Build specific component
bash build.sh --ge_compiler    # Build ge-compiler package
bash build.sh --ge_executor    # Build ge-executor package
bash build.sh --dflow          # Build dflow-executor package

# Debug build
bash build.sh --build_type=Debug

# With AddressSanitizer
bash build.sh --asan

# Parallel build (default 8 threads)
bash build.sh -j16

# Custom output paths
bash build.sh --output_path=/path/to/output
bash build.sh --cann_3rd_lib_path=/path/to/third_party
```

Build outputs: `.run` packages in `build_out/` directory (e.g., `cann-ge-compiler_9.0.0_ubuntu20.04.x86_64.run`)

## Test Commands

```bash
# Run all unit tests
bash tests/run_test.sh --ut

# Run specific unit tests
bash tests/run_test.sh --ut=ge              # All GE unit tests
bash tests/run_test.sh --ut=ge_common       # GE common tests
bash tests/run_test.sh --ut=rt              # Runtime tests
bash tests/run_test.sh --ut=python          # Python binding tests
bash tests/run_test.sh --ut=parser          # Parser tests
bash tests/run_test.sh --ut=dflow           # DataFlow tests
bash tests/run_test.sh --ut=engines         # All engine tests
bash tests/run_test.sh --ut=engines=fe      # Fusion engine tests

# Run system tests
bash tests/run_test.sh --st
bash tests/run_test.sh --st=ge              # All GE system tests
bash tests/run_test.sh --st=rt              # Runtime system tests

# Coverage analysis (requires lcov, gcov)
bash tests/run_test.sh -c --ut=ge_common

# Clean build artifacts
rm -rf build_ut/ build_st/ output/ build/ build_out/ cov/
```

Test build directories: `build_ut/` (unit tests), `build_st/` (system tests)

## High-Level Architecture

GE follows a layered architecture:

```
Frontend Adapters (TorchAir, TF Adapter)
           ↓
    AscendIR (AIR - Intermediate Representation)
           ↓
    GE Compiler (Graph Compilation)
           ↓
    Model/OM (Compiled Output)
           ↓
    GE Executor (Runtime Execution)
           ↓
    Ascend AI Processor Hardware
```

### Key Directories and Components

| Directory | Purpose |
|-----------|---------|
| `api/` | Public APIs (ACL, ATC, Python bindings, session management) |
| `base/` | Base infrastructure (utilities, formats, core graph structures, host CPU engine) |
| `compiler/` | **Graph Compiler** - optimization passes, operator fusion, memory/stream planning, execution engines |
| `runtime/` | **Graph Executor** - model loading/execution (v1 and v2 runtime support) |
| `parser/` | Frontend parsers (TensorFlow .pb, ONNX, Caffe, MindSpore) |
| `dflow/` | DataFlow executor (heterogeneous model execution, will decouple to separate repo) |
| `graph_metadef/` | Core data structures (Graph, Node, Tensor, Attribute), operator registry, proto definitions |
| `tests/` | Developer tests (unit tests, system tests, Python tests) |
| `examples/` | Usage examples (ACL, custom operators, fusion passes, DataFlow, Eager Style) |
| `docs/` | Documentation (architecture, build, API docs) |
| `cmake/` | CMake build scripts and third-party dependencies |

### Execution Engines (`compiler/engines/`)

- `cpu_engine/` - CPU execution engine
- `nn_engine/` - Neural network engine
- `dvpp_engine/` - Digital Vision Pre-Processing engine
- `hccl_engine/` - HCCL collective communication engine
- `rts_engine/` - RTS runtime engine
- `ffts_engine/` - Fast Fourier Transform engine
- `local_engine/` - Local execution
- `manager/` - Engine management

### Graph Optimization (`compiler/graph/`)

- `optimize/` - Optimization passes (CSE, constant folding, dead code elimination)
- `fusion/` - Operator fusion (pattern-based and auto-fusion)
- `passes/` - Compilation passes
- `build/` - Graph building
- `preprocess/` - Preprocessing
- `manager/` - Graph management

## Important Architectural Concepts

### AscendIR (AIR)

- **Static computation graph** intermediate representation (HLO-level, like ONNX/AtenIR/StableHLO)
- **Unified compilation entry** for all frontends (adapters and atc)
- Uses **Anchor-based** edge representation (DataAnchor for data flow, CtrlAnchor for control edges)
- Elements: Graph, Node (operator), Tensor, Attribute, Data Edge, Control Edge

### Operator Definition System

**Critical**: Operators are NOT defined in the GE repository. They are maintained in separate operator repositories (ops-math, ops-transformer, etc.) and shared between:
- **aclnn** (native API calling)
- **Graph execution** (GE compilation)

GE depends on external operator definitions through the operator registry. This design ensures unified operator semantics across the CANN ecosystem.

### Optimization Techniques

- **Graph-level**: CSE, constant folding, dead code elimination
- **Fusion**: Pattern-based (hand-written) and auto-fusion (automatic, codegen-based)
- **Operator-level**: Online compilation with shape-specific optimization
- **Scheduling**: Sink scheduling (device-side execution), stream planning, weight merging, SuperKernel
- **Memory**: Memory reuse, weight merging for reduced peak memory

### Execution Modes

1. **Online (via Adapters)**: GE as framework backend (TorchAir for PyTorch, TF Adapter for TensorFlow)
2. **Offline (via atc)**: Direct model file compilation (.onnx, .pb) to OM format

## Code Style and Contribution

- Follow Google's [Open Source Style Guides](https://google.github.io/styleguide/)
- Commit message format: `<type>: <description>` (types: feat, fix, docs, style, refactor, perf, test, chore, ci)
- For non-trivial changes (new features, interfaces, parameters, flow changes), discuss via Issue first
- See [CONTRIBUTING.md](CONTRIBUTING.md) for full contribution guidelines

## Common Development Patterns

- When modifying graph compilation: Look at `compiler/graph/` passes
- When adding optimization: Add passes in `compiler/graph/optimize/` or `compiler/graph/fusion/`
- When modifying execution: Check `runtime/v1/` or `runtime/v2/` based on runtime version
- When working with parsers: Check `parser/parser/` for framework-specific implementations
- When adding engines: Add under `compiler/engines/` and register in `manager/`

## External Documentation

- [Architecture](docs/architecture.md) - Detailed architecture and design
- [Build Guide](docs/build.md) - Complete build instructions
- [API Documentation](docs/graph_engine_api/) - GraphEngine API reference
- [ES Documentation](docs/es/) - Eager Style documentation
- [Python API](docs/ge_python/) - Python API docs
- [DataFlow API](docs/dflow_api/) - DataFlow API
- [LLM DataDist API](docs/llm_datadist_api/) - LLM data distribution

## Ecosystem Integration

Projects using GE as backend:
- **TorchAir**: PyTorch graph mode adapter
- **TF Adapter**: TensorFlow backend (upcoming)
- **JittorInfer**: C++ LLM inference framework
- **Triton GE Backend**: Triton Inference Server backend
