# OM2 Codegen Refactor Design

## Background

`base/common/om2/codegen` currently generates multiple source files for OM2 runtime execution. The existing implementation is functionally usable, but the generation logic has become hard to evolve for two structural reasons:

1. Code generation for a single output file is scattered across many methods and helper classes.
2. Business analysis and final code emission are tightly coupled, so changing one semantic rule often requires touching many string-building sites.

The current implementation keeps `RAW_CODE_STMT` as the final emission primitive and writes generated code into multiple files through `ProgramGenerator`, `TaskCodeGenerator`, and helper utilities.

## Scope And Non-Goals

### In Scope

- Refactor the internal architecture of `base/common/om2/codegen`
- Allow reorganization of `task_code_generator/*`
- Keep AST/emitter layer unchanged
- Keep `RAW_CODE_STMT` as the final output representation
- Preserve generated output behavior as closely as possible
- Preserve or improve the existing UT-based regression baseline, especially `program_generator_unittest.cc`

### Out Of Scope

- Changing AST node model
- Changing `CppEmitter`
- Replacing `RAW_CODE_STMT` with a different final emission primitive
- Functional redesign of generated OM2 runtime behavior

## Hard Constraints

### Compatibility

- Generated file contents should remain as close as possible to the current output
- Existing external behavior must remain unchanged
- Existing tests that guard generated content are the primary regression oracle

### Refactor Freedom

- Internal interfaces may change
- `ProgramGenerator` does not have to survive as the top-level orchestration object
- File and class decomposition can change if it reduces coupling and scattering

## Current-State Analysis

## Observed Structure

The current pipeline is roughly:

```mermaid
flowchart LR
  A[Om2Codegen] --> B[ProgramGenerator::Init]
  B --> C[PrepareGraphData / InitRuntimeParams / CreateTaskCodeGenerators]
  C --> D[GenerateInterfaceHeader]
  C --> E[GenerateResourcesSource]
  C --> F[GenerateKernelRegSource]
  C --> G[GenerateLoadAndRunSource]
  C --> H[GenerateArgsManagerSource]
  C --> I[GenerateMakeFile]
  D --> J[Program]
  E --> J
  F --> J
  G --> J
  H --> J
  I --> J
  J --> K[CppEmitter + Om2CodePrinter]
```

Task-specific code generation is delegated to `TaskCodeGenerator`, but that delegation happens late, after a large amount of file-oriented code has already been string-built inside `ProgramGenerator`.

## Main Design Problems

### Problem 1: File logic is scattered

A single generated file is composed in many places:

- `ProgramGenerator` writes file headers, classes, helper functions, runtime methods
- `TaskCodeGenerator` appends task-specific blocks into load/run implementations
- Utility logic computes kernel metadata, args metadata, runtime resources, and then directly shapes emitted code

This makes "change one semantic rule" turn into "edit several unrelated emission sites".

### Problem 2: Semantic processing and rendering are coupled

Current code often computes domain facts while immediately formatting target C++ strings:

- kernel registration info
- args table layout
- runtime resources
- task launch statements
- AICPU ext info assembly

This prevents clean reuse of business decisions and makes testing intermediate logic difficult.

### Problem 3: Static boilerplate is rebuilt procedurally

Many code blocks are mostly static with small dynamic substitutions:

- file prologue / namespace wrappers
- helper structs
- helper functions
- class definitions
- resource init / release skeletons

These are currently assembled through procedural `stringstream` building, which is verbose and fragile.

## Design Goals

1. Separate semantic analysis from final text rendering.
2. Centralize ownership of each generated file.
3. Make static boilerplate visible as complete templates instead of fragmented string assembly.
4. Preserve current generated output as regression baseline.
5. Keep migration incremental so the refactor can be landed safely.

## Design Principles

### Principle 1: Business-first, render-last

The system should first compute stable intermediate data structures that describe what must be generated. Rendering should consume those structures and should not perform business decisions.

### Principle 2: One file, one owner

Each generated output file should have one clear assembly point. Data can come from many analyzers, but final file composition should be centralized.

### Principle 3: Template for static shape, placeholders for dynamic content

Static code should live in explicit templates. Dynamic content should be inserted through well-defined placeholders. This is the core of the user's proposed "dig holes in templates and fill them later" idea.

### Principle 4: Compatibility-first migration

Refactor architecture should be introduced behind the current output contract, with snapshot-like UT coverage expanded before large-scale replacement.

## Shared Target Architecture Concepts

The three approaches differ in template granularity, but they all benefit from the same semantic layering.

### Layered Model

```mermaid
flowchart TD
  A[GeModel / TaskDef / OpDesc] --> B[Semantic Analysis Layer]
  B --> C[Intermediate Generation Model]
  C --> D[Rendering Layer]
  D --> E[Program / RAW_CODE_STMT]
  E --> F[CppEmitter / File Writer]
```

### Proposed Common Semantic Objects

- `ModelCodegenContext`
  - global readonly model facts
  - op index map
  - runtime counts
  - task generator registry results

- `GeneratedFileSpec`
  - target file kind
  - ordered sections
  - include set
  - namespace wrappers

- `KernelRegistryModel`
  - binary registration records
  - AICore/AICPU/custom AICPU metadata

- `ArgsTableModel`
  - host arg sizes
  - arg offsets
  - IO address offsets

- `TaskExecutionModel`
  - ordered launch operations
  - per-task dynamic snippets
  - shared helper requirements

- `ResourceModel`
  - stream / notify / event / label counts
  - init and release requirements

These are not necessarily all materialized as one giant object in every approach, but they define the semantic decomposition target.

## Approach 1: File-Level Templates

## Summary

Each generated output file has one main template. Semantic analyzers produce placeholder values and block content. File assembly happens by substituting placeholders into the corresponding file template.

This is the most direct implementation of the user's idea.

## Core Idea

Example for a generated file:

- `interface_header.tpl`
- `resources_source.tpl`
- `kernel_registry_source.tpl`
- `load_and_run_source.tpl`
- `args_manager_source.tpl`
- `makefile.tpl`

Each template contains mostly complete static code and named placeholders such as:

- `{{include_block}}`
- `{{class_decl_block}}`
- `{{resource_init_block}}`
- `{{task_distribution_impl_block}}`
- `{{run_impl_block}}`

The renderer fills each placeholder with a fully generated string block, then converts the final file content into one `RAW_CODE_STMT`.

## Class Diagram

```mermaid
classDiagram
  class Om2Codegen {
    +Om2CodegenAndCompile(model, output_files)
  }

  class Om2GenerationPipeline {
    +Build(model) Program
  }

  class ModelSemanticAnalyzer {
    +Analyze(model) ModelCodegenContext
  }

  class FileTemplateRepository {
    +GetTemplate(file_kind) string
  }

  class FileBlockBuilder {
    +BuildInterfaceBlocks(ctx) FileBlockMap
    +BuildResourcesBlocks(ctx) FileBlockMap
    +BuildKernelRegistryBlocks(ctx) FileBlockMap
    +BuildLoadAndRunBlocks(ctx) FileBlockMap
    +BuildArgsManagerBlocks(ctx) FileBlockMap
  }

  class FileTemplateRenderer {
    +Render(template, block_map) string
  }

  class ProgramAssembler {
    +AppendFile(file_kind, rendered_text) void
  }

  Om2Codegen --> Om2GenerationPipeline
  Om2GenerationPipeline --> ModelSemanticAnalyzer
  Om2GenerationPipeline --> FileTemplateRepository
  Om2GenerationPipeline --> FileBlockBuilder
  Om2GenerationPipeline --> FileTemplateRenderer
  Om2GenerationPipeline --> ProgramAssembler
```

## Sequence Diagram

```mermaid
sequenceDiagram
  participant O as Om2Codegen
  participant P as Om2GenerationPipeline
  participant A as ModelSemanticAnalyzer
  participant B as FileBlockBuilder
  participant T as FileTemplateRepository
  participant R as FileTemplateRenderer
  participant S as ProgramAssembler

  O->>P: Build(model)
  P->>A: Analyze(model)
  A-->>P: ModelCodegenContext
  loop each generated file
    P->>B: Build blocks(file_kind, ctx)
    B-->>P: FileBlockMap
    P->>T: Get template(file_kind)
    T-->>P: file template
    P->>R: Render(template, block_map)
    R-->>P: rendered file text
    P->>S: AppendFile(file_kind, text)
  end
  S-->>P: Program
```

## File Ownership Model

- One file template per output file
- One file block builder per output file
- Task generators no longer write directly into arbitrary file vectors
- Task generators return structured task fragments consumed by file block builders

## How Dynamic "Holes" Work

Template example:

```cpp
{{file_header}}
namespace om2 {
{{common_types}}
{{class_declarations}}
}  // namespace om2
```

The renderer performs deterministic placeholder replacement. Missing placeholders are treated as errors.

## Advantages

- Very easy to reason about generated file ownership
- Static code becomes readable and maintainable
- Strongly aligns with the user’s mental model
- Simplifies future diff review because static code is no longer reconstructed from many small writes

## Disadvantages

- Large files still become large templates
- Placeholder blocks can become overly coarse
- Complex files like `load_and_run.cpp` may still hide too much dynamic complexity in a single file-level render step

## Best Fit

Good if the primary pain is "a file is assembled from too many places" and the team wants the most intuitive refactor path with minimal conceptual overhead.

## Compatibility Strategy

- Preserve exact section order in templates according to current output
- Reuse existing helper functions to compute string fragments at first
- Replace one file at a time behind golden-content tests

## Migration Strategy

1. Introduce `ModelCodegenContext`
2. Introduce file templates with placeholders
3. Migrate easiest files first:
   - Makefile
   - interface header
   - resources source
4. Migrate kernel registry and args manager
5. Migrate load-and-run last

## Main Risks

- One template becomes a new monolith
- Placeholder naming discipline may degrade over time
- Dynamic sections for load/run may still be too large for clean ownership

## Approach 2: Section-Level Templates

## Summary

Each output file is assembled from multiple section templates. A file becomes a composition of reusable smaller templates such as includes, helper struct definitions, class declarations, init function skeletons, and task loop segments.

This is the most modular template architecture.

## Core Idea

Instead of one template per file, use many smaller templates:

- `common/include_block.tpl`
- `common/namespace_begin.tpl`
- `interface/args_table_class.tpl`
- `resources/init_resources_impl.tpl`
- `load_run/run_impl_begin.tpl`
- `load_run/task_distribution_stmt.tpl`
- `load_run/task_distribution_helpers.tpl`

Each file assembler selects and orders section templates, then fills placeholders in each section.

## Class Diagram

```mermaid
classDiagram
  class Om2GenerationPipeline {
    +Build(model) Program
  }

  class ModelSemanticAnalyzer {
    +Analyze(model) ModelCodegenContext
  }

  class SectionTemplateRepository {
    +Get(section_id) string
  }

  class FileAssembler {
    +Assemble(file_kind, ctx) string
  }

  class SectionPlanner {
    +Plan(file_kind, ctx) SectionPlan
  }

  class SectionRenderer {
    +Render(section_template, section_model) string
  }

  class TaskFragmentCollector {
    +Collect(ctx) TaskFragmentModel
  }

  Om2GenerationPipeline --> ModelSemanticAnalyzer
  Om2GenerationPipeline --> FileAssembler
  FileAssembler --> SectionPlanner
  FileAssembler --> SectionTemplateRepository
  FileAssembler --> SectionRenderer
  FileAssembler --> TaskFragmentCollector
```

## Sequence Diagram

```mermaid
sequenceDiagram
  participant P as Om2GenerationPipeline
  participant A as ModelSemanticAnalyzer
  participant F as FileAssembler
  participant SP as SectionPlanner
  participant TR as SectionTemplateRepository
  participant SR as SectionRenderer

  P->>A: Analyze(model)
  A-->>P: ModelCodegenContext
  loop each file
    P->>F: Assemble(file_kind, ctx)
    F->>SP: Plan sections(file_kind, ctx)
    SP-->>F: ordered section plan
    loop each section
      F->>TR: Get(section_id)
      TR-->>F: section template
      F->>SR: Render(section, section model)
      SR-->>F: rendered section
    end
    F-->>P: rendered file text
  end
```

## File Ownership Model

- File assembly is still centralized
- Static code is stored in many section templates
- Shared sections can be reused across files
- Task generators provide section models, not raw emitted text

## Advantages

- Most modular and reusable
- Best separation between semantic units and final text fragments
- Fine-grained ownership of generated code areas
- Good for long-term maintainability if many more generated file types will appear

## Disadvantages

- Highest conceptual complexity
- Template inventory can explode
- Harder to trace final output for a developer unfamiliar with the structure
- Can become over-engineered for the current scope

## Best Fit

Good if OM2 codegen is expected to grow substantially and if the team is willing to invest in a more framework-like code generation architecture.

## Compatibility Strategy

- Preserve file-level section ordering identical to current output
- Introduce section snapshots in UTs
- Use strict rendering order contracts so content placement remains deterministic

## Migration Strategy

1. Define canonical sections for each file
2. Migrate stable static parts into section templates
3. Introduce section renderers for dynamic pieces
4. Convert task generators to section model producers
5. Replace direct string assembly incrementally

## Main Risks

- Too much abstraction for a module whose main goal is still "generate these 5-6 files"
- Debugging output mismatches may require jumping across many templates
- Team adoption cost is highest among the three approaches

## Approach 3: Hybrid Templates Plus Semantic Document Model

## Summary

Use file-level templates for overall file shape and section-level templates only for complicated dynamic regions. Business logic first produces an intermediate "document model", then rendering fills file templates and selectively renders complex sections through smaller section renderers.

This combines the simplicity of Approach 1 with the maintainability of Approach 2.

## Core Idea

The generation pipeline is split into two explicit stages:

1. Semantic stage  
   Build a strongly structured intermediate model:
   - runtime facts
   - kernel registration data
   - args table data
   - task execution fragments
   - resource initialization needs

2. Rendering stage  
   Use:
   - one main template per file for file skeleton
   - small sub-renderers or section templates for complex dynamic blocks

This keeps file ownership obvious while avoiding giant placeholder blocks.

## Class Diagram

```mermaid
classDiagram
  class Om2Codegen {
    +Om2CodegenAndCompile(model, output_files)
  }

  class Om2DocumentBuilder {
    +Build(model) Om2DocumentModel
  }

  class Om2DocumentModel {
    +interface_header InterfaceFileModel
    +resources_source ResourcesFileModel
    +kernel_registry_source KernelRegistryFileModel
    +load_and_run_source LoadRunFileModel
    +args_manager_source ArgsManagerFileModel
    +makefile MakefileModel
  }

  class FileTemplateRenderer {
    +Render(file_model) string
  }

  class TaskFragmentRenderer {
    +RenderLaunchStatements(model) string
    +RenderHelperImpls(model) string
  }

  class KernelRegistryAnalyzer
  class ArgsTableAnalyzer
  class ResourceAnalyzer
  class TaskExecutionAnalyzer

  Om2Codegen --> Om2DocumentBuilder
  Om2DocumentBuilder --> KernelRegistryAnalyzer
  Om2DocumentBuilder --> ArgsTableAnalyzer
  Om2DocumentBuilder --> ResourceAnalyzer
  Om2DocumentBuilder --> TaskExecutionAnalyzer
  Om2DocumentBuilder --> Om2DocumentModel
  Om2Codegen --> FileTemplateRenderer
  FileTemplateRenderer --> TaskFragmentRenderer
```

## Sequence Diagram

```mermaid
sequenceDiagram
  participant O as Om2Codegen
  participant B as Om2DocumentBuilder
  participant K as KernelRegistryAnalyzer
  participant G as ArgsTableAnalyzer
  participant R as ResourceAnalyzer
  participant T as TaskExecutionAnalyzer
  participant F as FileTemplateRenderer

  O->>B: Build(model)
  B->>K: Analyze kernel registration
  K-->>B: KernelRegistryModel
  B->>G: Analyze args table
  G-->>B: ArgsTableModel
  B->>R: Analyze resources
  R-->>B: ResourceModel
  B->>T: Analyze tasks
  T-->>B: TaskExecutionModel
  B-->>O: Om2DocumentModel
  loop each file model
    O->>F: Render(file model)
    F-->>O: rendered file text
  end
```

## File Ownership Model

Each generated file has:

- one file model
- one file template
- one renderer entrypoint

Complex regions such as task-distribution code use dedicated fragment renderers.

## How It Solves The Current Pain

### For scattering

Every generated file has one assembly owner.

### For business/render coupling

Semantic analyzers no longer emit strings. They output typed models.

### For static boilerplate

Static file skeletons live in templates.

### For complex dynamic generation

Fragments such as launch code or args setup remain programmable, but they are localized in dedicated renderers.

## Advantages

- Best balance of simplicity and scalability
- Matches the current module size and complexity
- Strong compatibility path because migration can happen file by file and analyzer by analyzer
- Avoids section-template over-fragmentation
- Allows removal of `ProgramGenerator` if desired without forcing it

## Disadvantages

- More work than pure file-level templates
- Requires careful definition of document models
- Needs discipline to prevent semantic logic from slipping back into renderers

## Best Fit

Best fit for the current OM2 codegen refactor.

It directly addresses the two known pain points without creating a heavy generic framework.

## Compatibility Strategy

- Keep output file list unchanged
- Preserve file order and statement order
- Reuse current helper algorithms first, then refactor internals under stable outputs
- Expand current UTs to compare file content more explicitly during migration

## Migration Strategy

1. Introduce document model and analyzers without changing final output
2. Migrate one output file at a time to template-based rendering
3. Keep old and new pipelines coexisting temporarily behind a switch or isolated classes
4. Diff generated output against current golden behavior
5. Remove legacy `ProgramGenerator` only after all files are migrated

## Main Risks

- Analyzer boundaries may initially be drawn too coarsely
- Temporary coexistence of old and new flow can increase short-term complexity
- Load/run path remains the hardest area and needs strong regression tests

## Comparison

| Dimension | Approach 1 File-Level | Approach 2 Section-Level | Approach 3 Hybrid |
|---|---|---|---|
| Conceptual simplicity | High | Low | Medium |
| Static boilerplate readability | High | High | High |
| Fine-grained modularity | Medium | High | Medium-High |
| Migration cost | Low-Medium | High | Medium |
| Risk of over-engineering | Low | High | Medium |
| Fit for current OM2 scale | Good | Questionable | Best |
| Alignment with user intent | High | Medium | High |

## Recommended Direction

Recommendation: **Approach 3, the hybrid template plus semantic document model**.

### Why not Approach 1 only

Approach 1 solves the visible file scattering problem, but it risks turning large placeholders into a new hidden monolith. `load_and_run.cpp` is complex enough that a single file template with huge dynamic blocks would improve readability only partially.

### Why not Approach 2

Approach 2 is architecturally clean, but it introduces too much framework overhead for the current module size. It is more likely to slow the team down than to help.

### Why Approach 3

Approach 3 keeps the mental model simple:

- analyze first
- build document model
- render with file templates

At the same time, it preserves enough flexibility to isolate hard dynamic regions such as:

- task distribution statements
- launch helper implementations
- args generation
- binary registration fragments

## Recommended Architecture In Detail

## Proposed Components

### 1. Semantic Layer

- `Om2DocumentBuilder`
  - top-level coordinator
  - replaces most of current `ProgramGenerator::Init + Generate*` orchestration

- `KernelRegistryAnalyzer`
  - computes registration records
  - no string emission

- `ArgsTableAnalyzer`
  - computes `ArgsInfo`, IO offsets, host args layout

- `ResourceAnalyzer`
  - computes stream/notify/event/label/resource facts

- `TaskExecutionAnalyzer`
  - iterates task defs
  - delegates task semantics to task-specific contributors
  - produces structured task fragments

### 2. Rendering Layer

- `FileTemplateRepository`
  - stores file skeleton templates as raw string constants or dedicated template files

- `Om2FileRenderer`
  - one entrypoint per generated file

- `TaskFragmentRenderer`
  - renders difficult dynamic blocks used inside file renderers

### 3. Adapter Layer For Existing Task Generators

Do not let task generators continue writing directly into arbitrary output vectors.

Instead, change them to produce fragment models such as:

- `TaskLaunchFragment`
- `TaskHelperFragment`
- `TaskArgsFragment`

This preserves task-specific knowledge while removing direct file ownership from task generators.

## Recommended Class Diagram

```mermaid
classDiagram
  class Om2Codegen {
    +Om2CodegenAndCompile(model, output_files)
  }

  class Om2DocumentBuilder {
    +Build(model) Om2DocumentModel
  }

  class Om2DocumentModel

  class KernelRegistryAnalyzer
  class ArgsTableAnalyzer
  class ResourceAnalyzer
  class TaskExecutionAnalyzer

  class TaskFragmentContributor {
    <<interface>>
    +AnalyzeTask(task_ctx) TaskFragmentBundle
  }

  class Om2FileRenderer {
    +RenderInterface(model) string
    +RenderResources(model) string
    +RenderKernelRegistry(model) string
    +RenderLoadAndRun(model) string
    +RenderArgsManager(model) string
    +RenderMakefile(model) string
  }

  class FileTemplateRepository
  class TaskFragmentRenderer

  Om2Codegen --> Om2DocumentBuilder
  Om2DocumentBuilder --> KernelRegistryAnalyzer
  Om2DocumentBuilder --> ArgsTableAnalyzer
  Om2DocumentBuilder --> ResourceAnalyzer
  Om2DocumentBuilder --> TaskExecutionAnalyzer
  TaskExecutionAnalyzer --> TaskFragmentContributor
  Om2Codegen --> Om2FileRenderer
  Om2FileRenderer --> FileTemplateRepository
  Om2FileRenderer --> TaskFragmentRenderer
```

## Recommended Rendering Ownership

| Generated file | Owner |
|---|---|
| `<model>_interface.h` | Interface file renderer |
| `<model>_resources.cpp` | Resources file renderer |
| `<model>_kernel_reg.cpp` | Kernel registry renderer |
| `<model>_load_and_run.cpp` | Load/run renderer |
| `<model>_args_manager.cpp` | Args manager renderer |
| `Makefile` | Makefile renderer |

Each file renderer should be the only place that decides final section order for that file.

## Compatibility And Regression Strategy

## Backward Compatibility Requirements

### Generated Output Compatibility

- Preserve file names
- Preserve namespace layout
- Preserve helper function signatures unless an internal-only change is proven safe
- Preserve task emission order
- Preserve kernel registration ordering
- Preserve args table ordering and offsets

### API Compatibility

- `Om2Codegen` external entrypoint should remain stable initially
- Internal classes may be replaced
- `ProgramGenerator` may survive temporarily as compatibility facade, then be removed

### Test Compatibility

- Existing `program_generator_unittest.cc` remains valid baseline
- New tests should compare:
  - file-level generated text
  - intermediate semantic model where helpful
  - fragment rendering for high-risk paths

## Verification Strategy

### Verification Layers

1. Semantic model tests
   - registration records
   - args info
   - runtime counts
   - task fragment structure

2. Renderer tests
   - template placeholder replacement
   - section order
   - dynamic block rendering

3. Golden output tests
   - generated text equivalent to baseline

4. End-to-end codegen tests
   - same output files generated
   - same compile path behavior

## Migration Plan

## Phase 1: Stabilize the baseline

- Expand UTs around generated file text
- Add explicit content snapshots for the most volatile files
- Identify statement ordering invariants

## Phase 2: Introduce semantic model without switching rendering

- Create analyzers and document model
- Reuse existing logic to populate the model
- Keep legacy render path alive

## Phase 3: Migrate simple files first

- Makefile
- interface header
- resources source

These files have high static content and low semantic volatility.

## Phase 4: Migrate medium-complexity files

- args manager
- kernel registry

## Phase 5: Migrate load-and-run

This should be last because it contains the densest coupling between task semantics and final emitted code.

## Phase 6: Remove legacy assembly path

- Remove old direct-write file assembly from `ProgramGenerator`
- Keep a thin top-level orchestrator or remove `ProgramGenerator` entirely

## Failure Containment

To reduce landing risk:

- Migrate one file at a time
- Keep per-file output diff comparison
- Avoid cross-file refactor plus behavior change in the same patch

## Design Decision On ProgramGenerator

`ProgramGenerator` should not be treated as a design requirement.

Two acceptable end states:

### Option A: Keep it as thin facade

`ProgramGenerator` becomes a small coordinator that delegates to:

- analyzers
- document builder
- file renderers

This is useful if many tests or call sites are already framed around the name.

### Option B: Replace it

Introduce `Om2DocumentBuilder + Om2FileRenderer + Om2GenerationPipeline` and let `Om2Codegen` call them directly.

This is cleaner if the team wants the architecture to reflect the refactor explicitly.

Preferred choice: **Option A during migration, Option B after the refactor stabilizes**.

## Final Recommendation

Proceed with **Approach 3**:

- file-level templates for overall generated file shape
- structured semantic document model for business results
- localized fragment renderers for complex dynamic blocks
- `RAW_CODE_STMT` preserved as the final AST boundary
- compatibility-first migration validated by existing and expanded UT baselines

This approach best satisfies:

- maintainability
- low-risk migration
- output compatibility
- clear separation of business processing and code emission
- the user’s desired "template with holes" model without excessive framework complexity

## Open Follow-Up Questions For Implementation Planning

1. Should templates live as compile-time string constants or external `.tpl` files?
2. Should `ProgramGenerator` remain as migration facade or be removed immediately after the first full cut-over?
3. Which generated file should be chosen as the first migration pilot:
   - `Makefile`
   - interface header
   - resources source
   - kernel registry

