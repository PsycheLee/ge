# Runtime V2 Stream Binding Tests Design

## Context

Recent branch changes added execute-stream propagation from `TaskScheduler` to worker threads and introduced
stream bind/unbind calls in `TaskWorkerImpl`. The branch also adjusted `hybrid_model_rt_v2_executor` to support
the aclnn fallback global core-control path. Existing UT/ST coverage does not fully protect these new behaviors.

## Goal

Add focused tests that cover the new stream propagation behavior, preserve compatibility for old fast_v2 test
fixtures without execute args, and exercise the new hybrid executor path without expanding unrelated coverage.

## Scope

- Add UT coverage for stream bind/unbind behavior in the multi-thread scheduler/worker path.
- Add UT coverage for legacy `FakeExecutionData` scheduling without execute args.
- Add one integration-style test on the hybrid runtime v2 executor path that covers the new fallback scenario.

## Non-Goals

- No broad refactor of scheduler or worker implementation.
- No attempt to cover every log branch or every runtime error branch.
- No new standalone test framework utilities unless existing ones are insufficient.

## Design

### Scheduler/Worker UT

Use existing fast_v2 scheduler/worker test infrastructure and runtime stubs to observe stream-related runtime calls.
The key assertions are:

- No execute stream available: scheduling still succeeds and no stream bind call is required.
- Execute stream changes: old stream is unbound before the new stream is bound.
- Worker exit with a bound stream: unbind is issued during thread shutdown.

The preferred implementation is to extend the existing runtime stub recording rather than adding production hooks.

### Legacy Fixture Compatibility UT

Protect the compatibility path introduced by zero-initializing `FakeExecutionData`. Add an explicit scheduler UT that
uses the old fixture shape with no execute args and asserts successful scheduling. This prevents future regressions
where uninitialized `ExecutionData` fields are read again.

### Hybrid Executor Integration Test

Reuse existing `hybrid_model_rt_v2_executor` test scaffolding and runtime stub helpers. Add a focused case that enters
the aclnn fallback global core-control branch and verifies the execution flow succeeds while propagating the execute
stream into the scheduler/worker path. The test should assert externally visible behavior and stub call sequence, not
private implementation details.

## Risks and Mitigations

- Runtime stub observability may be insufficient.
  Mitigation: add minimal stub-side recording fields limited to the new RTS bind/unbind calls.

- Multi-thread timing may make tests flaky.
  Mitigation: assert deterministic recorded call sets/order only after scheduler completion, avoid sleeps where
  existing synchronization utilities already exist.

- Hybrid path setup may be heavier than needed.
  Mitigation: reuse an existing nearby test fixture and only vary the inputs needed to enter the new branch.

## Validation

- Targeted fast_v2 UT covering scheduler/worker stream behavior.
- Targeted hybrid executor integration test.
- Existing related UT/ST binaries remain buildable.
