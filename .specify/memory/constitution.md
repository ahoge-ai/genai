# genai Constitution

## Core Principles

### I. Host Interface as the Boundary

All generation is accessed through a host interface per modality (for images, operations such as
initialize, import, add, list, load, unload, and generate; the feature contracts define the exact
methods). Clients, including the UI, MUST depend only on this
interface, never on a host's internals. The **browser host** (the host built now) MUST execute all
model compute through WebNN graphs, with no backend-specific compute paths (raw WebGPU kernels,
WASM inference runtimes); non-tensor steps (tokenizers, schedulers, pre/post-processing) are plain
TypeScript. Other hosts (e.g. Node with existing Python/PyTorch pipelines) MAY use other runtimes
but MUST implement the same interface and task contracts.

*Rationale*: WebNN is how the browser host reaches hardware; the interface is what lets the same
UI and clients work against any host.

### II. Graphs Defined in Code, Weights Mapped Separately

In the browser host, pipeline components MUST build their WebNN graphs in code via `MLGraphBuilder`. Model weights
are loaded into these pipeline-defined graphs; weights MUST NOT define topology. Each component
MUST declare a weight manifest (tensor names, dtypes, shapes), and the mapping from checkpoint
tensor names to graph constants MUST be a separate, swappable layer from the graph topology, so
one architecture accepts any compatible checkpoint (e.g. fine-tunes).

*Rationale*: Owning the graph definition keeps topology reviewable and portable across model
families, and decoupling weights lets a single implementation serve many checkpoints.

### III. Schemas Are the Contract

Every action MUST declare an input schema and an output schema, authored in zod (with `.meta()`
presentation hints) and exposed by hosts as JSON Schema. These schemas are the sole contract
between hosts and clients: the UI MUST render input collection from the host-provided JSON Schema
rather than from pipeline- or host-specific code. Common
tasks (e.g. `txt2img`) MUST be defined as shared task contracts with a base schema that
pipelines extend with model-specific fields; a pipeline MUST NOT redefine a shared task's base
fields incompatibly.

*Rationale*: Schemas let new pipelines appear in the UI with no UI changes, and shared task
contracts let consumers treat different models implementing the same task uniformly.

### IV. Modality Separation

Generation is split at the top level into an **image** branch (diffusion-style generation,
including video such as txt2vid) and a **text** branch (autoregressive generation). Each branch
owns its abstractions; code shared between branches MUST be limited to genuinely
modality-neutral pieces (WebNN graph-building primitives, weight loading, schema utilities).

*Rationale*: Diffusion (fixed-shape graphs, denoising loops) and autoregressive decoding (KV
caches, token streaming) have different runtime shapes; forcing one abstraction over both would
distort both.

### V. Model-Agnostic Core

Core abstractions (components, pipelines, actions, task contracts, weight mapping) MUST NOT
encode assumptions specific to any single model family. Stable Diffusion 1.5 is the first
pipeline, not the template: additional runtimes (e.g. Krea 2, Moss, LTX) MUST be addable as
new pipelines without modifying core. A change to core motivated by one pipeline MUST be
justified as generally applicable.

*Rationale*: The value of the framework is that heterogeneous model runtimes share one
structure; leaking one model's shape into core defeats that.

### VI. Simplicity

Build what the current pipelines need. Abstractions MUST be justified by at least one concrete
pipeline using them; speculative extension points, configuration, and generality are not added
ahead of need (YAGNI). Roadmap models inform design review but do not by themselves justify new
code.

*Rationale*: The abstraction set is young; premature generality is harder to remove than to add.

### VII. Serializable Protocol

Every host interface method's inputs, outputs, and events MUST be serializable so the interface
can be carried over JSON-RPC (binary payloads may be encoded by the transport). Host-specific
values that cannot be serialized (e.g. browser file handles) MUST be confined to clearly typed,
host-advertised source kinds. Long-running operations MUST report progress as events and MUST be
cancellable.

*Rationale*: Keeping the in-process browser host wire-compatible from the start makes remote hosts
an addition rather than a redesign.

## Platform Constraints

- **Hosts**: The browser host runs in the user's browser with WebNN. Additional hosts (e.g. Node)
  are future work and are added behind the same interface.
- **Model files**: Model files live on the user's disk. The browser host accesses them through the
  File System Access API and MUST NOT copy weights into browser storage (IndexedDB, OPFS, Cache).
  Imported model files are referenced in place; downloads of missing components are written to a
  user-chosen app directory. Model *configurations* are persisted as files and reference model
  files by location; host-internal file handles MAY be persisted by the host and never appear in
  configurations.
- **Language & layout**: TypeScript in a pnpm monorepo. The library is `@ahoge/genai`
  (`packages/genai`) with subpath exports per layer (protocol, browser host); the reference UI is
  `@ahoge/gen-ui` (`apps/gen-ui`). The library MUST NOT depend on the UI.
- **Static shapes**: WebNN graphs are static-shaped. Pipelines MUST declare the shapes they
  support as constraints derived from model config and MUST declare which components are
  shape-dependent; action schemas MUST constrain inputs to the declared constraints. The host
  rebuilds shape-dependent components when a request's shape changes; per-shape caching is not
  done unless a feature plan justifies it.
- **Capability checks**: Browser-host pipelines MUST declare the WebNN operations they require and
  check them against the active context before reading tensor data, failing with an actionable
  error rather than mid-execution. Numeric precision is resolved from device-reported data-type
  support and the model's data types, converting where possible; a pipeline fixes a precision only
  with a stated reason.
- **Memory**: Weight loading MUST account for browser memory limits; loading strategy (streaming,
  caching, per-component load/unload) is a design decision documented in each pipeline's plan.

## Development Workflow

- Work follows Spec Kit: substantial changes are captured in specs and plans before
  implementation; small changes need not go through the full workflow.
- Each feature plan MUST include a Constitution Check confirming compliance with the principles
  above, and MUST record any justified deviation.
- Interfaces between layers (component, pipeline, action, task contract) are documented as
  contracts in the feature plan and kept in sync with code.
- `pnpm typecheck` MUST pass before work is considered complete.

## Governance

This constitution supersedes other project practices. Amendments are made by updating this file
with a Sync Impact Report, and dependent specs and plans are reviewed for consistency.
Versioning follows semantic versioning: MAJOR for removing or redefining a principle, MINOR for
adding a principle or materially expanding guidance, PATCH for clarifications. Reviews of plans
and changes MUST verify compliance; added complexity MUST be justified against Principle VI.
Runtime agent guidance lives in `AGENTS.md`.

**Version**: 2.0.2 | **Ratified**: 2026-11-01 | **Last Amended**: 2026-11-02
