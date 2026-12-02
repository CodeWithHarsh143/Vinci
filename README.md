# Vinci

An AI engineering platform built progressively, version by version. Each version solves one engineering problem and proves it with tests before the next begins. RAG, code review, memory, and evaluation are built as subsystems of this one project — not separate repos.

---

## Foundation — Complete

Agent foundation: LLM reasoning connected to real tool execution, proven end-to-end (user → agent → real tools → real LLM → answer) with 61 passing tests.

- [x] Async TaskQueue (workers, timeouts, graceful shutdown)
- [x] LLM client (`generate`, `generate_structured`, `chat`, tool calling)
- [x] Structured output with Pydantic validation + retry
- [x] `BaseTool` + `ToolResult` abstraction
- [x] `ReadFileTool` (path validation, size limits, chunked reads)
- [x] `SearchCodeTool` (ripgrep subprocess, exit-code handling)
- [x] `ToolsRegistry` (registration, OpenAI-compatible schemas, dispatch)
- [x] Agent loop (tool calls → execution → results → repeat)
- [x] Termination (final answer / max iterations / time limit)
- [x] Provider quirks handled (e.g. Gemini thought-signature echo)
- [x] 61 testcases with pytest
- [x] End-to-end demo with real API

---

## V0.1 — Production Agent Core (completed)

### Why this version?

The loop works, but failures are ad-hoc. Before RAG or code review get built on top, the runtime needs defined execution semantics — what happens on cancel, timeout, and tool failure — plus the logging and state to debug it.

### Build Checklist

- [x] Execution context
- [x] Cancellation propagation
- [x] Timeout propagation
- [x] Structured errors
- [x] Agent state management
- [x] Configuration
- [x] Structured logging
- [x] Integration tests
- [x] Failure handling

### Expected Outcome

An agent that fails predictably, shuts down cleanly, and explains what happened — ready for V0.2 Advanced AI Engineering to build on.

---

## V0.2 — Advanced AI Engineering (next)

### Why this version?

The runtime is solid, but Vinci still talks to a single hardcoded LLM provider. Production AI applications need provider portability, measurable token and cost usage, graceful model failure handling, and control over what enters the context window. This version builds that application layer.

Roadmap: `roadmap.txt` · Design: `docs/design/v0.2-provider-abstraction.md`

### Build Checklist

- [ ] Provider abstraction (`LLMProvider` protocol, error taxonomy) (current)
- [ ] Multiple LLM providers (Gemini free tier, OpenAI-compatible/Ollama optional, Fake for tests)
- [ ] Model selection (model catalog: context window, pricing, capabilities)
- [x] Structured outputs (Pydantic validation + retry — landed early in the foundation)
- [ ] Token counting (usage metadata on every response, aggregated per run)
- [ ] Cost tracking (pricing table × usage)
- [ ] Fallback models (retryable vs fatal error classification)
- [ ] Context-window management (token-aware history trimming)
- [ ] Streaming responses
- [ ] Prompt management (templates, versioning)
- [ ] Conversation management (session history beyond a single run)

### Acceptance Criteria

- Providers can be switched without changing agent logic.
- Streaming works correctly.
- Token and cost usage is measurable.
- Model failures are handled gracefully.

### Expected Outcome

A flexible AI application layer: provider-portable, measurable, and failure-tolerant — ready for V0.3 Production RAG.

---

## Later Versions

See `roadmap.txt` for the full plan and detailed acceptance criteria.

- **V0.3 — RAG Engine**: ingestion, chunking, embeddings, vector search, hybrid retrieval, reranking, citations, retrieval evaluation
- **V0.4 — Agent Reliability**: tool-call validation, context-window and token budgets, execution limits, structured events
- **V0.5 — Streaming and Structured Generation**: incremental output, streaming tool-call assembly, async events
- **V0.6 — Agent Evaluation**: success rate, tool selection/arguments, retrieval metrics, latency, token usage
- **V0.7 — Vinci Queue**: async task submission, workers, timeouts, cancellation, graceful shutdown
- **V0.8 — Developer Experience**: public API, configuration, logging, installation, examples
- **V0.9 — Integration and Hardening**: end-to-end tests, failure simulation, cleanup, API stability review
- **V1.0 — Stable Release**: stable public API, docs, CI, packaging, versioning
