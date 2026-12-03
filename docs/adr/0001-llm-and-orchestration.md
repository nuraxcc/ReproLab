# ADR-0001: LLM and orchestration — Claude API with a custom state machine

- **Status:** accepted
- **Date:** 2026-11-25

## Context

The pipeline of six agents (Paper Parser, Repo Analyzer, Env Builder, Experiment Runner, Results
Validator, Scorer) needs typed outputs, retries, budget accounting, the ability to test each agent
on its own with a mocked LLM, and an execution flow that is easy to explain (also for the trace
and the demo). The tasks are agentic and papers are long, so the model needs tool use and a long
context.

Options considered:

| Option | Pros | Cons |
|---|---|---|
| Claude API + own state machine | little magic, every agent is `State → State`, easy to mock and test, explainable flow | more own code (retries, state) |
| LangGraph | ready-made graphs, checkpoints | extra dependency, abstractions hide the flow, harder to explain |
| AutoGen / CrewAI | quick start for conversational agents | even more implicit behaviour, weaker control over typed contracts |

## Decision

A custom state machine (`orchestrator.py`, `state.py`) with a Pydantic v2 `RunState`, and the
Claude API with tool use for the LLM parts. LangGraph remains an option if the custom version
stops being enough.

## Consequences

- **Positive:** agents are testable with the LLM replaced; transparent trace; minimal dependencies.
- **Negative / risks:** retries, budget and state persistence have to be written by hand; tied to
  one LLM provider.
- **Follow-up:** implement the skeleton and schemas; wrap the LLM client behind an interface for
  mocks and caching.

## Note on the 0.1.0 implementation

The state machine is implemented as decided: a linear pass that stops at the first failed stage
and always runs the Scorer (see [ARCHITECTURE.md](../ARCHITECTURE.md)). The LLM turned out not to
be needed for the core: in 0.1.0 every stage is rule-based, and the Claude API is used only by the
optional LLM layer on the user's own key ([LLM.md](../LLM.md)).
