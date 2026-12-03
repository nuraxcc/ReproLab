"""Agent contract: a named step `RunState -> RunState`."""

from typing import Protocol

from reprolab.state import RunState
from reprolab.tracing import Tracer


class Agent(Protocol):
    name: str

    def run(self, state: RunState, tracer: Tracer) -> RunState: ...


class NotImplementedAgent:
    """Placeholder for agents planned in later milestones (see Roadmap)."""

    def __init__(self, name: str, milestone: str) -> None:
        self.name = name
        self.milestone = milestone

    def run(self, state: RunState, tracer: Tracer) -> RunState:
        raise NotImplementedError(f"{self.name} is planned for {self.milestone}")
