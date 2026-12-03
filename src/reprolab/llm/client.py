"""Thin, optional wrapper around the Anthropic Messages API (tool use only).

The LLM layer is OPTIONAL: without the `anthropic` package or without the user's own
`ANTHROPIC_API_KEY` every caller gets `None` and the rule-based pipeline runs unchanged.

Rules enforced here:
- the key is read from the environment (or `.env`), kept in the transport and never logged,
  traced or put into exception messages;
- every call is a forced tool call, so the answer is structured data that callers validate
  with Pydantic (LLM output is untrusted);
- every call emits an `llm_call` trace event with token counts only (no prompt text);
- retries with exponential backoff on 429 / 5xx / connection errors, a per-request timeout
  and a per-client call budget.
"""

import importlib.util
import os
import re
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from reprolab.tracing import Tracer

KEY_ENV = "ANTHROPIC_API_KEY"
MODEL_ENV = "REPROLAB_LLM_MODEL"
DEFAULT_MODEL = "claude-sonnet-5-5"
DEFAULT_TIMEOUT_S = 90.0
DEFAULT_MAX_RETRIES = 3
DEFAULT_MAX_CALLS = 12
MAX_BACKOFF_S = 30.0

_MODEL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:@-]{1,99}$")
_DOTENV_LINE_RE = re.compile(r"^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*?)\s*$")


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    input_schema: dict[str, Any]


@dataclass(frozen=True)
class LLMRequest:
    model: str
    system: str
    user: str
    tool: ToolSpec
    max_tokens: int
    timeout_s: float


@dataclass(frozen=True)
class LLMResponse:
    # аргументы вызова инструмента; None — модель не вызвала инструмент
    tool_input: dict[str, Any] | None
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    stop_reason: str | None = None


class TransportError(Exception):
    """Transport failure without any provider message text (it could echo request data)."""

    def __init__(self, status: int | None, *, retry_after: float | None = None) -> None:
        self.status = status
        self.retry_after = retry_after
        super().__init__(f"LLM transport error (status {status})")

    @property
    def retryable(self) -> bool:
        return self.status is None or self.status == 429 or self.status >= 500


class LLMError(Exception):
    """A call failed for good (after retries, budget exhausted, or no tool output)."""


class Transport(Protocol):
    def __call__(self, request: LLMRequest) -> LLMResponse: ...


# ---------------------------------------------------------------------------- configuration


def read_dotenv(path: Path) -> dict[str, str]:
    """Minimal `.env` reader (KEY=VALUE, optional quotes); no extra dependency."""
    values: dict[str, str] = {}
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return values
    for line in text.splitlines():
        if line.lstrip().startswith("#"):
            continue
        m = _DOTENV_LINE_RE.match(line)
        if m is None:
            continue
        value = m.group(2)
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        elif " #" in value:
            value = value.split(" #", 1)[0].rstrip()
        values[m.group(1)] = value
    return values


def _setting(name: str, env: Mapping[str, str] | None, dotenv_path: Path | None) -> str | None:
    source = os.environ if env is None else env
    value = source.get(name)
    if not value and dotenv_path is not None:
        value = read_dotenv(dotenv_path).get(name)
    return value.strip() if value and value.strip() else None


def load_api_key(
    env: Mapping[str, str] | None = None, dotenv_path: Path | None = Path(".env")
) -> str | None:
    return _setting(KEY_ENV, env, dotenv_path)


def load_model(
    env: Mapping[str, str] | None = None, dotenv_path: Path | None = Path(".env")
) -> str:
    model = _setting(MODEL_ENV, env, dotenv_path)
    return model if model and _MODEL_RE.match(model) else DEFAULT_MODEL


def anthropic_installed() -> bool:
    return importlib.util.find_spec("anthropic") is not None


def llm_status(
    env: Mapping[str, str] | None = None, dotenv_path: Path | None = Path(".env")
) -> tuple[bool, str]:
    """(enabled, human-readable reason). Never includes the key itself."""
    if not anthropic_installed():
        return False, "LLM layer disabled: the 'anthropic' package is not installed " + (
            "(pip install 'reprolab[llm]')"
        )
    if load_api_key(env, dotenv_path) is None:
        return False, f"LLM layer disabled: {KEY_ENV} is not set (your own key, env or .env)"
    return True, "LLM layer enabled"


def available(
    env: Mapping[str, str] | None = None, dotenv_path: Path | None = Path(".env")
) -> bool:
    return llm_status(env, dotenv_path)[0]


# -------------------------------------------------------------------------------- transports


def make_anthropic_transport(api_key: str) -> Transport:
    """Real transport over the official SDK. Imported lazily: `anthropic` is an optional extra."""
    import anthropic

    # повторы делает LLMClient сам, чтобы учитывать их в trace и бюджете
    sdk = anthropic.Anthropic(api_key=api_key, max_retries=0)

    def send(request: LLMRequest) -> LLMResponse:
        try:
            message = sdk.messages.create(
                model=request.model,
                max_tokens=request.max_tokens,
                # системный промпт стабилен между прогонами -> кэшируется (prompt caching)
                system=[
                    {
                        "type": "text",
                        "text": request.system,
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
                messages=[{"role": "user", "content": request.user}],
                tools=[
                    {
                        "name": request.tool.name,
                        "description": request.tool.description,
                        "input_schema": request.tool.input_schema,
                    }
                ],
                tool_choice={"type": "tool", "name": request.tool.name},
                timeout=request.timeout_s,
            )
        except anthropic.APIStatusError as exc:
            raise TransportError(
                exc.status_code, retry_after=_retry_after(exc.response.headers)
            ) from None
        except anthropic.APIConnectionError:
            raise TransportError(None) from None
        tool_input: dict[str, Any] | None = None
        for block in message.content:
            if block.type == "tool_use" and block.name == request.tool.name:
                tool_input = dict(block.input) if isinstance(block.input, dict) else None
                break
        usage = message.usage
        return LLMResponse(
            tool_input=tool_input,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            cache_read_tokens=usage.cache_read_input_tokens or 0,
            cache_write_tokens=usage.cache_creation_input_tokens or 0,
            stop_reason=message.stop_reason,
        )

    return send


def _retry_after(headers: Mapping[str, str]) -> float | None:
    try:
        value = float(headers.get("retry-after", ""))
    except ValueError:
        return None
    return value if value >= 0 else None


@dataclass
class ScriptedTransport:
    """Test transport: returns canned responses (or raises canned errors) in order."""

    responses: list[LLMResponse | Exception]
    requests: list[LLMRequest] = field(default_factory=list)

    def __call__(self, request: LLMRequest) -> LLMResponse:
        self.requests.append(request)
        if not self.responses:
            raise AssertionError("ScriptedTransport: no more canned responses")
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


# ------------------------------------------------------------------------------------ client


@dataclass
class Usage:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0


class LLMClient:
    def __init__(
        self,
        transport: Transport,
        *,
        model: str = DEFAULT_MODEL,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        max_retries: int = DEFAULT_MAX_RETRIES,
        backoff_s: float = 1.0,
        max_calls: int = DEFAULT_MAX_CALLS,
        sleep: Callable[[float], None] = time.sleep,
        tracer: Tracer | None = None,
    ) -> None:
        self._transport = transport
        self.model = model
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.backoff_s = backoff_s
        self.max_calls = max_calls
        self._sleep = sleep
        # куда писать события; агент пайплайна вызывает bind() в начале своего run()
        self.tracer = tracer
        self.usage = Usage()
        self.disabled_reason: str | None = None

    def __repr__(self) -> str:
        return f"LLMClient(model={self.model!r})"

    def available(self) -> bool:
        return self.disabled_reason is None and self.usage.calls < self.max_calls

    def bind(self, tracer: Tracer | None) -> None:
        # новый trace = новый прогон: бюджет вызовов и счётчики токенов обнуляются
        if tracer is not self.tracer:
            self.usage = Usage()
        self.tracer = tracer

    def call_tool(
        self,
        *,
        purpose: str,
        agent: str,
        system: str,
        user: str,
        tool: ToolSpec,
        max_tokens: int = 2048,
        tracer: Tracer | None = None,
    ) -> dict[str, Any]:
        """One forced tool call. Returns the raw tool input (validate it!) or raises LLMError."""
        tracer = tracer or self.tracer
        if self.disabled_reason is not None:
            raise LLMError(self.disabled_reason)
        if self.usage.calls >= self.max_calls:
            raise LLMError(f"LLM call budget exhausted ({self.max_calls} calls per run)")
        self.usage.calls += 1
        request = LLMRequest(self.model, system, user, tool, max_tokens, self.timeout_s)
        started = time.monotonic()
        attempt = 0
        while True:
            attempt += 1
            try:
                response = self._transport(request)
            except TransportError as exc:
                if exc.retryable and attempt <= self.max_retries:
                    self._sleep(self._delay(attempt, exc.retry_after))
                    continue
                if exc.status in (401, 403):
                    self.disabled_reason = "LLM layer disabled: the API rejected the key"
                self._emit(tracer, agent, purpose, None, started, attempt, f"status {exc.status}")
                raise LLMError(f"LLM call failed: status {exc.status}") from None
            except (
                Exception
            ) as exc:  # неожиданный сбой транспорта: текст не пишем — мог содержать данные
                self._emit(tracer, agent, purpose, None, started, attempt, type(exc).__name__)
                raise LLMError(f"LLM call failed: {type(exc).__name__}") from None
            break
        self.usage.input_tokens += response.input_tokens
        self.usage.output_tokens += response.output_tokens
        self.usage.cache_read_tokens += response.cache_read_tokens
        error = None if response.tool_input is not None else "no tool output"
        self._emit(tracer, agent, purpose, response, started, attempt, error)
        if response.tool_input is None:
            raise LLMError("LLM did not return structured output")
        return response.tool_input

    def _delay(self, attempt: int, retry_after: float | None) -> float:
        if retry_after is not None:
            return min(retry_after, MAX_BACKOFF_S)
        return float(min(self.backoff_s * 2 ** (attempt - 1), MAX_BACKOFF_S))

    def _emit(
        self,
        tracer: Tracer | None,
        agent: str,
        purpose: str,
        response: LLMResponse | None,
        started: float,
        attempts: int,
        error: str | None,
    ) -> None:
        if tracer is None:
            return
        tracer.emit(
            agent,
            "llm_call",
            purpose=purpose,
            model=self.model,
            input_tokens=response.input_tokens if response else 0,
            output_tokens=response.output_tokens if response else 0,
            cache_read_tokens=response.cache_read_tokens if response else 0,
            cached=bool(response and response.cache_read_tokens > 0),
            duration_s=round(time.monotonic() - started, 2),
            attempts=attempts,
            ok=error is None,
            error=error,
        )


def build_client(
    *,
    env: Mapping[str, str] | None = None,
    dotenv_path: Path | None = Path(".env"),
    transport: Transport | None = None,
    tracer: Tracer | None = None,
) -> tuple[LLMClient | None, str]:
    """Client from the user's environment, or (None, reason). `transport` overrides the SDK."""
    model = load_model(env, dotenv_path)
    if transport is not None:
        return LLMClient(transport, model=model, tracer=tracer), "LLM layer enabled (custom)"
    enabled, reason = llm_status(env, dotenv_path)
    if not enabled:
        return None, reason
    key = load_api_key(env, dotenv_path)
    assert key is not None
    return LLMClient(make_anthropic_transport(key), model=model, tracer=tracer), reason


def clip(text: str, limit: int, *, tail: bool = False) -> str:
    """Cap text sent to the API; `tail=True` keeps the end (useful for error logs)."""
    if len(text) <= limit:
        return text
    return ("…" + text[-limit:]) if tail else (text[:limit] + "…")


def strip_control(text: str) -> str:
    return "".join(ch for ch in text if ch in "\n\t" or ord(ch) >= 32)


__all__ = [
    "DEFAULT_MODEL",
    "KEY_ENV",
    "MODEL_ENV",
    "LLMClient",
    "LLMError",
    "LLMRequest",
    "LLMResponse",
    "ScriptedTransport",
    "ToolSpec",
    "Transport",
    "TransportError",
    "available",
    "build_client",
    "llm_status",
    "load_api_key",
    "load_model",
]
