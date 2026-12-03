import json
import logging
from pathlib import Path
from typing import Any

import pytest

import reprolab.llm.client as client_mod
from reprolab.llm import build_llm_components, summarize_llm_usage
from reprolab.llm.client import (
    DEFAULT_MODEL,
    LLMClient,
    LLMError,
    LLMResponse,
    ScriptedTransport,
    ToolSpec,
    TransportError,
    build_client,
    llm_status,
    load_api_key,
    load_model,
    read_dotenv,
)
from reprolab.tracing import Tracer

TOOL = ToolSpec("t", "test tool", {"type": "object", "properties": {}})
SECRET = "sk-ant-test-DO-NOT-LEAK-0123456789"


def ok(data: dict[str, object] | None = None, **usage: Any) -> LLMResponse:
    return LLMResponse(tool_input=data if data is not None else {"x": 1}, **usage)


def call(client: LLMClient, tracer: Tracer | None = None) -> dict[str, object]:
    return client.call_tool(
        purpose="test", agent="a", system="s", user="u", tool=TOOL, tracer=tracer
    )


def test_retries_on_429_and_5xx_with_backoff() -> None:
    sleeps: list[float] = []
    transport = ScriptedTransport(
        [TransportError(429), TransportError(529, retry_after=2.0), TransportError(None), ok()]
    )
    client = LLMClient(transport, sleep=sleeps.append, backoff_s=1.0)
    tracer = Tracer("r")
    assert call(client, tracer) == {"x": 1}
    assert sleeps == [1.0, 2.0, 4.0]
    (event,) = [e for e in tracer.events if e["event"] == "llm_call"]
    assert event["data"]["attempts"] == 4
    assert event["data"]["ok"] is True


def test_gives_up_after_max_retries() -> None:
    transport = ScriptedTransport([TransportError(500)] * 4)
    client = LLMClient(transport, sleep=lambda _: None, max_retries=3)
    with pytest.raises(LLMError):
        call(client)
    assert len(transport.requests) == 4


def test_client_error_is_not_retried_and_401_disables() -> None:
    transport = ScriptedTransport([TransportError(400)])
    client = LLMClient(transport, sleep=lambda _: None)
    with pytest.raises(LLMError):
        call(client)
    assert len(transport.requests) == 1
    assert client.available()

    client = LLMClient(ScriptedTransport([TransportError(401)]), sleep=lambda _: None)
    with pytest.raises(LLMError):
        call(client)
    assert not client.available()
    with pytest.raises(LLMError, match="rejected the key"):
        call(client)


def test_llm_call_event_has_tokens_but_no_prompt_text() -> None:
    transport = ScriptedTransport([ok(input_tokens=1200, output_tokens=80, cache_read_tokens=1000)])
    client = LLMClient(transport, model="m-1")
    tracer = Tracer("r")
    client.call_tool(
        purpose="extract_claims",
        agent="paper_parser",
        system="SYSTEM PROMPT TEXT",
        user="USER PROMPT TEXT",
        tool=TOOL,
        tracer=tracer,
    )
    (event,) = tracer.events
    assert event["agent"] == "paper_parser"
    data = event["data"]
    assert data["purpose"] == "extract_claims"
    assert data["model"] == "m-1"
    assert (data["input_tokens"], data["output_tokens"], data["cached"]) == (1200, 80, True)
    assert "duration_s" in data
    dumped = json.dumps(tracer.events)
    assert "PROMPT TEXT" not in dumped
    assert summarize_llm_usage(tracer.events)["input_tokens"] == 1200


def test_no_tool_output_and_budget() -> None:
    client = LLMClient(ScriptedTransport([LLMResponse(tool_input=None)]))
    with pytest.raises(LLMError, match="structured"):
        call(client)

    client = LLMClient(ScriptedTransport([ok(), ok()]), max_calls=1)
    call(client)
    assert not client.available()
    with pytest.raises(LLMError, match="budget"):
        call(client)
    client.bind(Tracer("next-run"))  # новый прогон — новый бюджет
    assert client.available()


def test_unexpected_transport_exception_text_is_not_propagated() -> None:
    client = LLMClient(ScriptedTransport([RuntimeError(f"boom {SECRET}")]))
    tracer = Tracer("r")
    with pytest.raises(LLMError) as info:
        call(client, tracer)
    assert SECRET not in str(info.value)
    assert SECRET not in json.dumps(tracer.events)


def test_settings_from_env_and_dotenv(tmp_path: Path) -> None:
    dotenv = tmp_path / ".env"
    dotenv.write_text(
        f'# comment\nANTHROPIC_API_KEY="{SECRET}"\nREPROLAB_LLM_MODEL=claude-x-1 # note\n',
        encoding="utf-8",
    )
    assert read_dotenv(dotenv)["REPROLAB_LLM_MODEL"] == "claude-x-1"
    assert load_api_key({}, dotenv) == SECRET
    assert load_api_key({"ANTHROPIC_API_KEY": "env-key"}, dotenv) == "env-key"
    assert load_model({}, dotenv) == "claude-x-1"
    assert load_model({"REPROLAB_LLM_MODEL": "bad model; rm"}, None) == DEFAULT_MODEL
    assert load_model({}, None) == DEFAULT_MODEL


def test_disabled_without_key_or_package(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(client_mod, "anthropic_installed", lambda: True)
    enabled, reason = llm_status({}, None)
    assert not enabled and "ANTHROPIC_API_KEY" in reason
    tracer = Tracer("r")
    assert build_llm_components(tracer, env={}, dotenv_path=None) is None
    (event,) = tracer.events
    assert event["event"] == "llm_disabled"
    assert "not set" in event["data"]["reason"]

    monkeypatch.setattr(client_mod, "anthropic_installed", lambda: False)
    client, reason = build_client(env={"ANTHROPIC_API_KEY": SECRET}, dotenv_path=None)
    assert client is None and "pip install" in reason


def test_key_never_reaches_trace_logs_or_repr(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
) -> None:
    caplog.set_level(logging.DEBUG)
    seen_keys: list[str] = []

    def fake_transport_factory(key: str) -> ScriptedTransport:
        seen_keys.append(key)
        return ScriptedTransport([ok(input_tokens=5), TransportError(401)])

    monkeypatch.setattr(client_mod, "anthropic_installed", lambda: True)
    monkeypatch.setattr(client_mod, "make_anthropic_transport", fake_transport_factory)
    trace_path = tmp_path / "trace.jsonl"
    tracer = Tracer("r", trace_path)
    llm = build_llm_components(tracer, env={"ANTHROPIC_API_KEY": SECRET}, dotenv_path=None)
    assert llm is not None
    assert seen_keys == [SECRET]  # ключ уходит только в транспорт
    call(llm.client)
    with pytest.raises(LLMError) as info:
        call(llm.client)
    texts = [
        trace_path.read_text(encoding="utf-8"),
        json.dumps(tracer.events),
        caplog.text,
        "".join(capsys.readouterr()),
        repr(llm.client),
        repr(llm),
        str(info.value),
    ]
    for text in texts:
        assert SECRET not in text
    assert sum(1 for e in tracer.events if e["event"] == "llm_call") == 2
