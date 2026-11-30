"""Testes unitários para OpenAICompatClient."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import httpx2
import pytest
from openai import APITimeoutError, BadRequestError, OpenAI, UnprocessableEntityError

from llm_quality_gate.client import OpenAICompatClient, list_models


@pytest.mark.parametrize("data", [[], [{}], [{"id": " "}], None, [{"id": "a"}, {"id": "b"}, {"id": "a"}]])
def test_list_models(monkeypatch: pytest.MonkeyPatch, data: list[dict[str, str]] | None) -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        assert request.method == "GET" and request.url.path == "/v1/models"
        assert request.headers["Authorization"] == "Bearer test-key"
        return httpx2.Response(200, json={"data": data})

    def sdk(**kwargs: Any) -> OpenAI:
        return OpenAI(http_client=httpx2.Client(transport=httpx2.MockTransport(handler)), **kwargs)

    monkeypatch.setattr("llm_quality_gate.client.OpenAI", sdk)
    if data and data[0].get("id") == "a":
        assert list_models("http://local/v1", "test-key", 10) == ["a", "b"]
    else:
        with pytest.raises(ValueError):
            list_models("http://local/v1", "test-key", 10)


def _make_completion(content: str | None) -> Any:
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
    )


def _make_http_error(
    exc_cls: type[BadRequestError] | type[UnprocessableEntityError],
    status_code: int,
) -> BadRequestError | UnprocessableEntityError:
    request = httpx2.Request("POST", "http://localhost:8000/v1/chat/completions")
    response = httpx2.Response(status_code, request=request)
    return exc_cls("unsupported parameter", response=response, body=None)


class _StubCompletions:
    def __init__(self, handler: Any) -> None:
        self._handler = handler
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return self._handler(kwargs)


def _patch_openai(monkeypatch: pytest.MonkeyPatch, handler: Any) -> tuple[dict[str, Any], _StubCompletions]:
    init_kwargs: dict[str, Any] = {}
    completions = _StubCompletions(handler)

    class _FakeOpenAI:
        def __init__(self, **kwargs: Any) -> None:
            init_kwargs.update(kwargs)
            self.chat = SimpleNamespace(completions=completions)

    monkeypatch.setattr("llm_quality_gate.client.OpenAI", _FakeOpenAI)
    return init_kwargs, completions


def test_chat_basic_and_default_max_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    init_kwargs, completions = _patch_openai(
        monkeypatch, lambda _kw: _make_completion("Paris")
    )
    client = OpenAICompatClient(base_url="http://localhost:8000/v1", model="test-model")
    result = client.chat([{"role": "user", "content": "hi"}], temperature=0.0)

    assert result == "Paris"
    assert init_kwargs["max_retries"] == 0
    assert completions.calls[0]["model"] == "test-model"
    assert completions.calls[0]["temperature"] == 0.0


def test_chat_none_content_returns_empty_string(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_openai(monkeypatch, lambda _kw: _make_completion(None))
    client = OpenAICompatClient(base_url="http://localhost:8000/v1", model="test-model")
    assert client.chat([{"role": "user", "content": "hi"}]) == ""


def test_chat_empty_choices_raises_value_error(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_openai(monkeypatch, lambda _kw: SimpleNamespace(choices=[]))
    client = OpenAICompatClient(base_url="http://localhost:8000/v1", model="test-model")
    with pytest.raises(ValueError, match="choices"):
        client.chat([{"role": "user", "content": "hi"}])


def test_no_thinking_uses_reasoning_effort_first(monkeypatch: pytest.MonkeyPatch) -> None:
    _, completions = _patch_openai(monkeypatch, lambda _kw: _make_completion("ok"))
    client = OpenAICompatClient(
        base_url="http://localhost:8000/v1",
        model="test-model",
        no_thinking=True,
    )
    assert client.chat([{"role": "user", "content": "hi"}], extra_body=None) == "ok"
    assert len(completions.calls) == 1
    assert completions.calls[0]["extra_body"] == {"reasoning_effort": "none"}


@pytest.mark.parametrize(
    ("exc_cls", "status_code"),
    [
        (BadRequestError, 400),
        (UnprocessableEntityError, 422),
    ],
)
def test_no_thinking_falls_back_and_caches(
    monkeypatch: pytest.MonkeyPatch,
    exc_cls: type[BadRequestError] | type[UnprocessableEntityError],
    status_code: int,
) -> None:
    def handler(kwargs: dict[str, Any]) -> Any:
        if "reasoning_effort" in kwargs.get("extra_body", {}):
            raise _make_http_error(exc_cls, status_code)
        return _make_completion("ok")

    _, completions = _patch_openai(monkeypatch, handler)
    client = OpenAICompatClient(
        base_url="http://localhost:8000/v1",
        model="test-model",
        no_thinking=True,
    )

    assert client.chat([{"role": "user", "content": "first"}]) == "ok"
    assert client.chat([{"role": "user", "content": "second"}]) == "ok"

    # 1ª chamada: tenta reasoning_effort (falha) -> fallback chat_template_kwargs.
    # 2ª chamada: vai direto para chat_template_kwargs (cacheado).
    assert len(completions.calls) == 3
    assert "reasoning_effort" in completions.calls[0]["extra_body"]
    assert completions.calls[1]["extra_body"] == {
        "chat_template_kwargs": {"enable_thinking": False}
    }
    assert completions.calls[2]["extra_body"] == {
        "chat_template_kwargs": {"enable_thinking": False}
    }


def test_no_thinking_does_not_fallback_on_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def handler(_kwargs: dict[str, Any]) -> Any:
        request = httpx2.Request("POST", "http://localhost:8000/v1/chat/completions")
        raise APITimeoutError(request=request)

    _, completions = _patch_openai(monkeypatch, handler)
    client = OpenAICompatClient(
        base_url="http://localhost:8000/v1",
        model="test-model",
        no_thinking=True,
    )

    with pytest.raises(APITimeoutError):
        client.chat([{"role": "user", "content": "hi"}])

    assert len(completions.calls) == 1
